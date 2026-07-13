"""Elastic (relevance-driven) context orchestration for message compaction.

Adapted from "ACE: Pluggable Adaptive Context Elasticizer across Agents"
(https://arxiv.org/abs/2606.31564). ACE assigns every historical step an
*elastic type* — ``raw``, ``abstract``, or ``drop`` — at each compaction
point based on how relevant that step is to the current task state, rather
than abstracting everything before a fixed positional cutoff (what the
existing ``sliding_window`` mode does).

Core mechanism kept at full fidelity: per-step raw/abstract/drop typing
driven by relevance to the current task state, so that steps irrelevant to
the ongoing task are dropped entirely (keeping the abstraction compact and
information-rich) while relevant older steps are still preserved in the
summary.

Auxiliary components substituted for target-native equivalents (Mode 2):
  * ACE's learned/LLM orchestration policy that scores each step is replaced
    by a parameter-free lexical-overlap relevance proxy (word-set overlap
    between a step and the current task state).
  * The abstraction step reuses Letta's existing ``simple_summary`` LLM path
    instead of a bespoke abstractor.
  * ACE's separate benchmark/eval framework is out of scope (belongs in a
    downstream eval PR).

Reversibility that ACE assumes is already provided by Letta: ``in_context_messages``
is separate from the persisted message store, so a dropped step is never
lost from the database — only from the working context.
"""

from enum import Enum
from typing import List, Optional, Tuple

from letta.log import get_logger
from letta.otel.tracing import trace_method
from letta.schemas.enums import MessageRole
from letta.schemas.letta_message_content import TextContent
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message
from letta.schemas.provider_trace import BillingContext
from letta.schemas.user import User
from letta.services.summarizer.constants import SUMMARY_TRUNCATION_SUFFIX
from letta.services.summarizer.summarizer import simple_summary
from letta.services.summarizer.summarizer_config import CompactionSettings
from letta.services.summarizer.summarizer_sliding_window import count_tokens

logger = get_logger(__name__)

# Tokens shorter than this (and pure stopwords) carry little topical signal, so
# they are excluded from the overlap proxy to avoid every step looking relevant.
_MIN_TOKEN_LEN = 3
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "any",
        "can",
        "her",
        "was",
        "one",
        "our",
        "out",
        "has",
        "had",
        "his",
        "how",
        "its",
        "who",
        "did",
        "yes",
        "this",
        "that",
        "with",
        "have",
        "from",
        "your",
        "will",
        "what",
        "when",
        "then",
        "they",
        "them",
        "were",
        "been",
        "into",
    }
)


class ElasticType(str, Enum):
    """Per-step elastic type assigned during context orchestration."""

    RAW = "raw"
    ABSTRACT = "abstract"
    DROP = "drop"


def _tokenize(text: str) -> set:
    """Lowercase word-set tokenization used by the relevance proxy."""
    token = []
    tokens = set()
    for ch in text.lower():
        if ch.isalnum():
            token.append(ch)
        elif token:
            word = "".join(token)
            token = []
            if len(word) >= _MIN_TOKEN_LEN and word not in _STOPWORDS:
                tokens.add(word)
    if token:
        word = "".join(token)
        if len(word) >= _MIN_TOKEN_LEN and word not in _STOPWORDS:
            tokens.add(word)
    return tokens


def message_text(message: Message) -> str:
    """Extract a plaintext representation of a message for relevance scoring.

    Pulls text content plus any tool-call argument strings, so that a step's
    action (not just its prose) contributes to the overlap signal.
    """
    parts: List[str] = []
    if message.content:
        parts.extend(c.text for c in message.content if isinstance(c, TextContent) and c.text)
    if message.tool_calls:
        for call in message.tool_calls:
            fn = getattr(call, "function", None)
            if fn is not None:
                parts.append(f"{fn.name or ''} {fn.arguments or ''}")
    return " ".join(parts)


def relevance_score(candidate_text: str, task_text: str) -> float:
    """Fraction of the candidate step's vocabulary that appears in the task state.

    Parameter-free proxy for ACE's learned step-relevance estimator. Returns a
    value in ``[0.0, 1.0]``; ``0.0`` means the step shares no topical vocabulary
    with the current task state.
    """
    candidate_tokens = _tokenize(candidate_text)
    if not candidate_tokens:
        return 0.0
    task_tokens = _tokenize(task_text)
    if not task_tokens:
        return 0.0
    return len(candidate_tokens & task_tokens) / len(candidate_tokens)


def classify_elastic_types(
    candidate_texts: List[str],
    task_text: str,
    drop_threshold: float = 0.0,
    raw_threshold: float = 0.5,
) -> List[ElasticType]:
    """Assign each historical step an :class:`ElasticType` from its relevance.

    * score ``<= drop_threshold`` -> ``DROP`` (irrelevant to the current task)
    * score ``>= raw_threshold``  -> ``RAW``  (highly relevant, keep verbatim signal)
    * otherwise                   -> ``ABSTRACT``

    The default ``drop_threshold`` of ``0.0`` is conservative: only steps that
    share *no* topical vocabulary with the current task state are dropped.
    """
    types: List[ElasticType] = []
    for text in candidate_texts:
        score = relevance_score(text, task_text)
        if score <= drop_threshold:
            types.append(ElasticType.DROP)
        elif score >= raw_threshold:
            types.append(ElasticType.RAW)
        else:
            types.append(ElasticType.ABSTRACT)
    return types


def _is_valid_cutoff(message: Message) -> bool:
    """A raw-suffix boundary must not split a tool-call/tool-return group."""
    if message.role == MessageRole.assistant:
        return True
    if message.role == MessageRole.approval:
        return message.tool_calls is not None and len(message.tool_calls) > 0
    return False


async def _select_raw_suffix_index(
    actor: User,
    agent_llm_config: LLMConfig,
    summarizer_config: CompactionSettings,
    in_context_messages: List[Message],
) -> int:
    """Find the index whose suffix ``messages[idx:]`` is kept raw within budget.

    Mirrors the token-budgeted, group-safe cutoff search used by the sliding
    window mode: grow the eviction window until the surviving raw suffix fits
    under the target token budget and lands on a valid cutoff boundary.
    """
    total = len(in_context_messages)
    if in_context_messages[-1].role == MessageRole.approval:
        maximum_message_index = total - 2
    else:
        maximum_message_index = total - 1

    pct = summarizer_config.sliding_window_percentage
    assert pct <= 1.0, "Sliding window percentage must be less than or equal to 1.0"

    goal_tokens = (1 - pct) * agent_llm_config.context_window
    approx_token_count = agent_llm_config.context_window
    eviction_percentage = pct
    cutoff_index: Optional[int] = None

    while approx_token_count >= goal_tokens and eviction_percentage < 1.0:
        eviction_percentage += 0.10
        message_cutoff_index = round(eviction_percentage * total)
        cutoff_index = next(
            (i for i in reversed(range(1, message_cutoff_index + 1)) if i < total and _is_valid_cutoff(in_context_messages[i])),
            None,
        )
        if cutoff_index is None:
            continue
        post_summarization_buffer = [in_context_messages[0], *in_context_messages[cutoff_index:]]
        approx_token_count = await count_tokens(actor, agent_llm_config, post_summarization_buffer)

    if cutoff_index is None or eviction_percentage >= 1.0:
        raise ValueError("No valid cutoff found for elastic context orchestration")
    if cutoff_index >= maximum_message_index:
        raise ValueError(f"Cutoff index {cutoff_index} is at the end of the message buffer, skipping summarization")
    return cutoff_index


@trace_method
async def summarize_via_elastic_context(
    actor: User,
    # LLM config for the summarizer model (used to abstract the abstract-typed steps)
    llm_config: LLMConfig,
    # LLM config for the agent model (used to size the raw suffix against the context window)
    agent_llm_config: LLMConfig,
    summarizer_config: CompactionSettings,
    in_context_messages: List[Message],
    agent_id: Optional[str] = None,
    agent_tags: Optional[List[str]] = None,
    run_id: Optional[str] = None,
    step_id: Optional[str] = None,
    billing_context: Optional[BillingContext] = None,
    drop_threshold: float = 0.0,
    raw_threshold: float = 0.5,
) -> Tuple[str, List[Message]]:
    """Compact context by elastically typing each historical step raw/abstract/drop.

    The most recent messages (a group-safe, token-budgeted suffix) are always
    kept raw and define the *current task state*. Every older step is then
    typed by its relevance to that task state: irrelevant steps are dropped
    from the abstraction entirely, while the rest are abstracted together into
    a single compact summary.

    Returns ``(summary_text, [system_prompt, *raw_suffix])`` — the same 2-tuple
    contract as the other summarization modes.
    """
    system_prompt = in_context_messages[0]

    cutoff_index = await _select_raw_suffix_index(actor, agent_llm_config, summarizer_config, in_context_messages)
    raw_suffix = in_context_messages[cutoff_index:]
    prefix = in_context_messages[1:cutoff_index]

    # Current task state = the raw suffix that will remain in context.
    task_text = " ".join(message_text(m) for m in raw_suffix)

    types = classify_elastic_types(
        [message_text(m) for m in prefix],
        task_text,
        drop_threshold=drop_threshold,
        raw_threshold=raw_threshold,
    )
    # Both RAW- and ABSTRACT-typed historical steps carry task-relevant signal,
    # so both are folded into the abstraction; only DROP-typed steps are excluded.
    messages_to_abstract = [m for m, t in zip(prefix, types) if t != ElasticType.DROP]
    dropped_count = sum(1 for t in types if t == ElasticType.DROP)

    logger.info(
        f"Elastic context orchestration: {len(raw_suffix)} raw, "
        f"{len(messages_to_abstract)} abstracted, {dropped_count} dropped "
        f"(of {len(prefix)} historical steps)"
    )

    if messages_to_abstract:
        summary_message_str = await simple_summary(
            messages=messages_to_abstract,
            llm_config=llm_config,
            actor=actor,
            include_ack=bool(summarizer_config.prompt_acknowledgement),
            prompt=summarizer_config.prompt,
            agent_id=agent_id,
            agent_tags=agent_tags,
            run_id=run_id,
            step_id=step_id,
            compaction_settings={
                "mode": "elastic",
                "messages_abstracted": len(messages_to_abstract),
                "messages_dropped": dropped_count,
                "messages_kept_raw": len(raw_suffix),
                "clip_chars": summarizer_config.clip_chars,
            },
            billing_context=billing_context,
        )
    else:
        # Every historical step was irrelevant to the current task and dropped.
        summary_message_str = (
            f"(elastic context) {dropped_count} prior step(s) were dropped as irrelevant to the current task; no abstraction was required."
        )

    if summarizer_config.clip_chars is not None and len(summary_message_str) > summarizer_config.clip_chars:
        logger.warning(f"Summary length {len(summary_message_str)} exceeds clip length {summarizer_config.clip_chars}. Truncating.")
        summary_message_str = summary_message_str[: summarizer_config.clip_chars] + SUMMARY_TRUNCATION_SUFFIX

    return summary_message_str, [system_prompt, *raw_suffix]
