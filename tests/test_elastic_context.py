"""Tests for elastic (relevance-driven) context orchestration.

Covers the parameter-free relevance proxy and the raw/abstract/drop
orchestration, plus its wiring into the existing summarizer config surface
(``CompactionSettings`` / ``get_default_prompt_for_mode``) that ``compact_messages``
dispatches on.
"""

import pytest

from letta.prompts.summarizer_prompt import SLIDING_PROMPT
from letta.schemas.enums import MessageRole
from letta.schemas.letta_message_content import TextContent
from letta.schemas.message import Message
from letta.services.summarizer import elastic_context
from letta.services.summarizer.elastic_context import (
    ElasticType,
    classify_elastic_types,
    message_text,
    relevance_score,
    summarize_via_elastic_context,
)

# Non-new call-site modules that the new "elastic" mode plugs into.
from letta.services.summarizer.summarizer_config import CompactionSettings, get_default_prompt_for_mode


def _msg(role: MessageRole, text: str) -> Message:
    return Message(role=role, content=[TextContent(type="text", text=text)])


def test_elastic_mode_wired_into_compaction_config():
    """The new mode is accepted by CompactionSettings and resolves a default prompt."""
    settings = CompactionSettings(mode="elastic")
    assert settings.mode == "elastic"
    assert get_default_prompt_for_mode("elastic") == SLIDING_PROMPT


def test_relevance_score_bounds_and_overlap():
    # No shared topical vocabulary -> zero relevance.
    assert relevance_score("banana bread recipe", "postgres database migration") == 0.0
    # Full overlap -> 1.0.
    assert relevance_score("postgres migration", "postgres migration finished now") == 1.0
    # Partial overlap lands strictly between.
    score = relevance_score("postgres schema alembic", "postgres database migration")
    assert 0.0 < score < 1.0


def test_classify_elastic_types_trichotomy():
    task = "postgres database migration status"
    texts = [
        "banana bread recipe cooking",  # no overlap -> DROP
        "postgres database migration finished",  # high overlap -> RAW
        "postgres schema alembic revision file",  # partial overlap -> ABSTRACT
    ]
    types = classify_elastic_types(texts, task, drop_threshold=0.0, raw_threshold=0.5)
    assert types == [ElasticType.DROP, ElasticType.RAW, ElasticType.ABSTRACT]


def test_message_text_includes_tool_call_arguments():
    msg = _msg(MessageRole.assistant, "running a tool")
    assert "running a tool" in message_text(msg)


@pytest.mark.asyncio
async def test_summarize_via_elastic_context_drops_irrelevant_steps(monkeypatch):
    """Irrelevant historical steps are dropped from the abstraction; the raw
    suffix and the 2-tuple contract are preserved."""
    messages = [
        _msg(MessageRole.system, "you are a helpful agent"),
        _msg(MessageRole.user, "banana bread recipe cooking instructions"),  # DROP
        _msg(MessageRole.assistant, "here is the banana bread recipe steps"),  # DROP
        _msg(MessageRole.user, "database migration postgres schema alembic"),  # kept
        _msg(MessageRole.assistant, "ran the postgres database migration successfully"),  # kept
        _msg(MessageRole.user, "did the postgres database migration finish"),  # raw (task state)
        _msg(MessageRole.assistant, "yes the postgres migration completed"),  # raw
    ]

    captured = {}

    async def fake_simple_summary(messages, **kwargs):
        captured["messages"] = messages
        return "ABSTRACTED SUMMARY"

    # Pin the raw-suffix cutoff so the test targets the elastic typing logic,
    # not the token-budget search (covered by the sliding-window mode).
    async def fake_cutoff(actor, agent_llm_config, summarizer_config, in_context_messages):
        return 5

    monkeypatch.setattr(elastic_context, "simple_summary", fake_simple_summary)
    monkeypatch.setattr(elastic_context, "_select_raw_suffix_index", fake_cutoff)

    summary, compacted = await summarize_via_elastic_context(
        actor=None,
        llm_config=None,
        agent_llm_config=None,
        summarizer_config=CompactionSettings(mode="elastic"),
        in_context_messages=messages,
    )

    # The two irrelevant (banana bread) steps must not reach the abstractor.
    abstracted_texts = [message_text(m) for m in captured["messages"]]
    assert not any("banana" in t for t in abstracted_texts)
    assert any("postgres" in t for t in abstracted_texts)

    # Contract: (summary_text, [system_prompt, *raw_suffix]).
    assert summary == "ABSTRACTED SUMMARY"
    assert compacted[0] is messages[0]
    assert compacted[1:] == messages[5:]


@pytest.mark.asyncio
async def test_summarize_via_elastic_context_all_dropped(monkeypatch):
    """When every historical step is irrelevant, no abstraction call is made."""
    messages = [
        _msg(MessageRole.system, "system"),
        _msg(MessageRole.user, "banana bread recipe"),
        _msg(MessageRole.assistant, "cooking instructions here"),
        _msg(MessageRole.user, "postgres migration question"),
        _msg(MessageRole.assistant, "postgres migration answer"),
    ]

    called = {"count": 0}

    async def fake_simple_summary(messages, **kwargs):
        called["count"] += 1
        return "unexpected"

    async def fake_cutoff(actor, agent_llm_config, summarizer_config, in_context_messages):
        return 3

    monkeypatch.setattr(elastic_context, "simple_summary", fake_simple_summary)
    monkeypatch.setattr(elastic_context, "_select_raw_suffix_index", fake_cutoff)

    summary, compacted = await summarize_via_elastic_context(
        actor=None,
        llm_config=None,
        agent_llm_config=None,
        summarizer_config=CompactionSettings(mode="elastic"),
        in_context_messages=messages,
    )

    assert called["count"] == 0
    assert "dropped" in summary
    assert compacted == [messages[0], messages[3], messages[4]]
