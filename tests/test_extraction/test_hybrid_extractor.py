"""Tests for the hybrid extractor."""

import pytest

from social_mind.extraction.hybrid_extractor import hybrid_extract
from social_mind.llm.noop import NoopProvider, StubProvider
from social_mind.models import Message, Scope


@pytest.fixture
def scope():
    return Scope(agent_id="test", session_key="s1")


@pytest.mark.asyncio
async def test_falls_back_to_rules_when_llm_unavailable(scope):
    llm = NoopProvider()
    msgs = [Message(role="user", content="I prefer Python", sender_id="u")]
    events = await hybrid_extract(scope, msgs, llm)
    assert len(events) >= 1
    assert events[0].kind == "preference_declared"


@pytest.mark.asyncio
async def test_llm_extends_with_new_kinds(scope):
    llm = StubProvider(response={
        "events": [
            {"type": "desire_conflict", "actorId": "alice", "content": "conflict", "confidence": 0.8}
        ]
    })
    # Long message triggers LLM
    msgs = [Message(role="user", content="x" * 300, sender_id="u")]
    events = await hybrid_extract(scope, msgs, llm)
    kinds = {e.kind for e in events}
    assert "desire_conflict" in kinds


@pytest.mark.asyncio
async def test_llm_confidence_capped(scope):
    llm = StubProvider(response={
        "events": [
            {"type": "knowledge_gap", "content": "gap", "confidence": 0.99}
        ]
    })
    msgs = [Message(role="user", content="x" * 300, sender_id="u")]
    events = await hybrid_extract(scope, msgs, llm)
    llm_events = [e for e in events if e.kind == "knowledge_gap"]
    assert llm_events
    assert llm_events[0].confidence <= 0.85


@pytest.mark.asyncio
async def test_rule_kinds_not_duplicated_by_llm(scope):
    llm = StubProvider(response={
        "events": [
            {"type": "preference_declared", "content": "pref", "confidence": 0.9}
        ]
    })
    msgs = [Message(role="user", content="I prefer " + "detailed " * 40 + "answers", sender_id="u")]
    events = await hybrid_extract(scope, msgs, llm)
    pref_events = [e for e in events if e.kind == "preference_declared"]
    # Rule already produces preference_declared, LLM's should be filtered
    assert len(pref_events) == 1
