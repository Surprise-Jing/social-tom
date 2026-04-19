"""Tests for the rule-based event extractor."""

import pytest

from social_mind.extraction.rule_extractor import extract_events
from social_mind.models import Message, Scope


@pytest.fixture
def scope():
    return Scope(agent_id="test", session_key="s1")


def _msg(content: str, sender: str = "user1") -> list[Message]:
    return [Message(role="user", content=content, sender_id=sender)]


@pytest.mark.asyncio
async def test_preference_english(scope):
    events = await extract_events(scope, _msg("I prefer concise answers"))
    assert len(events) >= 1
    assert events[0].kind == "preference_declared"
    assert events[0].confidence >= 0.8


@pytest.mark.asyncio
async def test_preference_chinese(scope):
    events = await extract_events(scope, _msg("我喜欢简短的回复"))
    assert len(events) >= 1
    assert events[0].kind == "preference_declared"


@pytest.mark.asyncio
async def test_commitment_made(scope):
    events = await extract_events(scope, _msg("I'll send the report by Friday"))
    kinds = [e.kind for e in events]
    assert "commitment_made" in kinds


@pytest.mark.asyncio
async def test_commitment_completed(scope):
    events = await extract_events(scope, _msg("Done, I've finished the review"))
    kinds = [e.kind for e in events]
    assert "commitment_completed" in kinds


@pytest.mark.asyncio
async def test_fact_shared(scope):
    events = await extract_events(scope, _msg("By the way, the meeting is at 3pm"))
    kinds = [e.kind for e in events]
    assert "fact_shared" in kinds


@pytest.mark.asyncio
async def test_private_fact(scope):
    events = await extract_events(scope, _msg("Don't tell anyone, but the project is cancelled"))
    kinds = [e.kind for e in events]
    assert "private_fact_detected" in kinds


@pytest.mark.asyncio
async def test_relationship_signal(scope):
    events = await extract_events(scope, _msg("Thank you so much for your help"))
    kinds = [e.kind for e in events]
    assert "relationship_signal" in kinds


@pytest.mark.asyncio
async def test_misunderstanding_repair(scope):
    events = await extract_events(scope, _msg("No, I said 10am, not pm"))
    kinds = [e.kind for e in events]
    assert "misunderstanding_repair" in kinds


@pytest.mark.asyncio
async def test_short_message_ignored(scope):
    events = await extract_events(scope, _msg("ok"))
    assert len(events) == 0


@pytest.mark.asyncio
async def test_no_duplicate_kinds(scope):
    events = await extract_events(scope, _msg("I prefer Python and I strongly prefer async code"))
    kinds = [e.kind for e in events]
    # Only one preference_declared per message
    assert kinds.count("preference_declared") <= 1


@pytest.mark.asyncio
async def test_negative_preference(scope):
    events = await extract_events(scope, _msg("I don't like verbose responses"))
    assert len(events) >= 1
    pref = next(e for e in events if e.kind == "preference_declared")
    assert pref.metadata.get("negative") is True
