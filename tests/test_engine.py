"""Tests for the core MindEngine."""

import pytest

from social_mind.engine import MindEngine
from social_mind.models import InferenceOptions, Message, Scope
from social_mind.reasoning.backends.relational import RelationalBackend
from social_mind.reasoning.engines.template import TemplateEngine
from social_mind.reasoning.orchestrator import DefaultPipeline
from social_mind.reasoning.strategies.rule_based import RuleBasedStrategy
from social_mind.state.memory import MemoryStore


@pytest.fixture
def engine():
    store = MemoryStore()
    backend = RelationalBackend(store)
    strategy = RuleBasedStrategy()
    eng = TemplateEngine()
    pipeline = DefaultPipeline(backend, strategy, eng)
    return MindEngine(pipeline, store)


@pytest.mark.asyncio
async def test_process_inbound_extracts_events(engine):
    scope = Scope(agent_id="a", session_key="s")
    msgs = [Message(role="user", content="I prefer concise answers", sender_id="user1")]
    await engine.process_inbound(scope, msgs)
    snap = await engine.export_snapshot(scope)
    assert len(snap.recent_events) > 0


@pytest.mark.asyncio
async def test_process_inbound_empty(engine):
    scope = Scope(agent_id="a", session_key="s")
    await engine.process_inbound(scope, [])
    snap = await engine.export_snapshot(scope)
    assert len(snap.recent_events) == 0


@pytest.mark.asyncio
async def test_build_context(engine):
    scope = Scope(agent_id="a", session_key="s")
    msgs = [Message(role="user", content="I strongly prefer detailed responses", sender_id="u")]
    await engine.process_inbound(scope, msgs)
    ctx = await engine.build_context(scope, InferenceOptions(budget_chars=2000))
    assert isinstance(ctx.text, str)


@pytest.mark.asyncio
async def test_verify_output_safe(engine):
    scope = Scope(agent_id="a", session_key="s")
    decision = await engine.verify_output(scope, "Hello, how can I help?")
    assert decision.action == "allow"


@pytest.mark.asyncio
async def test_reset_clears_state(engine):
    scope = Scope(agent_id="a", session_key="s")
    msgs = [Message(role="user", content="I prefer short answers", sender_id="u")]
    await engine.process_inbound(scope, msgs)
    await engine.reset(scope)
    snap = await engine.export_snapshot(scope)
    assert len(snap.recent_events) == 0
    assert len(snap.preferences) == 0
