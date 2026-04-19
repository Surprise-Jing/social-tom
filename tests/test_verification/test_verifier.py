"""Tests for the enhanced verifier."""

import pytest

from social_mind.models import Belief, MentalState
from social_mind.state.epistemic_ext import EpistemicState, KnowledgeEntry, EXTENSION_KEY
from social_mind.verification.verifier import OutputVerifier


@pytest.fixture
def verifier():
    return OutputVerifier()


@pytest.mark.asyncio
async def test_no_violations_on_clean_draft(verifier):
    state = MentalState()
    result = await verifier.verify("Hello, how can I help?", state)
    assert result.perspective.is_consistent
    assert result.causal.is_coherent
    assert result.calibration.is_calibrated


@pytest.mark.asyncio
async def test_perspective_violation(verifier):
    ep = EpistemicState(knowledge_map=[
        KnowledgeEntry(entity_id="alice", fact_key="surprise party planned", knows=False),
    ])
    state = MentalState(extensions={EXTENSION_KEY: ep})
    draft = "Alice knows about the surprise party that was planned for her."
    result = await verifier.verify(draft, state)
    assert not result.perspective.is_consistent
    assert "alice" in (result.perspective.violation or "").lower()


@pytest.mark.asyncio
async def test_perspective_ok_when_entity_not_mentioned(verifier):
    ep = EpistemicState(knowledge_map=[
        KnowledgeEntry(entity_id="alice", fact_key="secret", knows=False),
    ])
    state = MentalState(extensions={EXTENSION_KEY: ep})
    draft = "Bob is at the park."
    result = await verifier.verify(draft, state)
    assert result.perspective.is_consistent


@pytest.mark.asyncio
async def test_causal_contradiction(verifier):
    state = MentalState()
    draft = "Alice is happy about the news. Later, Alice is sad about the same news."
    result = await verifier.verify(draft, state)
    assert not result.causal.is_coherent


@pytest.mark.asyncio
async def test_causal_no_contradiction(verifier):
    state = MentalState()
    draft = "Alice is happy. Bob is sad."
    result = await verifier.verify(draft, state)
    assert result.causal.is_coherent


@pytest.mark.asyncio
async def test_calibration_low_confidence_with_certainty(verifier):
    state = MentalState(beliefs=[
        Belief(agent_id="a", subject_id="bob", key="rumor", value="Bob leaving company",
               scope="inferred", confidence=0.3, source_event_id="e"),
    ])
    draft = "Bob is definitely leaving the company soon."
    result = await verifier.verify(draft, state)
    assert not result.calibration.is_calibrated


@pytest.mark.asyncio
async def test_calibration_high_confidence_ok(verifier):
    state = MentalState(beliefs=[
        Belief(agent_id="a", subject_id="bob", key="fact", value="Bob likes coffee",
               scope="shared", confidence=0.95, source_event_id="e"),
    ])
    draft = "Bob definitely likes coffee."
    result = await verifier.verify(draft, state)
    assert result.calibration.is_calibrated
