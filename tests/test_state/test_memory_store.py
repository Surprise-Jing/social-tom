"""Tests for the MemoryStore and epistemic extension."""

import pytest

from social_mind.models import Belief, Commitment, Entity, Preference, Relation, SocialEvent
from social_mind.state.memory import MemoryStore


@pytest.fixture
def store():
    return MemoryStore()


@pytest.mark.asyncio
async def test_entity_crud(store):
    e = Entity(entity_id="u1", agent_id="a1", display_name="Alice")
    await store.upsert_entity(e)
    got = await store.get_entity("a1", "u1")
    assert got is not None
    assert got.display_name == "Alice"


@pytest.mark.asyncio
async def test_belief_upsert_and_query(store):
    b = Belief(agent_id="a", subject_id="bob", key="k1", value="v1",
               scope="shared", confidence=0.8, source_event_id="e1")
    await store.upsert_belief(b)
    results = await store.query_beliefs("a", subject_id="bob")
    assert len(results) == 1
    assert results[0].value == "v1"


@pytest.mark.asyncio
async def test_belief_scope_filter(store):
    for scope in ("shared", "private"):
        await store.upsert_belief(Belief(
            agent_id="a", subject_id="x", key=f"k-{scope}", value="v",
            scope=scope, confidence=0.5, source_event_id="e"))
    shared = await store.query_beliefs("a", scope="shared")
    assert len(shared) == 1


@pytest.mark.asyncio
async def test_relation_upsert_dedup(store):
    r = Relation(agent_id="a", from_entity="a1", to_entity="b1", kind="trust")
    await store.upsert_relation(r)
    await store.upsert_relation(Relation(agent_id="a", from_entity="a1", to_entity="b1", kind="close"))
    rels = await store.query_relations("a", "a1")
    assert len(rels) == 1
    assert rels[0].kind == "close"


@pytest.mark.asyncio
async def test_preference_upsert_dedup(store):
    await store.upsert_preference(Preference(agent_id="a", entity_id="u", category="tone", value="casual"))
    await store.upsert_preference(Preference(agent_id="a", entity_id="u", category="tone", value="formal"))
    prefs = await store.query_preferences("a", entity_id="u")
    assert len(prefs) == 1
    assert prefs[0].value == "formal"


@pytest.mark.asyncio
async def test_commitment_active_query(store):
    await store.upsert_commitment(Commitment(
        agent_id="a", commitment_id="c1", maker_id="u", receiver_id="v",
        content="send report", status="active"))
    await store.upsert_commitment(Commitment(
        agent_id="a", commitment_id="c2", maker_id="u", receiver_id="v",
        content="done", status="completed"))
    active = await store.query_active_commitments("a")
    assert len(active) == 1
    assert active[0].commitment_id == "c1"


@pytest.mark.asyncio
async def test_event_log(store):
    for i in range(5):
        await store.append_event(SocialEvent(
            event_id=f"e{i}", agent_id="a", kind="fact_shared", content=f"fact {i}"))
    recent = await store.query_recent_events("a", limit=3)
    assert len(recent) == 3
    assert recent[-1].event_id == "e4"


@pytest.mark.asyncio
async def test_snapshot_export(store):
    await store.upsert_entity(Entity(entity_id="u1", agent_id="a"))
    await store.upsert_belief(Belief(
        agent_id="a", subject_id="u1", key="k", value="v",
        scope="shared", confidence=0.9, source_event_id="e"))
    snap = await store.export_snapshot("a")
    assert len(snap.entities) == 1
    assert len(snap.beliefs) == 1


@pytest.mark.asyncio
async def test_reset_isolates_scopes(store):
    await store.upsert_belief(Belief(
        agent_id="a", subject_id="x", key="k1", value="v",
        scope="shared", confidence=0.5, source_event_id="e", session_key="s1"))
    await store.upsert_belief(Belief(
        agent_id="a", subject_id="x", key="k2", value="v",
        scope="shared", confidence=0.5, source_event_id="e", session_key="s2"))
    await store.reset("a", "s1")
    remaining = await store.query_beliefs("a")
    assert len(remaining) == 1
    assert remaining[0].session_key == "s2"
