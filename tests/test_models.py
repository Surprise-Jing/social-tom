"""Tests for core data models."""

from social_mind.models import (
    Belief,
    Commitment,
    Entity,
    MentalState,
    Message,
    Preference,
    Relation,
    Scope,
    SocialEvent,
    StateDelta,
    _new_id,
    _now_iso,
)


def test_scope_frozen():
    s = Scope(agent_id="a", session_key="s")
    assert s.agent_id == "a"
    try:
        s.agent_id = "b"  # type: ignore
        assert False, "Should be frozen"
    except AttributeError:
        pass


def test_new_id_uniqueness():
    ids = {_new_id() for _ in range(100)}
    assert len(ids) == 100


def test_now_iso_format():
    ts = _now_iso()
    assert "T" in ts
    assert ts.endswith("+00:00") or ts.endswith("Z")


def test_entity_defaults():
    e = Entity(entity_id="e1", agent_id="a1")
    assert e.aliases == []
    assert e.metadata == {}


def test_belief_creation():
    b = Belief(
        agent_id="a", subject_id="bob", key="likes_coffee",
        value="true", scope="shared", confidence=0.9, source_event_id="evt1",
    )
    assert b.scope == "shared"
    assert b.confidence == 0.9


def test_mental_state_empty():
    ms = MentalState()
    assert ms.beliefs == []
    assert ms.extensions == {}


def test_state_delta_defaults():
    d = StateDelta()
    assert d.upsert_beliefs == []
    assert d.append_events == []


def test_message_fields():
    m = Message(role="user", content="hello", sender_id="u1")
    assert m.sender_name is None
    assert m.metadata == {}


def test_social_event_defaults():
    e = SocialEvent(event_id="e1", agent_id="a1", kind="fact_shared", content="test")
    assert e.scope == "shared"
    assert e.confidence == 0.5
