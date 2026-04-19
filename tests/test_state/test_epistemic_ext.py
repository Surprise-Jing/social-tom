"""Tests for the epistemic state extension."""

from social_mind.state.epistemic_ext import (
    DesireConflict,
    EmotionalState,
    EpistemicState,
    KnowledgeEntry,
    NoveltyEntry,
    empty,
    merge,
    read_from_extensions,
    EXTENSION_KEY,
)


def test_empty():
    e = empty()
    assert e.knowledge_map == []
    assert e.desire_conflicts == []


def test_read_from_none():
    assert read_from_extensions(None).knowledge_map == []


def test_read_from_valid():
    ep = EpistemicState(knowledge_map=[KnowledgeEntry(entity_id="a", fact_key="f1", knows=True)])
    result = read_from_extensions({EXTENSION_KEY: ep})
    assert len(result.knowledge_map) == 1


def test_read_from_wrong_type():
    result = read_from_extensions({EXTENSION_KEY: "not an EpistemicState"})
    assert result.knowledge_map == []


def test_merge_knowledge():
    base = EpistemicState(knowledge_map=[
        KnowledgeEntry(entity_id="a", fact_key="f1", knows=True),
    ])
    delta = EpistemicState(knowledge_map=[
        KnowledgeEntry(entity_id="a", fact_key="f1", knows=False),  # update
        KnowledgeEntry(entity_id="b", fact_key="f2", knows=True),  # new
    ])
    merged = merge(base, delta)
    assert len(merged.knowledge_map) == 2
    a_entry = next(k for k in merged.knowledge_map if k.entity_id == "a")
    assert a_entry.knows is False  # updated


def test_merge_desire_conflicts():
    base = EpistemicState(desire_conflicts=[
        DesireConflict(entity1="a", desire1="x", entity2="b", desire2="y"),
    ])
    delta = EpistemicState(desire_conflicts=[
        DesireConflict(entity1="c", desire1="p", entity2="d", desire2="q"),
    ])
    merged = merge(base, delta)
    assert len(merged.desire_conflicts) == 2


def test_merge_emotional_states_overwrite():
    base = EpistemicState(emotional_states=[
        EmotionalState(entity_id="a", surface_emotion="happy"),
    ])
    delta = EpistemicState(emotional_states=[
        EmotionalState(entity_id="a", surface_emotion="sad"),
    ])
    merged = merge(base, delta)
    assert len(merged.emotional_states) == 1
    assert merged.emotional_states[0].surface_emotion == "sad"


def test_merge_novelty():
    base = EpistemicState(novelty_map=[
        NoveltyEntry(entity_id="a", novel_item="toy"),
    ])
    delta = EpistemicState()
    merged = merge(base, delta)
    assert len(merged.novelty_map) == 1
