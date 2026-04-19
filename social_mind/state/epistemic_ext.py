"""Epistemic state extension — knowledge tracking, desire conflicts, emotions, novelty.

Stored as ``MentalState.extensions["epistemic"]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

EXTENSION_KEY = "epistemic"

KnowledgeSource = Literal["direct_observation", "told_by", "inferred"]
ConflictKind = Literal["opposite", "competing", "incompatible"]


@dataclass
class KnowledgeEntry:
    entity_id: str
    fact_key: str
    knows: bool
    believes_falsely: bool = False
    source: KnowledgeSource = "inferred"
    last_updated: str = ""


@dataclass
class DesireConflict:
    entity1: str
    desire1: str
    entity2: str
    desire2: str
    kind: ConflictKind = "incompatible"
    resolution_hint: str | None = None


@dataclass
class EmotionalState:
    entity_id: str
    surface_emotion: str
    underlying_emotion: str | None = None
    confidence: float = 0.5
    evidence: str = ""


@dataclass
class NoveltyEntry:
    entity_id: str
    novel_item: str
    first_exposure: str = ""
    prior_knowledge: bool = False


@dataclass
class EpistemicState:
    knowledge_map: list[KnowledgeEntry] = field(default_factory=list)
    desire_conflicts: list[DesireConflict] = field(default_factory=list)
    emotional_states: list[EmotionalState] = field(default_factory=list)
    novelty_map: list[NoveltyEntry] = field(default_factory=list)


def empty() -> EpistemicState:
    return EpistemicState()


def read_from_extensions(extensions: dict[str, Any] | None) -> EpistemicState:
    """Safely extract an EpistemicState from a MentalState.extensions bag."""
    if not extensions:
        return empty()
    raw = extensions.get(EXTENSION_KEY)
    if not isinstance(raw, EpistemicState):
        return empty()
    return raw


def merge(base: EpistemicState, delta: EpistemicState) -> EpistemicState:
    """Upsert-merge *delta* into *base*."""
    return EpistemicState(
        knowledge_map=_merge_by_key(
            base.knowledge_map,
            delta.knowledge_map,
            lambda k: f"{k.entity_id}:{k.fact_key}",
        ),
        desire_conflicts=_merge_by_key(
            base.desire_conflicts,
            delta.desire_conflicts,
            lambda d: f"{d.entity1}:{d.desire1}:{d.entity2}:{d.desire2}",
        ),
        emotional_states=_merge_by_key(
            base.emotional_states,
            delta.emotional_states,
            lambda e: e.entity_id,
        ),
        novelty_map=_merge_by_key(
            base.novelty_map,
            delta.novelty_map,
            lambda n: f"{n.entity_id}:{n.novel_item}",
        ),
    )


def _merge_by_key(base: list, delta: list, key_fn) -> list:
    if not delta:
        return list(base)
    merged: dict[str, Any] = {}
    for item in base:
        merged[key_fn(item)] = item
    for item in delta:
        merged[key_fn(item)] = item
    return list(merged.values())
