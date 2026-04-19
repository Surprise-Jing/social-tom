"""Relational state backend — V1 default.

Wraps a StateStore for the reasoning engine layer.
"""

from __future__ import annotations

from social_mind.config import ReasoningConfig
from social_mind.models import (
    MentalState,
    Scope,
    StateDelta,
)
from social_mind.reasoning.interfaces import StateBackend
from social_mind.state.base import StateStore


class RelationalBackend(StateBackend):
    """Thin adapter that delegates all reads/writes to a :class:`StateStore`."""

    def __init__(self, store: StateStore) -> None:
        self._store = store

    @property
    def backend_id(self) -> str:
        return "relational"

    async def read_state(self, scope: Scope) -> MentalState:
        snap = await self._store.export_snapshot(scope.agent_id, scope.session_key)
        return MentalState(
            beliefs=snap.beliefs,
            relations=snap.relations,
            preferences=snap.preferences,
            commitments=snap.commitments,
            entities=snap.entities,
            recent_events=snap.recent_events,
        )

    async def write_delta(self, scope: Scope, delta: StateDelta) -> None:
        for e in delta.upsert_entities:
            await self._store.upsert_entity(e)
        for b in delta.upsert_beliefs:
            await self._store.upsert_belief(b)
        for r in delta.upsert_relations:
            await self._store.upsert_relation(r)
        for p in delta.upsert_preferences:
            await self._store.upsert_preference(p)
        for c in delta.upsert_commitments:
            await self._store.upsert_commitment(c)
        for ev in delta.append_events:
            await self._store.append_event(ev)

    async def query_entity_state(self, scope: Scope, entity_id: str) -> MentalState:
        beliefs = await self._store.query_beliefs(
            scope.agent_id, subject_id=entity_id, session_key=scope.session_key
        )
        relations = await self._store.query_relations(scope.agent_id, entity_id)
        preferences = await self._store.query_preferences(
            scope.agent_id, entity_id=entity_id, session_key=scope.session_key
        )
        all_commitments = await self._store.query_active_commitments(
            scope.agent_id, scope.session_key
        )
        commitments = [
            c for c in all_commitments
            if c.maker_id == entity_id or c.receiver_id == entity_id
        ]
        all_events = await self._store.query_recent_events(
            scope.agent_id, 200, scope.session_key
        )
        visible_events = [
            e for e in all_events
            if not e.present_agent_ids or entity_id in e.present_agent_ids
        ]
        entity = await self._store.get_entity(scope.agent_id, entity_id)

        return MentalState(
            beliefs=beliefs,
            relations=relations,
            preferences=preferences,
            commitments=commitments,
            entities=[entity] if entity else [],
            recent_events=visible_events,
        )

    async def reset(self, scope: Scope) -> None:
        await self._store.reset(scope.agent_id, scope.session_key)

    @staticmethod
    def factory(store: StateStore):
        """Return a factory callable suitable for :class:`ReasoningRegistry`."""
        return lambda _cfg: RelationalBackend(store)
