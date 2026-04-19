"""In-memory state store — used for testing and lightweight scenarios."""

from __future__ import annotations

from social_mind.models import (
    Belief,
    BeliefScope,
    Commitment,
    Entity,
    Preference,
    Relation,
    SocialEvent,
    StateSnapshot,
    _now_iso,
)
from social_mind.state.base import StateStore


def _scope_key(agent_id: str, session_key: str | None = None) -> str:
    return f"{agent_id}:{session_key}" if session_key else agent_id


class MemoryStore(StateStore):
    """Dict-backed store with no persistence.  Thread-unsafe — one per event loop."""

    def __init__(self) -> None:
        self._entities: dict[str, Entity] = {}
        self._beliefs: dict[str, Belief] = {}
        self._relations: list[Relation] = []
        self._preferences: list[Preference] = []
        self._commitments: dict[str, Commitment] = {}
        self._events: list[SocialEvent] = []

    async def init(self) -> None:
        pass

    # -- Entity -----------------------------------------------------------

    async def upsert_entity(self, entity: Entity) -> None:
        key = f"{_scope_key(entity.agent_id, entity.session_key)}:{entity.entity_id}"
        self._entities[key] = entity

    async def get_entity(self, agent_id: str, entity_id: str) -> Entity | None:
        for e in self._entities.values():
            if e.agent_id == agent_id and e.entity_id == entity_id:
                return e
        return None

    # -- Belief -----------------------------------------------------------

    async def upsert_belief(self, belief: Belief) -> None:
        key = f"{_scope_key(belief.agent_id, belief.session_key)}:{belief.subject_id}:{belief.key}"
        self._beliefs[key] = belief

    async def query_beliefs(
        self,
        agent_id: str,
        *,
        subject_id: str | None = None,
        scope: BeliefScope | None = None,
        session_key: str | None = None,
        belief_key: str | None = None,
    ) -> list[Belief]:
        out: list[Belief] = []
        for b in self._beliefs.values():
            if b.agent_id != agent_id:
                continue
            if session_key is not None and b.session_key != session_key:
                continue
            if subject_id is not None and b.subject_id != subject_id:
                continue
            if scope is not None and b.scope != scope:
                continue
            if belief_key is not None and b.key != belief_key:
                continue
            out.append(b)
        return out

    # -- Relation ---------------------------------------------------------

    async def upsert_relation(self, relation: Relation) -> None:
        for i, r in enumerate(self._relations):
            if (
                r.agent_id == relation.agent_id
                and r.from_entity == relation.from_entity
                and r.to_entity == relation.to_entity
            ):
                self._relations[i] = relation
                return
        self._relations.append(relation)

    async def query_relations(self, agent_id: str, entity_id: str) -> list[Relation]:
        return [
            r
            for r in self._relations
            if r.agent_id == agent_id
            and (r.from_entity == entity_id or r.to_entity == entity_id)
        ]

    # -- Preference -------------------------------------------------------

    async def upsert_preference(self, pref: Preference) -> None:
        for i, p in enumerate(self._preferences):
            if (
                p.agent_id == pref.agent_id
                and p.entity_id == pref.entity_id
                and p.category == pref.category
            ):
                self._preferences[i] = pref
                return
        self._preferences.append(pref)

    async def query_preferences(
        self,
        agent_id: str,
        *,
        entity_id: str | None = None,
        category: str | None = None,
        session_key: str | None = None,
    ) -> list[Preference]:
        out: list[Preference] = []
        for p in self._preferences:
            if p.agent_id != agent_id:
                continue
            if session_key is not None and p.session_key != session_key:
                continue
            if entity_id is not None and p.entity_id != entity_id:
                continue
            if category is not None and p.category != category:
                continue
            out.append(p)
        return out

    # -- Commitment -------------------------------------------------------

    async def upsert_commitment(self, c: Commitment) -> None:
        key = f"{_scope_key(c.agent_id, c.session_key)}:{c.commitment_id}"
        self._commitments[key] = c

    async def query_active_commitments(
        self, agent_id: str, session_key: str | None = None
    ) -> list[Commitment]:
        return [
            c
            for c in self._commitments.values()
            if c.agent_id == agent_id
            and (session_key is None or c.session_key == session_key)
            and c.status in ("active", "overdue")
        ]

    # -- Event log --------------------------------------------------------

    async def append_event(self, event: SocialEvent) -> None:
        self._events.append(event)

    async def query_recent_events(
        self, agent_id: str, limit: int = 50, session_key: str | None = None
    ) -> list[SocialEvent]:
        filtered = [
            e
            for e in self._events
            if e.agent_id == agent_id
            and (session_key is None or e.session_key == session_key)
        ]
        return filtered[-limit:]

    # -- Snapshot & reset -------------------------------------------------

    async def export_snapshot(
        self, agent_id: str, session_key: str | None = None
    ) -> StateSnapshot:
        return StateSnapshot(
            agent_id=agent_id,
            session_key=session_key,
            entities=[
                e
                for e in self._entities.values()
                if e.agent_id == agent_id
                and (session_key is None or e.session_key == session_key)
            ],
            beliefs=await self.query_beliefs(agent_id, session_key=session_key),
            relations=[
                r
                for r in self._relations
                if r.agent_id == agent_id
                and (session_key is None or r.session_key == session_key)
            ],
            preferences=await self.query_preferences(agent_id, session_key=session_key),
            commitments=[
                c
                for c in self._commitments.values()
                if c.agent_id == agent_id
                and (session_key is None or c.session_key == session_key)
            ],
            recent_events=await self.query_recent_events(agent_id, 100, session_key),
        )

    async def reset(self, agent_id: str, session_key: str | None = None) -> None:
        def _match_scope(aid: str, skey: str | None) -> bool:
            return aid == agent_id and (session_key is None or skey == session_key)

        self._entities = {
            k: v for k, v in self._entities.items() if not _match_scope(v.agent_id, v.session_key)
        }
        self._beliefs = {
            k: v
            for k, v in self._beliefs.items()
            if not _match_scope(v.agent_id, v.session_key)
        }
        self._relations = [
            r for r in self._relations if not _match_scope(r.agent_id, r.session_key)
        ]
        self._preferences = [
            p for p in self._preferences if not _match_scope(p.agent_id, p.session_key)
        ]
        self._commitments = {
            k: v
            for k, v in self._commitments.items()
            if not _match_scope(v.agent_id, v.session_key)
        }
        self._events = [
            e for e in self._events if not _match_scope(e.agent_id, e.session_key)
        ]
