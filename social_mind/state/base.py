"""Abstract base class for persistent state storage."""

from __future__ import annotations

from abc import ABC, abstractmethod

from social_mind.models import (
    Belief,
    BeliefScope,
    Commitment,
    Entity,
    Preference,
    Relation,
    SocialEvent,
    StateSnapshot,
)


class StateStore(ABC):
    """Fine-grained CRUD for social-state persistence."""

    @abstractmethod
    async def init(self) -> None: ...

    # -- Entity --
    @abstractmethod
    async def upsert_entity(self, entity: Entity) -> None: ...

    @abstractmethod
    async def get_entity(self, agent_id: str, entity_id: str) -> Entity | None: ...

    # -- Belief --
    @abstractmethod
    async def upsert_belief(self, belief: Belief) -> None: ...

    @abstractmethod
    async def query_beliefs(
        self,
        agent_id: str,
        *,
        subject_id: str | None = None,
        scope: BeliefScope | None = None,
        session_key: str | None = None,
        belief_key: str | None = None,
    ) -> list[Belief]: ...

    # -- Relation --
    @abstractmethod
    async def upsert_relation(self, relation: Relation) -> None: ...

    @abstractmethod
    async def query_relations(self, agent_id: str, entity_id: str) -> list[Relation]: ...

    # -- Preference --
    @abstractmethod
    async def upsert_preference(self, pref: Preference) -> None: ...

    @abstractmethod
    async def query_preferences(
        self,
        agent_id: str,
        *,
        entity_id: str | None = None,
        category: str | None = None,
        session_key: str | None = None,
    ) -> list[Preference]: ...

    # -- Commitment --
    @abstractmethod
    async def upsert_commitment(self, commitment: Commitment) -> None: ...

    @abstractmethod
    async def query_active_commitments(
        self, agent_id: str, session_key: str | None = None
    ) -> list[Commitment]: ...

    # -- Event log --
    @abstractmethod
    async def append_event(self, event: SocialEvent) -> None: ...

    @abstractmethod
    async def query_recent_events(
        self, agent_id: str, limit: int = 50, session_key: str | None = None
    ) -> list[SocialEvent]: ...

    # -- Snapshot & reset --
    @abstractmethod
    async def export_snapshot(
        self, agent_id: str, session_key: str | None = None
    ) -> StateSnapshot: ...

    @abstractmethod
    async def reset(self, agent_id: str, session_key: str | None = None) -> None: ...
