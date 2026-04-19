"""Epistemic state backend — V2 enhanced.

Extends :class:`RelationalBackend` with in-memory epistemic state caching
(knowledge map, desire conflicts, emotional states, novelty).
"""

from __future__ import annotations

from social_mind.models import MentalState, Scope, StateDelta
from social_mind.reasoning.backends.relational import RelationalBackend
from social_mind.state.base import StateStore
from social_mind.state.epistemic_ext import (
    EXTENSION_KEY,
    EpistemicState,
    merge,
    read_from_extensions,
)


class EpistemicBackend(RelationalBackend):
    """Relational backend + epistemic extension cache."""

    def __init__(self, store: StateStore) -> None:
        super().__init__(store)
        self._cache: dict[str, EpistemicState] = {}

    @property
    def backend_id(self) -> str:  # type: ignore[override]
        return "epistemic"

    def _key(self, scope: Scope) -> str:
        return f"{scope.agent_id}:{scope.session_key or ''}"

    async def read_state(self, scope: Scope) -> MentalState:
        base = await super().read_state(scope)
        cached = self._cache.get(self._key(scope))
        epistemic = cached if cached else read_from_extensions(base.extensions)
        base.extensions = {**base.extensions, EXTENSION_KEY: epistemic}
        return base

    async def write_delta(self, scope: Scope, delta: StateDelta) -> None:
        await super().write_delta(scope, delta)
        ep_delta = delta.extensions.get(EXTENSION_KEY) if delta.extensions else None
        if isinstance(ep_delta, EpistemicState):
            key = self._key(scope)
            existing = self._cache.get(key) or read_from_extensions(None)
            self._cache[key] = merge(existing, ep_delta)

    async def reset(self, scope: Scope) -> None:
        await super().reset(scope)
        self._cache.pop(self._key(scope), None)

    @staticmethod
    def factory(store: StateStore):
        return lambda _cfg: EpistemicBackend(store)
