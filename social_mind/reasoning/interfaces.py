"""Abstract interfaces for the three-layer reasoning engine.

Layer 1 — StateBackend: how mental state is stored and queried.
Layer 2 — UpdateStrategy: how social events mutate state.
Layer 3 — InferenceEngine: how state becomes prompt context + verifier signal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from social_mind.models import (
    InferenceOptions,
    MentalState,
    PipelineDescriptor,
    PromptContext,
    Scope,
    SocialEvent,
    StateDelta,
    UpdateSummary,
    VerifierSignal,
)


# ---------------------------------------------------------------------------
# Layer 1: State Backend
# ---------------------------------------------------------------------------

class StateBackend(ABC):
    @property
    @abstractmethod
    def backend_id(self) -> str: ...

    @abstractmethod
    async def read_state(self, scope: Scope) -> MentalState: ...

    @abstractmethod
    async def write_delta(self, scope: Scope, delta: StateDelta) -> None: ...

    @abstractmethod
    async def query_entity_state(self, scope: Scope, entity_id: str) -> MentalState: ...

    @abstractmethod
    async def reset(self, scope: Scope) -> None: ...


# ---------------------------------------------------------------------------
# Layer 2: Update Strategy
# ---------------------------------------------------------------------------

class UpdateStrategy(ABC):
    @property
    @abstractmethod
    def strategy_id(self) -> str: ...

    @abstractmethod
    async def apply(
        self,
        event: SocialEvent,
        backend: StateBackend,
        scope: Scope,
    ) -> UpdateSummary: ...

    async def apply_batch(
        self,
        events: list[SocialEvent],
        backend: StateBackend,
        scope: Scope,
    ) -> list[UpdateSummary]:
        return [await self.apply(e, backend, scope) for e in events]


# ---------------------------------------------------------------------------
# Layer 3: Inference Engine
# ---------------------------------------------------------------------------

class InferenceEngine(ABC):
    @property
    @abstractmethod
    def engine_id(self) -> str: ...

    @abstractmethod
    async def build_prompt_context(
        self,
        backend: StateBackend,
        scope: Scope,
        options: InferenceOptions,
    ) -> PromptContext: ...

    @abstractmethod
    async def build_verifier_signal(
        self,
        backend: StateBackend,
        scope: Scope,
        draft_text: str,
    ) -> VerifierSignal: ...


# ---------------------------------------------------------------------------
# Orchestrator (coordinates all three layers)
# ---------------------------------------------------------------------------

class ReasoningPipeline(ABC):
    @abstractmethod
    async def process_events(self, events: list[SocialEvent], scope: Scope) -> None: ...

    @abstractmethod
    async def build_prompt_context(self, scope: Scope, options: InferenceOptions) -> PromptContext: ...

    @abstractmethod
    async def build_verifier_signal(self, scope: Scope, draft_text: str) -> VerifierSignal: ...

    @abstractmethod
    def describe(self) -> PipelineDescriptor: ...
