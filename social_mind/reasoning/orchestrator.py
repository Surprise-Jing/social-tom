"""Default reasoning pipeline — coordinates the three-layer architecture."""

from __future__ import annotations

from social_mind.models import (
    InferenceOptions,
    PipelineDescriptor,
    PromptContext,
    Scope,
    SocialEvent,
    VerifierSignal,
)
from social_mind.reasoning.interfaces import (
    InferenceEngine,
    ReasoningPipeline,
    StateBackend,
    UpdateStrategy,
)


class DefaultPipeline(ReasoningPipeline):
    """Wires backend → strategy → engine with no extra overhead."""

    def __init__(
        self,
        backend: StateBackend,
        strategy: UpdateStrategy,
        engine: InferenceEngine,
        preset_name: str | None = None,
    ) -> None:
        self._backend = backend
        self._strategy = strategy
        self._engine = engine
        self._preset = preset_name

    async def process_events(self, events: list[SocialEvent], scope: Scope) -> None:
        await self._strategy.apply_batch(events, self._backend, scope)

    async def build_prompt_context(
        self, scope: Scope, options: InferenceOptions
    ) -> PromptContext:
        return await self._engine.build_prompt_context(self._backend, scope, options)

    async def build_verifier_signal(
        self, scope: Scope, draft_text: str
    ) -> VerifierSignal:
        return await self._engine.build_verifier_signal(self._backend, scope, draft_text)

    def describe(self) -> PipelineDescriptor:
        return PipelineDescriptor(
            backend=self._backend.backend_id,
            strategy=self._strategy.strategy_id,
            engine=self._engine.engine_id,
            preset=self._preset,
        )
