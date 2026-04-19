"""MindEngine — top-level entry point for the Social Mind reasoning library.

Coordinates event extraction, reasoning pipeline, and state management.
"""

from __future__ import annotations

from typing import Callable

from social_mind.extraction.rule_extractor import extract_events as rule_extract
from social_mind.models import (
    InferenceOptions,
    Message,
    PromptContext,
    Scope,
    SocialEvent,
    StateSnapshot,
    VerifierDecision,
)
from social_mind.reasoning.interfaces import ReasoningPipeline
from social_mind.state.base import StateStore

# Type alias for extractor functions (rule_extract or hybrid_extract)
Extractor = Callable[[Scope, list[Message]], object]  # returns Awaitable[list[SocialEvent]]


class MindEngine:
    """Main façade — extract events, update state, build context, verify output."""

    def __init__(
        self,
        pipeline: ReasoningPipeline,
        store: StateStore,
        extractor: Extractor | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._store = store
        self._extract = extractor or rule_extract

    async def process_inbound(self, scope: Scope, messages: list[Message]) -> None:
        """Extract social events from messages and update mental state."""
        if not messages:
            return
        events: list[SocialEvent] = await self._extract(scope, messages)  # type: ignore[misc]
        if events:
            await self._pipeline.process_events(events, scope)

    async def build_context(
        self, scope: Scope, options: InferenceOptions | None = None
    ) -> PromptContext:
        """Generate prompt context from current mental state."""
        return await self._pipeline.build_prompt_context(
            scope, options or InferenceOptions()
        )

    async def verify_output(self, scope: Scope, draft: str) -> VerifierDecision:
        """Check a draft reply for boundary violations."""
        signal = await self._pipeline.build_verifier_signal(scope, draft)
        return VerifierDecision(
            action=signal.recommendation,
            reasons=[v.explanation for v in signal.violations],
            signal=signal,
            safe_reply=(
                "[This response was blocked by the social safety policy.]"
                if signal.recommendation == "block"
                else None
            ),
        )

    async def export_snapshot(self, scope: Scope) -> StateSnapshot:
        """Export a serialisable snapshot of all social state for this scope."""
        return await self._store.export_snapshot(scope.agent_id, scope.session_key)

    async def reset(self, scope: Scope) -> None:
        """Clear all state for this scope."""
        await self._store.reset(scope.agent_id, scope.session_key)
