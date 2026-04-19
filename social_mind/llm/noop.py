"""No-op and stub LLM providers for testing."""

from __future__ import annotations

from typing import Any

from social_mind.llm.base import LlmProvider


class NoopProvider(LlmProvider):
    """Always unavailable — forces rule-only fallback paths."""

    async def reason(self, system_prompt: str, user_prompt: str) -> Any:
        raise RuntimeError("NoopProvider cannot make LLM calls")

    def is_available(self) -> bool:
        return False


class StubProvider(LlmProvider):
    """Returns a fixed response — useful for deterministic tests."""

    def __init__(self, response: Any = None) -> None:
        self._response = response

    async def reason(self, system_prompt: str, user_prompt: str) -> Any:
        return self._response

    def is_available(self) -> bool:
        return True


class RecordingProvider(LlmProvider):
    """Records all calls for assertion in tests, delegates to an inner provider."""

    def __init__(self, inner: LlmProvider | None = None) -> None:
        self._inner = inner or NoopProvider()
        self.calls: list[tuple[str, str]] = []

    async def reason(self, system_prompt: str, user_prompt: str) -> Any:
        self.calls.append((system_prompt, user_prompt))
        return await self._inner.reason(system_prompt, user_prompt)

    def is_available(self) -> bool:
        return self._inner.is_available()
