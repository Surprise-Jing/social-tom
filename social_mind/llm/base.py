"""Abstract LLM provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LlmProvider(ABC):
    """Unified interface for LLM calls used by the reasoning engine."""

    @abstractmethod
    async def reason(self, system_prompt: str, user_prompt: str) -> Any:
        """Send system + user messages to an LLM and return the parsed response."""
        ...

    @abstractmethod
    def is_available(self) -> bool: ...

    @property
    def budget_tokens(self) -> int:
        return 0


class LlmUnavailableError(Exception):
    pass
