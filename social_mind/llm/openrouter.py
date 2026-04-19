"""OpenRouter LLM provider — used by benchmark evaluation and hybrid extraction."""

from __future__ import annotations

import json
from typing import Any

import httpx

from social_mind.llm.base import LlmProvider, LlmUnavailableError


class OpenRouterProvider(LlmProvider):
    """Calls OpenRouter's chat completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "anthropic/claude-haiku-4-5",
        timeout: float = 30.0,
        temperature: float = 0.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._temperature = temperature
        self._client = httpx.AsyncClient(timeout=timeout)

    async def reason(self, system_prompt: str, user_prompt: str) -> Any:
        if not self._api_key:
            raise LlmUnavailableError("No API key configured")

        resp = await self._client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/social-tom/social-tom",
                "X-Title": "Social ToM Eval",
            },
            json={
                "model": self._model,
                "temperature": self._temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        # Try JSON parse
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return text

    def is_available(self) -> bool:
        return bool(self._api_key)

    async def close(self) -> None:
        await self._client.aclose()
