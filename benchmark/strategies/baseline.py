"""Baseline strategy — direct LLM prompt, no ToM enhancement."""

from __future__ import annotations

from social_mind.llm.base import LlmProvider


async def baseline_answer(
    system_prompt: str,
    user_prompt: str,
    llm: LlmProvider,
) -> str:
    """Send the prompt directly to the LLM and return the raw output."""
    result = await llm.reason(system_prompt, user_prompt)
    return result if isinstance(result, str) else str(result)
