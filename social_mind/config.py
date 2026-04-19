"""Configuration definitions for the Social Mind reasoning library."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from social_mind.llm.base import LlmProvider

ReasoningPreset = Literal[
    "default",
    "perspective_aware",
    "belief_tracking",
    "privacy_strict",
    "probabilistic",
    "enhanced",
]


@dataclass
class ReasoningConfig:
    backend: str | None = None
    strategy: str | None = None
    engine: str | None = None
    preset: ReasoningPreset | None = None
    depth: int = 1
    max_agents: int = 10
    llm_provider: LlmProvider | None = None


@dataclass
class MindConfig:
    enabled: bool = True
    allowed_chat_types: list[str] = field(default_factory=lambda: ["direct", "group", "channel"])

    extraction_mode: Literal["rules", "hybrid"] = "rules"
    extraction_llm_fallback: bool = False

    verification_mode: Literal["warn", "block"] = "warn"
    verification_strict_agents: list[str] = field(default_factory=list)

    prompt_style: Literal["strict", "balanced", "relationship_heavy"] = "balanced"
    prompt_max_tokens: int = 2000

    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    preset: Literal["minimal", "balanced", "safety_first", "full"] = "balanced"
