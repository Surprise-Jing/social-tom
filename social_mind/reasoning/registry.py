"""Reasoning registry — factory functions for three-layer components + preset map."""

from __future__ import annotations

from typing import Callable

from social_mind.config import ReasoningConfig, ReasoningPreset
from social_mind.reasoning.interfaces import (
    InferenceEngine,
    ReasoningPipeline,
    StateBackend,
    UpdateStrategy,
)
from social_mind.reasoning.orchestrator import DefaultPipeline

BackendFactory = Callable[[ReasoningConfig], StateBackend]
StrategyFactory = Callable[[ReasoningConfig], UpdateStrategy]
EngineFactory = Callable[[ReasoningConfig], InferenceEngine]

_PRESET_MAP: dict[ReasoningPreset, dict[str, str]] = {
    "default": {"backend": "relational", "strategy": "rules", "engine": "template"},
    "perspective_aware": {"backend": "relational", "strategy": "rules", "engine": "simtom"},
    "belief_tracking": {"backend": "belief_graph", "strategy": "recursive", "engine": "klevel"},
    "privacy_strict": {"backend": "kripke", "strategy": "del", "engine": "epistemic"},
    "probabilistic": {"backend": "probabilistic", "strategy": "bayesian", "engine": "bayesian"},
    "enhanced": {"backend": "epistemic", "strategy": "hybrid_v2", "engine": "simtom_v2"},
}


class ReasoningRegistry:
    """Manages factory functions and resolves presets to concrete pipelines."""

    def __init__(self) -> None:
        self._backends: dict[str, BackendFactory] = {}
        self._strategies: dict[str, StrategyFactory] = {}
        self._engines: dict[str, EngineFactory] = {}

    # -- Registration -------------------------------------------------------

    def register_backend(self, name: str, factory: BackendFactory) -> None:
        self._backends[name] = factory

    def register_strategy(self, name: str, factory: StrategyFactory) -> None:
        self._strategies[name] = factory

    def register_engine(self, name: str, factory: EngineFactory) -> None:
        self._engines[name] = factory

    # -- Pipeline creation --------------------------------------------------

    def create(self, config: ReasoningConfig) -> ReasoningPipeline:
        resolved = self._resolve(config)

        # Fallback to default preset if requested preset has unregistered components
        if resolved.get("preset") and not self._all_registered(resolved):
            resolved = {**_PRESET_MAP["default"], "preset": "default"}

        backend = self._get_factory(self._backends, resolved["backend"], "backend")(config)
        strategy = self._get_factory(self._strategies, resolved["strategy"], "strategy")(config)
        engine = self._get_factory(self._engines, resolved["engine"], "engine")(config)

        return DefaultPipeline(backend, strategy, engine, resolved.get("preset"))

    # -- Introspection ------------------------------------------------------

    def list_backends(self) -> list[str]:
        return list(self._backends)

    def list_strategies(self) -> list[str]:
        return list(self._strategies)

    def list_engines(self) -> list[str]:
        return list(self._engines)

    # -- Internal -----------------------------------------------------------

    def _resolve(self, config: ReasoningConfig) -> dict[str, str]:
        if config.preset:
            mapping = _PRESET_MAP.get(config.preset)
            if not mapping:
                raise ValueError(
                    f"Unknown preset '{config.preset}'. "
                    f"Available: {', '.join(_PRESET_MAP)}"
                )
            return {**mapping, "preset": config.preset}
        return {
            "backend": config.backend or "relational",
            "strategy": config.strategy or "rules",
            "engine": config.engine or "template",
        }

    def _all_registered(self, resolved: dict[str, str]) -> bool:
        return (
            resolved["backend"] in self._backends
            and resolved["strategy"] in self._strategies
            and resolved["engine"] in self._engines
        )

    @staticmethod
    def _get_factory(registry: dict, name: str, layer: str):
        factory = registry.get(name)
        if not factory:
            raise ValueError(
                f"Unknown {layer} '{name}'. Available: {', '.join(registry)}"
            )
        return factory
