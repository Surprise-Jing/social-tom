"""Tests for the reasoning registry and preset resolution."""

import pytest

from social_mind.config import ReasoningConfig
from social_mind.reasoning.backends.relational import RelationalBackend
from social_mind.reasoning.engines.template import TemplateEngine
from social_mind.reasoning.registry import ReasoningRegistry
from social_mind.reasoning.strategies.rule_based import RuleBasedStrategy
from social_mind.state.memory import MemoryStore


@pytest.fixture
def registry():
    store = MemoryStore()
    reg = ReasoningRegistry()
    reg.register_backend("relational", RelationalBackend.factory(store))
    reg.register_strategy("rules", lambda _: RuleBasedStrategy())
    reg.register_engine("template", lambda _: TemplateEngine())
    return reg


def test_create_default_preset(registry):
    pipeline = registry.create(ReasoningConfig(preset="default"))
    desc = pipeline.describe()
    assert desc.backend == "relational"
    assert desc.strategy == "rules"
    assert desc.engine == "template"
    assert desc.preset == "default"


def test_create_explicit_components(registry):
    pipeline = registry.create(ReasoningConfig(backend="relational", strategy="rules", engine="template"))
    desc = pipeline.describe()
    assert desc.backend == "relational"


def test_unknown_preset_raises(registry):
    with pytest.raises(ValueError, match="Unknown preset"):
        registry.create(ReasoningConfig(preset="nonexistent"))  # type: ignore


def test_unknown_backend_raises(registry):
    with pytest.raises(ValueError, match="Unknown backend"):
        registry.create(ReasoningConfig(backend="nosuchbackend"))


def test_fallback_to_default_for_unavailable_preset(registry):
    # "enhanced" preset requires epistemic/hybrid_v2/simtom_v2 — not registered
    pipeline = registry.create(ReasoningConfig(preset="enhanced"))
    desc = pipeline.describe()
    # Falls back to default
    assert desc.backend == "relational"
    assert desc.preset == "default"


def test_list_components(registry):
    assert "relational" in registry.list_backends()
    assert "rules" in registry.list_strategies()
    assert "template" in registry.list_engines()
