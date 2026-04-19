"""Shared fixtures for the Social ToM test suite."""

from __future__ import annotations

import pytest
import pytest_asyncio

from social_mind.config import ReasoningConfig
from social_mind.llm.noop import NoopProvider, StubProvider
from social_mind.models import Scope
from social_mind.reasoning.backends.relational import RelationalBackend
from social_mind.reasoning.engines.template import TemplateEngine
from social_mind.reasoning.orchestrator import DefaultPipeline
from social_mind.reasoning.registry import ReasoningRegistry
from social_mind.reasoning.strategies.rule_based import RuleBasedStrategy
from social_mind.state.memory import MemoryStore


@pytest.fixture
def scope() -> Scope:
    return Scope(agent_id="test-agent", session_key="test-session")


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def noop_llm() -> NoopProvider:
    return NoopProvider()


@pytest.fixture
def stub_llm() -> StubProvider:
    return StubProvider(response={"events": []})


@pytest.fixture
def registry(store: MemoryStore, noop_llm: NoopProvider) -> ReasoningRegistry:
    reg = ReasoningRegistry()
    reg.register_backend("relational", RelationalBackend.factory(store))
    reg.register_strategy("rules", lambda _cfg: RuleBasedStrategy())
    reg.register_engine("template", lambda _cfg: TemplateEngine())
    return reg


@pytest.fixture
def pipeline(store: MemoryStore) -> DefaultPipeline:
    backend = RelationalBackend(store)
    strategy = RuleBasedStrategy()
    engine = TemplateEngine()
    return DefaultPipeline(backend, strategy, engine, preset_name="default")
