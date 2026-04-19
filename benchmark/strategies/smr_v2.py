"""SMR V2 strategy — full engine pipeline with epistemic backend."""

from __future__ import annotations

from social_mind.engine import MindEngine
from social_mind.extraction.hybrid_extractor import hybrid_extract
from social_mind.llm.base import LlmProvider
from social_mind.models import InferenceOptions, Message, Scope
from social_mind.reasoning.backends.epistemic import EpistemicBackend
from social_mind.reasoning.engines.simtom import SimToMEngine
from social_mind.reasoning.orchestrator import DefaultPipeline
from social_mind.reasoning.strategies.rule_based import RuleBasedStrategy
from social_mind.state.memory import MemoryStore


def create_v2_engine(llm: LlmProvider) -> MindEngine:
    """Build a fully wired V2 MindEngine with epistemic backend + SimToM."""
    store = MemoryStore()
    backend = EpistemicBackend(store)
    strategy = RuleBasedStrategy()
    engine = SimToMEngine(llm)
    pipeline = DefaultPipeline(backend, strategy, engine, preset_name="enhanced")

    async def _extract(scope, messages):
        return await hybrid_extract(scope, messages, llm)

    return MindEngine(pipeline, store, extractor=_extract)


async def build_v2_context(
    v2_engine: MindEngine,
    story: str,
    question: str,
    lang: str = "en",
) -> str:
    """Process story through V2 engine and return context block."""
    import time
    scope = Scope(agent_id="tombench-eval", session_key=f"eval-{int(time.time() * 1000)}")

    try:
        await v2_engine.reset(scope)
        await v2_engine.process_inbound(scope, [
            Message(role="user", content=story, sender_id="narrator", timestamp=int(time.time() * 1000)),
        ])
        ctx = await v2_engine.build_context(scope, InferenceOptions(budget_chars=800, style="balanced"))

        if not ctx.text or len(ctx.text) < 10:
            return ""

        if lang == "zh":
            return f"[参考：SMR V2 社会心智分析]\n{ctx.text}\n注意：以上分析仅供参考，请根据故事内容作答。"
        return f"[Reference: SMR V2 Social ToM Analysis]\n{ctx.text}\nNote: Answer based on the story, not this reference."
    except Exception:
        return ""
