"""SimToM V2 inference engine — two-phase perspective reasoning.

Phase 1 (Perspective Filter): Build a subjective world model for the target
entity using the epistemic knowledge map.  Pure data — no LLM call.

Phase 2 (Situated Reasoning): Ask the LLM to reason about what the character
would think/feel/do given its limited perspective.  1 LLM call per turn.

Falls back to :class:`TemplateEngine` when the LLM is unavailable or no
epistemic data exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from social_mind.llm.base import LlmProvider
from social_mind.models import (
    Belief,
    Commitment,
    InferenceOptions,
    Preference,
    PromptContext,
    Relation,
    Scope,
    VerifierSignal,
)
from social_mind.reasoning.engines.template import TemplateEngine
from social_mind.reasoning.interfaces import InferenceEngine, StateBackend
from social_mind.state.epistemic_ext import EpistemicState, read_from_extensions

_DEFAULT_BUDGET = 2000


@dataclass
class _Perspective:
    entity_id: str
    known_facts: list[str] = field(default_factory=list)
    unknown_facts: list[str] = field(default_factory=list)
    beliefs: list[Belief] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    preferences: list[Preference] = field(default_factory=list)
    commitments: list[Commitment] = field(default_factory=list)
    emotional_context: str | None = None


class SimToMEngine(InferenceEngine):

    def __init__(self, llm: LlmProvider | None = None) -> None:
        self._llm = llm
        self._fallback = TemplateEngine()

    @property
    def engine_id(self) -> str:
        return "simtom_v2"

    async def build_prompt_context(
        self,
        backend: StateBackend,
        scope: Scope,
        options: InferenceOptions,
    ) -> PromptContext:
        state = await backend.read_state(scope)
        epistemic = read_from_extensions(state.extensions)
        budget = options.budget_chars or _DEFAULT_BUDGET
        target = options.perspective_entity

        if not target or not epistemic.knowledge_map:
            return await self._fallback.build_prompt_context(backend, scope, options)

        # Phase 1: perspective filter
        pv = self._build_perspective(state, epistemic, target)

        # Phase 2: situated reasoning (LLM)
        reasoning = None
        if self._llm and self._llm.is_available():
            reasoning = await self._situated_reasoning(pv, epistemic)

        return self._format(pv, reasoning, budget)

    async def build_verifier_signal(
        self, backend: StateBackend, scope: Scope, draft_text: str
    ) -> VerifierSignal:
        return await self._fallback.build_verifier_signal(backend, scope, draft_text)

    # -- Phase 1 ------------------------------------------------------------

    @staticmethod
    def _build_perspective(state, epistemic: EpistemicState, entity_id: str) -> _Perspective:
        entity_knowledge = [k for k in epistemic.knowledge_map if k.entity_id == entity_id]
        known = [k.fact_key for k in entity_knowledge if k.knows and not k.believes_falsely]
        unknown = [k.fact_key for k in entity_knowledge if not k.knows]

        visible_beliefs = [
            b for b in state.beliefs
            if b.scope in ("shared", "inferred")
            or (b.visible_to and entity_id in b.visible_to)
        ]
        visible_rels = [
            r for r in state.relations
            if r.from_entity == entity_id or r.to_entity == entity_id
        ]
        prefs = [p for p in state.preferences if p.entity_id == entity_id]
        commits = [
            c for c in state.commitments
            if c.status in ("active", "overdue")
            and (c.maker_id == entity_id or c.receiver_id == entity_id)
        ]

        emotion = next(
            (e for e in epistemic.emotional_states if e.entity_id == entity_id), None
        )
        emotion_text = None
        if emotion:
            emotion_text = f"Surface: {emotion.surface_emotion}"
            if emotion.underlying_emotion:
                emotion_text += f", underlying: {emotion.underlying_emotion}"

        return _Perspective(
            entity_id=entity_id,
            known_facts=known,
            unknown_facts=unknown,
            beliefs=visible_beliefs,
            relations=visible_rels,
            preferences=prefs,
            commitments=commits,
            emotional_context=emotion_text,
        )

    # -- Phase 2 ------------------------------------------------------------

    async def _situated_reasoning(
        self, pv: _Perspective, epistemic: EpistemicState
    ) -> dict | None:
        try:
            sys_prompt = (
                "You are analyzing a social interaction from a specific character's "
                "perspective. Respond in JSON only."
            )
            user_prompt = self._reasoning_prompt(pv, epistemic)
            result = await self._llm.reason(sys_prompt, user_prompt)  # type: ignore[union-attr]
            return result if isinstance(result, dict) else None
        except Exception:
            return None

    @staticmethod
    def _reasoning_prompt(pv: _Perspective, epistemic: EpistemicState) -> str:
        lines = [f"Character: {pv.entity_id}"]
        if pv.known_facts:
            lines.append(f"Known facts: {', '.join(pv.known_facts)}")
        if pv.unknown_facts:
            lines.append(f"Does NOT know: {', '.join(pv.unknown_facts)}")
        if pv.preferences:
            lines.append(
                f"Preferences: {'; '.join(f'{p.category}: {p.value}' for p in pv.preferences)}"
            )
        if pv.emotional_context:
            lines.append(f"Emotional state: {pv.emotional_context}")

        relevant_conflicts = [
            d for d in epistemic.desire_conflicts
            if d.entity1 == pv.entity_id or d.entity2 == pv.entity_id
        ]
        if relevant_conflicts:
            lines.append(
                "Desire conflicts: "
                + "; ".join(
                    f'{d.entity1} wants "{d.desire1}" vs {d.entity2} wants "{d.desire2}"'
                    for d in relevant_conflicts
                )
            )

        lines.append("")
        lines.append(
            "Based on this character's LIMITED perspective (not omniscient), infer:"
        )
        lines.append("1. What this character likely believes right now")
        lines.append("2. Potential misunderstandings due to information gaps")
        lines.append("3. Best communication approach considering their perspective")
        lines.append("")
        lines.append(
            'Return JSON: {"perspectiveSummary": "...", "inferredBeliefs": [...], '
            '"potentialMisunderstandings": [...], "suggestedApproach": "..."}'
        )
        return "\n".join(lines)

    # -- Format output ------------------------------------------------------

    @staticmethod
    def _format(
        pv: _Perspective, reasoning: dict | None, budget: int
    ) -> PromptContext:
        parts = [f"[Perspective: {pv.entity_id}]"]

        if pv.known_facts:
            parts.append(f"Known: {', '.join(pv.known_facts)}")
        if pv.unknown_facts:
            parts.append(
                f"Does NOT know: {', '.join(pv.unknown_facts)} — do not assume awareness."
            )
        if pv.emotional_context:
            parts.append(f"Emotional state: {pv.emotional_context}")

        if reasoning:
            if reasoning.get("perspectiveSummary"):
                parts.append(f"Perspective summary: {reasoning['perspectiveSummary']}")
            misunderstandings = reasoning.get("potentialMisunderstandings")
            if misunderstandings:
                parts.append(f"Potential misunderstandings: {'; '.join(misunderstandings)}")
            if reasoning.get("suggestedApproach"):
                parts.append(f"Suggested approach: {reasoning['suggestedApproach']}")

        if pv.commitments:
            commit_text = "; ".join(
                f"{c.maker_id} → {c.receiver_id}: {c.content}"
                + (" [OVERDUE]" if c.status == "overdue" else "")
                for c in pv.commitments
            )
            parts.append(f"Active commitments: {commit_text}")

        text = "\n".join(parts)
        if len(text) > budget:
            text = text[: budget - 3] + "..."

        return PromptContext(
            text=text,
            position="append",
            token_estimate=math.ceil(len(text) / 4),
            sources=[f"perspective:{pv.entity_id}"],
        )

    @staticmethod
    def factory(llm: LlmProvider | None = None):
        return lambda _cfg: SimToMEngine(llm)
