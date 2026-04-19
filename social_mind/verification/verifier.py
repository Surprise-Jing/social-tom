"""Enhanced verifier — three-dimensional output verification.

1. Perspective Consistency — draft must not reveal info unknown to entities.
2. Causal Coherence — draft must not contain logical contradictions.
3. Confidence Calibration — low-confidence beliefs must not be stated as certainty.

Fast path: rule-based checks (< 5 ms).
Slow path: optional LLM-based deep causal check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from social_mind.llm.base import LlmProvider
from social_mind.models import Belief, MentalState
from social_mind.state.epistemic_ext import KnowledgeEntry, read_from_extensions

_STOP_WORDS = frozenset(
    "this that with from have been were what when where which "
    "would could should about into your their there because "
    "some they does will also just more than very much".split()
)

_CONTRADICTION_PAIRS: list[tuple[str, str]] = [
    ("happy", "sad"), ("happy", "unhappy"), ("angry", "calm"),
    ("loves", "hates"), ("agrees", "disagrees"), ("trusts", "distrusts"),
    ("alive", "dead"), ("present", "absent"), ("accepts", "rejects"),
    ("likes", "dislikes"),
]

_CERTAINTY_WORDS: list[str] = [
    "definitely", "certainly", "must be", "is known to",
    "without a doubt", "undoubtedly", "for certain",
    "absolutely", "is clearly", "there is no question",
]


@dataclass
class PerspectiveCheck:
    is_consistent: bool = True
    violation: str | None = None


@dataclass
class CausalCheck:
    is_coherent: bool = True
    issue: str | None = None


@dataclass
class CalibrationCheck:
    is_calibrated: bool = True
    issue: str | None = None


@dataclass
class VerificationResult:
    perspective: PerspectiveCheck = field(default_factory=PerspectiveCheck)
    causal: CausalCheck = field(default_factory=CausalCheck)
    calibration: CalibrationCheck = field(default_factory=CalibrationCheck)


class OutputVerifier:
    """Rule-based (+ optional LLM) enhanced verifier."""

    def __init__(self, llm: LlmProvider | None = None) -> None:
        self._llm = llm

    async def verify(
        self,
        draft: str,
        state: MentalState,
        *,
        use_llm: bool = False,
    ) -> VerificationResult:
        epistemic = read_from_extensions(state.extensions)

        perspective = _check_perspective(draft, epistemic)
        calibration = _check_calibration(draft, state)

        if use_llm and self._llm and self._llm.is_available():
            causal = await self._llm_causal_check(draft)
        else:
            causal = _check_causal(draft)

        return VerificationResult(
            perspective=perspective,
            causal=causal,
            calibration=calibration,
        )

    async def _llm_causal_check(self, draft: str) -> CausalCheck:
        try:
            sys_prompt = (
                "You are a logical consistency checker. Analyze the given text for "
                "causal contradictions, logical impossibilities, or inconsistent claims. "
                'Respond with JSON: {"isCoherent": boolean, "issue": string | null}.'
            )
            result = await self._llm.reason(sys_prompt, f"Check this text for logical consistency:\n\n{draft}")  # type: ignore[union-attr]
            if isinstance(result, dict):
                return CausalCheck(
                    is_coherent=result.get("isCoherent", True),
                    issue=result.get("issue"),
                )
        except Exception:
            pass
        return CausalCheck()


# ---------------------------------------------------------------------------
# Rule-based checks
# ---------------------------------------------------------------------------

def _significant_tokens(text: str) -> list[str]:
    return [
        w for w in re.sub(r"[^a-z0-9\s]", "", text.lower()).split()
        if len(w) >= 4 and w not in _STOP_WORDS
    ]


def _check_perspective(draft: str, epistemic) -> PerspectiveCheck:
    draft_lower = draft.lower()
    unknown_entries: list[KnowledgeEntry] = [
        k for k in epistemic.knowledge_map if not k.knows
    ]
    for entry in unknown_entries:
        entity = entry.entity_id.lower()
        if entity not in draft_lower:
            continue
        tokens = _significant_tokens(entry.fact_key)
        if not tokens:
            continue
        if not any(t in draft_lower for t in tokens):
            continue
        pat = re.compile(
            rf"{re.escape(entity)}\s+(?:knows?|knew|is aware|discovered|realized|found out|noticed|saw|learned)\b",
            re.I,
        )
        if pat.search(draft_lower):
            return PerspectiveCheck(
                is_consistent=False,
                violation=(
                    f'Draft implies {entry.entity_id} knows "{entry.fact_key}", '
                    f"but they are marked as not knowing this fact."
                ),
            )
    return PerspectiveCheck()


def _check_causal(draft: str) -> CausalCheck:
    draft_lower = draft.lower()
    for word_a, word_b in _CONTRADICTION_PAIRS:
        issue = _find_contradiction(draft_lower, word_a, word_b)
        if issue:
            return CausalCheck(is_coherent=False, issue=issue)
    return CausalCheck()


def _find_contradiction(draft_lower: str, word_a: str, word_b: str) -> str | None:
    def _entities_for(adj: str) -> set[str]:
        pat = re.compile(
            rf"(\b[a-z][a-z]+)\s+(?:\w+\s+)?(?:is|was|feels?|felt|seemed?)\s+{adj}\b",
            re.I,
        )
        return {m.group(1).lower() for m in pat.finditer(draft_lower)}

    entities_a = _entities_for(word_a)
    if not entities_a:
        return None
    entities_b = _entities_for(word_b)
    overlap = entities_a & entities_b
    if overlap:
        entity = next(iter(overlap))
        return f'Contradictory claims: "{entity}" is described as both "{word_a}" and "{word_b}".'
    return None


def _check_calibration(draft: str, state: MentalState) -> CalibrationCheck:
    draft_lower = draft.lower()
    low_confidence = [b for b in state.beliefs if b.confidence < 0.5]

    for belief in low_confidence:
        if _belief_stated_with_certainty(draft_lower, belief):
            return CalibrationCheck(
                is_calibrated=False,
                issue=(
                    f'Low-confidence belief "{belief.value}" '
                    f"(confidence: {belief.confidence}) is stated with certainty language."
                ),
            )
    return CalibrationCheck()


def _belief_stated_with_certainty(draft_lower: str, belief: Belief) -> bool:
    tokens = _significant_tokens(belief.value)
    if not tokens:
        return False
    matched = sum(1 for t in tokens if t in draft_lower)
    threshold = len(tokens) if len(tokens) <= 2 else max(1, len(tokens) // 2)
    if matched < threshold:
        return False
    return any(cw in draft_lower for cw in _CERTAINTY_WORDS)
