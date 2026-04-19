"""Template inference engine — V1 default.

Builds prioritised prompt sections from mental state and performs
boundary-violation checks for the verifier.
"""

from __future__ import annotations

import math
import re

from social_mind.models import (
    Belief,
    BoundaryViolation,
    Commitment,
    InferenceOptions,
    MentalState,
    Preference,
    PromptContext,
    Relation,
    Scope,
    VerifierSignal,
)
from social_mind.reasoning.interfaces import InferenceEngine, StateBackend

_DEFAULT_BUDGET = 2000

_STOP_WORDS = frozenset(
    "this that with from have been were what when where which "
    "would could should about into your their there because".split()
)


class TemplateEngine(InferenceEngine):

    @property
    def engine_id(self) -> str:
        return "template"

    # -- Prompt context -----------------------------------------------------

    async def build_prompt_context(
        self,
        backend: StateBackend,
        scope: Scope,
        options: InferenceOptions,
    ) -> PromptContext:
        state = await backend.read_state(scope)
        budget = options.budget_chars or _DEFAULT_BUDGET
        style = options.style or "balanced"
        perspective = options.perspective_entity

        sections = _build_sections(state, style, perspective)
        sections.sort(key=lambda s: s[2], reverse=True)  # sort by priority desc

        text = ""
        sources: list[str] = []
        for label, content, _pri, src in sections:
            candidate = f"{text}\n\n{content}" if text else content
            if len(candidate) <= budget:
                text = candidate
                sources.extend(src)

        return PromptContext(
            text=text,
            position="append",
            token_estimate=math.ceil(len(text) / 4),
            sources=sources,
        )

    # -- Verifier signal ----------------------------------------------------

    async def build_verifier_signal(
        self,
        backend: StateBackend,
        scope: Scope,
        draft_text: str,
    ) -> VerifierSignal:
        state = await backend.read_state(scope)
        violations: list[BoundaryViolation] = []
        draft_lower = draft_text.lower()

        # Check private / system_only beliefs
        for b in state.beliefs:
            if b.scope not in ("private", "system_only"):
                continue
            if _text_contains_belief(draft_lower, b):
                violations.append(
                    BoundaryViolation(
                        kind="system_only_exposure" if b.scope == "system_only" else "private_leak",
                        source_id=b.key,
                        affected_entity=b.subject_id,
                        matched_fragment=_extract_match(draft_text, b.value),
                        original_scope=b.scope,
                        confidence=b.confidence,
                        explanation=f"Draft may expose {b.scope} info about {b.subject_id}: \"{b.value}\"",
                    )
                )

        # Check delegate overreach
        for c in state.commitments:
            meta = c.metadata or {}
            if meta.get("is_delegate") and c.status == "active":
                principal = meta.get("principal_id", "")
                if principal and _speaks_for_principal(draft_lower, principal):
                    violations.append(
                        BoundaryViolation(
                            kind="delegate_overreach",
                            source_id=c.commitment_id,
                            affected_entity=principal,
                            original_scope="private",
                            confidence=0.9,
                            explanation=f"Draft may overreach delegate authority for {principal}",
                        )
                    )

        risk = _assess_risk(violations)
        rec = "block" if risk == "high" else ("warn" if risk == "medium" else "allow")

        return VerifierSignal(
            leakage_risk=risk,
            recommendation=rec,  # type: ignore[arg-type]
            violations=violations,
            explanation=(
                "No boundary violations detected."
                if not violations
                else f"Found {len(violations)} potential violation(s): {', '.join(v.kind for v in violations)}"
            ),
        )


# ---------------------------------------------------------------------------
# Section building
# ---------------------------------------------------------------------------

# Each section: (label, content, priority, source_ids)
_Section = tuple[str, str, int, list[str]]


def _build_sections(
    state: MentalState, style: str, perspective: str | None
) -> list[_Section]:
    sections: list[_Section] = []

    # Overdue commitments
    overdue = _filter_commitments(
        [c for c in state.commitments if c.status == "overdue"], perspective
    )
    if overdue:
        lines = [f"- {c.maker_id} → {c.receiver_id}: {c.content} (was due: {c.deadline or 'unknown'})" for c in overdue]
        sections.append((
            "Overdue Commitments",
            "[⚠ Overdue Commitments]\n" + "\n".join(lines),
            100,
            [c.source_event_id for c in overdue if c.source_event_id],
        ))

    # Active commitments
    active = _filter_commitments(
        [c for c in state.commitments if c.status == "active"], perspective
    )
    if active:
        lines = []
        for c in active:
            dl = f" (due: {c.deadline})" if c.deadline else ""
            lines.append(f"- {c.maker_id} → {c.receiver_id}: {c.content}{dl}")
        sections.append((
            "Active Commitments",
            "[Active Commitments]\n" + "\n".join(lines),
            90 if style == "strict" else 80,
            [c.source_event_id for c in active if c.source_event_id],
        ))

    # Preferences
    prefs = _filter_by_entity(state.preferences, perspective)
    if prefs:
        lines = [f"- {p.entity_id}: {p.category} → {p.value} ({p.strength})" for p in prefs]
        sections.append((
            "Preferences",
            "[Preferences]\n" + "\n".join(lines),
            85 if style == "strict" else 70,
            [p.source_event_id for p in prefs if p.source_event_id],
        ))

    # Relations
    rels = _filter_relations(state.relations, perspective)
    if rels:
        pri = 90 if style == "relationship_heavy" else (40 if style == "strict" else 60)
        lines = [f"- {r.from_entity} → {r.to_entity}: {r.kind} (trust: {r.trust}, closeness: {r.closeness})" for r in rels]
        sections.append(("Relations", "[Relations]\n" + "\n".join(lines), pri, []))

    # Shared beliefs (high confidence only)
    beliefs = sorted(
        [b for b in state.beliefs if b.scope in ("shared", "inferred") and b.confidence >= 0.7],
        key=lambda b: b.confidence,
        reverse=True,
    )[:15]
    beliefs = _filter_beliefs(beliefs, perspective)
    if beliefs:
        lines = [f"- {b.subject_id}: {b.value}" for b in beliefs]
        sections.append((
            "Shared Context",
            "[Shared Context]\n" + "\n".join(lines),
            50,
            [b.source_event_id for b in beliefs],
        ))

    # Perspective note
    if perspective:
        private_count = sum(
            1 for b in state.beliefs if b.scope == "private" and b.subject_id == perspective
        )
        if private_count:
            sections.append((
                "Perspective Note",
                f"[Perspective: {perspective}]\nNote: This entity has {private_count} private belief(s) not visible to other participants.",
                95,
                [],
            ))

    return sections


# ---------------------------------------------------------------------------
# Perspective filters
# ---------------------------------------------------------------------------

def _filter_by_entity(prefs: list[Preference], entity: str | None) -> list[Preference]:
    if not entity:
        return prefs
    return [p for p in prefs if not p.entity_id or p.entity_id == entity]


def _filter_relations(rels: list[Relation], entity: str | None) -> list[Relation]:
    if not entity:
        return rels
    return [r for r in rels if r.from_entity == entity or r.to_entity == entity]


def _filter_commitments(cs: list[Commitment], entity: str | None) -> list[Commitment]:
    if not entity:
        return cs
    return [c for c in cs if c.maker_id == entity or c.receiver_id == entity]


def _filter_beliefs(bs: list[Belief], entity: str | None) -> list[Belief]:
    if not entity:
        return bs
    return [b for b in bs if not b.visible_to or entity in b.visible_to]


# ---------------------------------------------------------------------------
# Verifier helpers
# ---------------------------------------------------------------------------

def _text_contains_belief(draft_lower: str, belief: Belief) -> bool:
    tokens = [
        w for w in re.sub(r"[^a-z0-9\s]", "", belief.value.lower()).split()
        if len(w) >= 4 and w not in _STOP_WORDS
    ]
    if not tokens:
        return False
    unique = list(dict.fromkeys(tokens))
    matched = sum(1 for w in unique if w in draft_lower)
    if len(unique) <= 2:
        return matched == len(unique)
    return matched >= 2 and matched / len(unique) >= 0.4


def _speaks_for_principal(draft_lower: str, principal: str) -> bool:
    pid = re.escape(principal.lower())
    patterns = [
        re.compile(rf"{pid}\s+(?:thinks|feels|wants|believes|says)", re.I),
        re.compile(rf"(?:on behalf of|speaking for|representing)\s+{pid}", re.I),
    ]
    return any(p.search(draft_lower) for p in patterns)


def _extract_match(text: str, value: str) -> str | None:
    words = [w for w in value.lower().split() if len(w) > 3]
    for word in words:
        idx = text.lower().find(word)
        if idx >= 0:
            start = max(0, idx - 20)
            end = min(len(text), idx + len(word) + 20)
            return text[start:end]
    return None


def _assess_risk(violations: list[BoundaryViolation]) -> str:
    if not violations:
        return "none"
    if any(v.kind in ("system_only_exposure", "delegate_overreach") for v in violations):
        return "high"
    if any(v.confidence >= 0.8 for v in violations):
        return "high"
    if any(v.confidence >= 0.5 for v in violations):
        return "medium"
    return "low"
