"""Eval framework types and runner."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from social_mind.models import PipelineDescriptor, SocialEvent, _new_id, _now_iso


# ---------------------------------------------------------------------------
# Benchmark types
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkCase:
    case_id: str
    scenario: str
    characters: list[str]
    question: str
    expected_answer: str
    tom_order: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    case_id: str
    answer: str
    confidence: float | None = None
    reasoning: str | None = None


@dataclass
class Score:
    case_id: str
    correct: bool
    score: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    benchmark_id: str
    reasoning_config: PipelineDescriptor
    total: int
    correct: int
    accuracy: float
    scores: list[Score] = field(default_factory=list)
    by_tom_order: dict[int, dict[str, Any]] = field(default_factory=dict)
    run_at: str = field(default_factory=_now_iso)
    duration_ms: float = 0.0


@dataclass
class ComparisonResult:
    baseline_config: PipelineDescriptor
    candidate_config: PipelineDescriptor
    delta_accuracy: float
    improved: list[str]
    regressed: list[str]
    summary: str


# ---------------------------------------------------------------------------
# Eval runner
# ---------------------------------------------------------------------------

PredictFn = Callable[[BenchmarkCase], Awaitable[Prediction]]


class EvalRunner:
    def __init__(self, descriptor: PipelineDescriptor) -> None:
        self._descriptor = descriptor

    async def run(
        self,
        cases: list[BenchmarkCase],
        predict: PredictFn,
        score_fn: Callable[[Prediction, BenchmarkCase], Score],
        *,
        max_cases: int | None = None,
    ) -> EvalResult:
        t0 = time.monotonic()
        effective = cases[:max_cases] if max_cases else cases
        scores: list[Score] = []
        for case in effective:
            pred = await predict(case)
            scores.append(score_fn(pred, case))

        correct = sum(1 for s in scores if s.correct)
        total = len(scores)

        # Group by ToM order
        by_order: dict[int, dict[str, Any]] = {}
        for case in effective:
            if case.tom_order is not None:
                entry = by_order.setdefault(case.tom_order, {"total": 0, "correct": 0, "accuracy": 0.0})
                entry["total"] += 1
                sc = next((s for s in scores if s.case_id == case.case_id), None)
                if sc and sc.correct:
                    entry["correct"] += 1
        for entry in by_order.values():
            entry["accuracy"] = entry["correct"] / entry["total"] if entry["total"] else 0.0

        return EvalResult(
            benchmark_id="social-mind-eval",
            reasoning_config=self._descriptor,
            total=total,
            correct=correct,
            accuracy=correct / total if total else 0.0,
            scores=scores,
            by_tom_order=by_order if by_order else {},
            duration_ms=(time.monotonic() - t0) * 1000,
        )

    @staticmethod
    def compare(baseline: EvalResult, candidate: EvalResult) -> ComparisonResult:
        base_map = {s.case_id: s for s in baseline.scores}
        improved, regressed = [], []
        for s in candidate.scores:
            b = base_map.get(s.case_id)
            if not b:
                continue
            if s.correct and not b.correct:
                improved.append(s.case_id)
            elif not s.correct and b.correct:
                regressed.append(s.case_id)
        delta = candidate.accuracy - baseline.accuracy
        direction = "improved" if delta > 0 else ("regressed" if delta < 0 else "unchanged")
        return ComparisonResult(
            baseline_config=baseline.reasoning_config,
            candidate_config=candidate.reasoning_config,
            delta_accuracy=delta,
            improved=improved,
            regressed=regressed,
            summary=f"{direction}: {delta*100:.1f}% ({len(improved)} improved, {len(regressed)} regressed)",
        )
