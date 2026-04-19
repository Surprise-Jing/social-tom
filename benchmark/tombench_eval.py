#!/usr/bin/env python3
"""ToMBench End-to-End Evaluation.

Evaluates Theory of Mind capabilities using the ACL 2024 ToMBench dataset.

Modes:
  baseline       — direct prompt + LLM (no ToM enhancement)
  smr            — SMR V1 rule-based context injection
  smr-v2         — SMR V2 epistemic engine + SimToM
  auto-tom       — AutoToM Bayesian inverse planning (NeurIPS 2025)
  decompose-tom  — Decompose-ToM recursive decomposition (COLING 2025)
  ensemble       — Task-Adaptive Ensemble routing

Usage:
  OPENROUTER_API_KEY=sk-or-... python -m benchmark.tombench_eval [options]

Options:
  --mode MODE          baseline|smr|smr-v2|auto-tom|decompose-tom|ensemble|all (default: baseline)
  --tasks NAMES        comma-separated task filter (default: all)
  --max-per-task N     max samples per task (default: 20, 0 for all)
  --model MODEL        OpenRouter model (default: anthropic/claude-haiku-4-5)
  --language LANG      en|zh (default: en)
  --output PATH        save JSON results (default: ./tombench-results.json)
  --cot                enable chain-of-thought
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from social_mind.llm.openrouter import OpenRouterProvider

from benchmark.data_loader import (
    format_choices,
    format_prompt,
    get_answer,
    get_question,
    get_story,
    is_two_choice,
    load_tasks,
)
from benchmark.prompts import get_system_prompt
from benchmark.scoring import extract_answer, score
from benchmark.strategies.baseline import baseline_answer
from benchmark.strategies.smr_v1 import build_smr_context


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ToMBench Evaluation")
    p.add_argument("--mode", default="baseline",
                   choices=["baseline", "smr", "smr-v2", "auto-tom", "decompose-tom", "ensemble", "all"])
    p.add_argument("--tasks", default="")
    p.add_argument("--max-per-task", type=int, default=20)
    p.add_argument("--model", default="anthropic/claude-haiku-4-5")
    p.add_argument("--language", default="en", choices=["en", "zh"])
    p.add_argument("--output", default="tombench-results.json")
    p.add_argument("--cot", action="store_true")
    p.add_argument("--data-dir", default=None, help="Path to ToMBench JSONL data directory")
    return p.parse_args()


async def run_mode(
    mode: str,
    all_tasks: list[dict],
    llm: OpenRouterProvider,
    system_prompt: str,
    lang: str,
) -> dict[str, Any]:
    """Run evaluation for a single mode across all tasks."""
    print(f"\n{'─' * 60}")
    print(f" Mode: {mode.upper()}")
    print(f"{'─' * 60}")

    # Lazy-init V2 engine if needed
    v2_engine = None
    if mode == "smr-v2":
        from benchmark.strategies.smr_v2 import create_v2_engine
        v2_engine = create_v2_engine(llm)

    results: dict[str, Any] = {}
    total_correct = 0
    total_samples = 0

    for task in all_tasks:
        task_name = task["task_name"]
        samples = task["samples"]
        task_start = time.monotonic()
        correct = 0
        sample_results: list[dict] = []

        for sample in samples:
            try:
                story = get_story(sample, lang)
                question = get_question(sample, lang)
                answer = get_answer(sample)
                two_choice = is_two_choice(sample)
                user_prompt = format_prompt(sample, lang)

                output: str | None = None

                if mode == "smr":
                    ctx = build_smr_context(story, question, lang)
                    enhanced = f"{user_prompt}\n\n{ctx}" if ctx else user_prompt
                    output = await baseline_answer(system_prompt, enhanced, llm)

                elif mode == "smr-v2" and v2_engine:
                    from benchmark.strategies.smr_v2 import build_v2_context
                    ctx = await build_v2_context(v2_engine, story, question, lang)
                    enhanced = f"{user_prompt}\n\n{ctx}" if ctx else user_prompt
                    output = await baseline_answer(system_prompt, enhanced, llm)

                elif mode == "auto-tom":
                    from benchmark.strategies.auto_tom import auto_tom_reason
                    choice_text = format_choices(sample, lang)
                    result = await auto_tom_reason(story, question, choice_text, llm)
                    if result:
                        output = result
                    else:
                        output = await baseline_answer(system_prompt, user_prompt, llm)

                elif mode == "decompose-tom":
                    from benchmark.strategies.decompose_tom import decompose_tom_reason
                    choice_text = format_choices(sample, lang)
                    result = await decompose_tom_reason(story, question, choice_text, system_prompt, llm)
                    output = result if result else await baseline_answer(system_prompt, user_prompt, llm)

                elif mode == "ensemble":
                    from benchmark.strategies.ensemble import ensemble_answer
                    choice_text = format_choices(sample, lang)
                    result = await ensemble_answer(story, question, choice_text, system_prompt, user_prompt, llm)
                    output = result["output"]
                    sample_results.append({
                        "predicted": extract_answer(output, two_choice),
                        "answer": answer,
                        "ok": score(extract_answer(output, two_choice), answer),
                        "strategy": result.get("strategy"),
                        "task_type": result.get("task_type"),
                    })
                    if score(extract_answer(output, two_choice), answer):
                        correct += 1
                    continue

                else:  # baseline
                    output = await baseline_answer(system_prompt, user_prompt, llm)

                predicted = extract_answer(output or "", two_choice)
                ok = score(predicted, answer)
                if ok:
                    correct += 1
                sample_results.append({
                    "predicted": predicted,
                    "answer": answer,
                    "ok": ok,
                    "output": (output or "")[:200],
                })

            except Exception as e:
                sample_results.append({
                    "predicted": None,
                    "answer": get_answer(sample),
                    "ok": False,
                    "error": str(e),
                })

        acc = correct / len(samples) if samples else 0
        duration = int((time.monotonic() - task_start) * 1000)
        print(f"  {task_name:<36} {correct}/{len(samples)} ({acc*100:.0f}%) {duration}ms")

        results[task_name] = {
            "total": len(samples),
            "correct": correct,
            "accuracy": acc,
            "samples": sample_results,
        }
        total_correct += correct
        total_samples += len(samples)

    overall = total_correct / total_samples if total_samples else 0
    print(f"\n  {'─' * 55}")
    print(f"  TOTAL: {total_correct}/{total_samples} = {overall*100:.1f}%")

    return {
        "tasks": results,
        "totalCorrect": total_correct,
        "totalSamples": total_samples,
        "accuracy": overall,
    }


async def main() -> None:
    args = parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        print("Error: OPENROUTER_API_KEY environment variable is required.", file=sys.stderr)
        sys.exit(1)

    # Resolve data directory
    if args.data_dir:
        data_dir = args.data_dir
    else:
        data_dir = str(Path(__file__).resolve().parent / "data")

    llm = OpenRouterProvider(api_key=api_key, model=args.model)
    system_prompt = get_system_prompt(args.language, args.cot)

    print("═" * 62)
    print(" ToMBench Evaluation — Social ToM")
    print(f"  Model   : {args.model}")
    print(f"  Language: {args.language}")
    print(f"  Mode    : {args.mode}")
    print(f"  Max/task: {args.max_per_task}")
    print(f"  CoT     : {args.cot}")
    print("═" * 62)

    all_tasks = load_tasks(data_dir, args.max_per_task, args.tasks)
    total_items = sum(len(t["samples"]) for t in all_tasks)
    print(f"\nLoaded {len(all_tasks)} tasks, {total_items} samples total\n")

    modes = (
        ["baseline", "smr", "smr-v2", "auto-tom", "decompose-tom", "ensemble"]
        if args.mode == "all"
        else [args.mode]
    )

    output: dict[str, Any] = {
        "meta": {
            "model": args.model,
            "language": args.language,
            "mode": args.mode,
            "maxPerTask": args.max_per_task,
            "cot": args.cot,
            "runAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "results": {},
    }

    for mode in modes:
        output["results"][mode] = await run_mode(mode, all_tasks, llm, system_prompt, args.language)

    # Save results
    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {args.output}")

    await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
