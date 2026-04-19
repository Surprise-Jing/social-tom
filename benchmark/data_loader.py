"""JSONL data loading and prompt formatting for ToMBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_tasks(
    data_dir: str | Path,
    max_per_task: int = 20,
    task_filter: str = "",
) -> list[dict[str, Any]]:
    """Load all .jsonl files from *data_dir*, returning a list of task dicts."""
    data_path = Path(data_dir)
    filters = [f.strip().lower() for f in task_filter.split(",") if f.strip()] if task_filter else []
    tasks: list[dict[str, Any]] = []

    for fp in sorted(data_path.glob("*.jsonl")):
        task_name = fp.stem
        if filters and not any(f in task_name.lower() for f in filters):
            continue

        samples: list[dict] = []
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            safe = line.replace(": NaN", ": null")
            row = json.loads(safe)
            if not (row.get("OPTION-A") or row.get("选项A")):
                continue
            samples.append(row)

        if max_per_task > 0:
            samples = samples[:max_per_task]

        tasks.append({"task_name": task_name, "samples": samples})

    return tasks


def format_prompt(sample: dict, lang: str = "en") -> str:
    """Format a single sample into the user prompt."""
    if lang == "zh":
        story = sample.get("故事", "")
        question = sample.get("问题", "")
        choices = _format_choices_zh(sample)
        return f"[故事]\n{story}\n[问题]\n{question}\n[答案选项]\n{choices}"

    story = sample.get("STORY", "")
    question = sample.get("QUESTION", "")
    choices = _format_choices_en(sample)
    return f"[Story]\n{story}\n[Question]\n{question}\n[Candidate Answers]\n{choices}"


def format_choices(sample: dict, lang: str = "en") -> str:
    return _format_choices_zh(sample) if lang == "zh" else _format_choices_en(sample)


def get_story(sample: dict, lang: str = "en") -> str:
    return sample.get("故事", "") if lang == "zh" else sample.get("STORY", "")


def get_question(sample: dict, lang: str = "en") -> str:
    return sample.get("问题", "") if lang == "zh" else sample.get("QUESTION", "")


def get_answer(sample: dict) -> str:
    return sample.get("答案\nANSWER", "")


def is_two_choice(sample: dict) -> bool:
    return not sample.get("OPTION-C") and not sample.get("选项C")


def _clean(val: Any, prefix: str) -> str:
    if not val or not isinstance(val, str):
        return ""
    import re
    return re.sub(rf"^{prefix}\.\s*", "", val)


def _format_choices_en(sample: dict) -> str:
    a = _clean(sample.get("OPTION-A"), "A")
    b = _clean(sample.get("OPTION-B"), "B")
    c = _clean(sample.get("OPTION-C"), "C")
    d = _clean(sample.get("OPTION-D"), "D")
    if c:
        return f"A. {a}\nB. {b}\nC. {c}\nD. {d}"
    return f"A. {a}\nB. {b}"


def _format_choices_zh(sample: dict) -> str:
    a = _clean(sample.get("选项A"), "A")
    b = _clean(sample.get("选项B"), "B")
    c = _clean(sample.get("选项C"), "C")
    d = _clean(sample.get("选项D"), "D")
    if c:
        return f"A. {a}\nB. {b}\nC. {c}\nD. {d}"
    return f"A. {a}\nB. {b}"
