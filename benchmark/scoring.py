"""Answer extraction and scoring for ToMBench evaluation."""

from __future__ import annotations

import re


def extract_answer(output: str, two_choice: bool = False) -> str | None:
    """Extract answer letter from LLM output using [[X]] pattern."""
    pattern = r"\[\[([AB])\]\]" if two_choice else r"\[\[([ABCD])\]\]"
    m = re.search(pattern, output, re.I)
    if m:
        return m.group(1).upper()
    # Fallback: bare letter
    fb = r"(?:^|[:\s])([AB])(?:\s*$|[\s.,)\]])" if two_choice else r"(?:^|[:\s])([ABCD])(?:\s*$|[\s.,)\]])"
    m2 = re.search(fb, output)
    if m2:
        return m2.group(1).upper()
    return None


def score(predicted: str | None, ground_truth: str) -> bool:
    """Check if prediction matches ground truth."""
    if not predicted:
        return False
    return predicted.upper() == ground_truth.upper()
