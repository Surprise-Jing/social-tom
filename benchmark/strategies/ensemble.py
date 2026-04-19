"""Task-Adaptive Ensemble strategy — dual-pass routing + hint injection."""

from __future__ import annotations

import re

from social_mind.llm.base import LlmProvider
from benchmark.strategies.auto_tom import auto_tom_reason
from benchmark.strategies.baseline import baseline_answer

# Task-specific hints injected after the user prompt for baseline-routed tasks
_TASK_HINTS: dict[str, str] = {
    "desire": (
        "Hint: Different characters may have different and even opposing preferences. "
        "Consider what EACH character wants separately before answering."
    ),
    "scalar": (
        "Hint: Pay attention to quantifiers like 'almost', 'nearly', 'about'. "
        "'Almost N' means close to but LESS than N, not equal to N."
    ),
    "emotion_regulation": (
        "Hint: Characters sometimes hide their true feelings behind social behavior. "
        "Consider what they might REALLY feel vs what they show."
    ),
}


def classify_task(story: str, question: str) -> str:
    """Rule-based ToM task classifier — routes to optimal strategy."""
    q = question.lower()
    s = story.lower()

    # Priority 1: Knowledge-access patterns → AutoToM
    if re.search(r"pretend|imitat|role.?play|act.?as|capable|able to.*without", q, re.I) or \
       re.search(r"pretend|imitat|假装|模仿|扮演", s, re.I):
        return "knowledge_prerequisite"

    has_absence = bool(re.search(r"left|leave|went away|absent|走开|离开", s, re.I))
    has_return = bool(re.search(r"return|came back|comes back|回来", s, re.I))
    if has_absence and has_return:
        if re.search(r"novel|toy|excitedly|look!|新.*玩具|兴奋|看!", s, re.I):
            return "novelty_attention"

    # Priority 2: Simple perception → force baseline
    if re.search(r"did.*see|can.*see|does.*know.*saw|看到|看见|听到", q) and \
       not re.search(r"think|believe|认为|觉得", q):
        return "simple_perception"

    # Priority 3: Scalar implicature → hint
    if re.search(r"almost|nearly|about \d|大约|几乎|差不多", s):
        return "scalar_implicature"

    # Priority 4: Desire conflict → hint (tightened)
    skip = {"The", "A", "An", "In", "At", "On", "Story", "Question", "Answer",
            "Option", "Based", "What", "Where", "How", "Why", "Does", "Which", "Will"}
    names = {m for m in re.findall(r"[A-Z][a-z]{1,14}", question) if m not in skip}
    if re.search(r"desire|prefer|want|like|choose.*for|偏好|喜欢|想.*不想", q) and \
       len(names) >= 2 and not re.search(r"play.*toy|play.*together|玩.*玩具", s, re.I):
        return "desire_conflict"

    # Priority 5: Emotion regulation → hint
    if re.search(r"really feel|true.*feeling|hide.*emotion|actually.*feel|真实.*感受|隐藏.*情绪", q, re.I):
        return "emotion_regulation"

    return "default"


def _get_hint(task_type: str) -> str | None:
    mapping = {
        "desire_conflict": _TASK_HINTS["desire"],
        "scalar_implicature": _TASK_HINTS["scalar"],
        "emotion_regulation": _TASK_HINTS["emotion_regulation"],
    }
    return mapping.get(task_type)


def _get_strategy(task_type: str) -> str:
    if task_type in ("knowledge_prerequisite", "novelty_attention"):
        return "auto-tom"
    if task_type == "simple_perception":
        return "baseline-strict"
    return "baseline"


async def ensemble_answer(
    story: str,
    question: str,
    choices: str,
    system_prompt: str,
    user_prompt: str,
    llm: LlmProvider,
) -> dict:
    """Adaptive ensemble: classify → route → execute with optional hints."""
    task_type = classify_task(story, question)
    strategy = _get_strategy(task_type)

    # Route to AutoToM for knowledge-access tasks
    if strategy == "auto-tom":
        try:
            result = await auto_tom_reason(story, question, choices, llm)
            if result:
                return {"output": result, "strategy": "auto-tom", "task_type": task_type}
        except Exception:
            pass

    # Enhanced baseline with task-specific hints
    hint = _get_hint(task_type)
    enhanced = f"{user_prompt}\n\n{hint}" if hint else user_prompt
    output = await baseline_answer(system_prompt, enhanced, llm)

    return {
        "output": output,
        "strategy": "baseline-enhanced" if hint else "baseline",
        "task_type": task_type,
    }
