"""Decompose-ToM strategy — recursive perspective simulation (COLING 2025)."""

from __future__ import annotations

import json
import re

from social_mind.llm.base import LlmProvider

_MAX_RECURSION = 3


async def decompose_tom_reason(
    story: str,
    question: str,
    choices: str,
    system_prompt: str,
    llm: LlmProvider,
) -> str | None:
    """Recursive perspective decomposition for ToM reasoning."""

    current_q = question
    current_story = story

    for _depth in range(_MAX_RECURSION):
        agent = await _identify_agent(current_q, llm)
        if not agent or agent.lower() == "narrator" or len(agent) < 2:
            break
        current_q = await _reframe_question(agent, current_q, llm)
        current_story = await _filter_story(current_story, agent, llm)

    final_prompt = (
        f"Story (from the relevant character's perspective):\n{current_story}\n\n"
        f"Question: {current_q}\n{choices}\n\n"
        f"Based ONLY on the information in this story, choose the most likely answer.\n"
        f"Output format: [[A]], [[B]], [[C]], or [[D]]."
    )

    result = await llm.reason(system_prompt, final_prompt)
    return result if isinstance(result, str) else str(result)


async def _identify_agent(question: str, llm: LlmProvider) -> str:
    prompt = (
        f"Based on the given question, which character's belief or perspective "
        f"do we want to find first?\nRules:\n"
        f'- If the question does not mention any character names, output "Narrator".\n'
        f"- Otherwise, output the first character whose perspective we need to simulate.\n"
        f"- Pronouns (you/I/we/they) are NOT agent names.\n\n"
        f"Question: {question}\nAgent:"
    )
    r = await llm.reason("You identify characters. Output only the name.", prompt)
    raw = r if isinstance(r, str) else str(r)
    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff\s]", "", raw).strip()


async def _reframe_question(agent: str, question: str, llm: LlmProvider) -> str:
    prompt = (
        f"Remove {agent}'s perspective layer from this question. Make the next character "
        f"the subject, or make it a direct factual question if no more characters.\n\n"
        f"Question: {question}\nReframed:"
    )
    r = await llm.reason("Reframe questions. Output only the new question.", prompt)
    return (r if isinstance(r, str) else str(r)).strip()


async def _filter_story(story: str, agent: str, llm: LlmProvider) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", story) if len(s.strip()) > 2]
    if not sentences or len(sentences) > 30:
        return story

    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
    prompt = (
        f"Story:\n{numbered}\n\nCharacter: {agent}\n\n"
        f"Determine which sentences {agent} would know about:\n"
        f"- {agent} knows their own actions and statements.\n"
        f"- {agent} knows events while they are present.\n"
        f"- {agent} does NOT know events after they leave.\n"
        f"- Public announcements are known by all.\n"
        f'- If unclear, assume they know.\n\nOutput JSON: {{"known": [1, 2, 5, ...]}}'
    )

    try:
        r = await llm.reason("Determine character knowledge. Valid JSON only.", prompt)
        raw = r if isinstance(r, str) else json.dumps(r)
        parsed = json.loads(raw.replace("```json", "").replace("```", "").strip())
        known = set(int(x) for x in parsed.get("known", []))
        filtered = [s for i, s in enumerate(sentences) if (i + 1) in known]
        return " ".join(filtered) if filtered else story
    except Exception:
        return story
