"""AutoToM strategy — Bayesian inverse planning (NeurIPS 2025)."""

from __future__ import annotations

import json
import math

from social_mind.llm.base import LlmProvider


async def auto_tom_reason(
    story: str,
    question: str,
    choices: str,
    llm: LlmProvider,
) -> str | None:
    """Five-step Bayesian inverse planning for ToM reasoning."""

    # Step 1: Identify target agent
    agent_prompt = (
        f"Given this question about a story, identify which character's mental state "
        f"we need to reason about.\nQuestion: {question}\n"
        f"Output ONLY the character name, nothing else."
    )
    target = await llm.reason("You extract character names.", agent_prompt)
    target = target.strip() if isinstance(target, str) else str(target).strip()

    # Step 2: Build mental model
    model_prompt = (
        f"Story: {story}\nQuestion: {question}\nTarget character: {target}\n\n"
        f"Analyze what {target} likely:\n"
        f"1. KNOWS (directly observed facts)\n"
        f"2. DOES NOT KNOW (events they missed)\n"
        f"3. BELIEVES (inferences they might make)\n"
        f"4. WANTS/DESIRES (goals and preferences)\n"
        f"5. FEELS (emotional state)\n\n"
        f'Output JSON: {{"knows": [...], "doesNotKnow": [...], "believes": [...], "wants": [...], "feels": [...]}}'
    )
    agent_model = None
    try:
        raw = await llm.reason("You are a Theory of Mind analyst. Output valid JSON only.", model_prompt)
        if isinstance(raw, str):
            raw = json.loads(raw.replace("```json", "").replace("```", "").strip())
        agent_model = raw
    except Exception:
        pass

    # Step 3: Bayesian scoring
    model_block = ""
    if agent_model and isinstance(agent_model, dict):
        model_block = (
            f"Mental model of {target}:\n"
            f"- Knows: {json.dumps(agent_model.get('knows', []))}\n"
            f"- Does not know: {json.dumps(agent_model.get('doesNotKnow', []))}\n"
            f"- Believes: {json.dumps(agent_model.get('believes', []))}\n"
            f"- Wants: {json.dumps(agent_model.get('wants', []))}\n"
            f"- Feels: {json.dumps(agent_model.get('feels', []))}\n"
        )

    bayes_prompt = (
        f"Story: {story}\nQuestion: {question}\n{choices}\n\n"
        f"{model_block}\n"
        f"Based on this character's mental state (NOT omniscient knowledge), "
        f"estimate the probability that each answer is correct.\n\n"
        f'Output JSON: {{"A": <0-1>, "B": <0-1>, "C": <0-1>, "D": <0-1>, "reasoning": "brief explanation"}}'
    )

    scores = None
    try:
        raw = await llm.reason("You are a Bayesian Theory of Mind reasoner. Output valid JSON only.", bayes_prompt)
        if isinstance(raw, str):
            raw = json.loads(raw.replace("```json", "").replace("```", "").strip())
        scores = raw
    except Exception:
        pass

    # Step 4: Check uncertainty — refine if flat distribution
    if scores and isinstance(scores, dict):
        probs = [scores.get(k, 0) for k in "ABCD" if scores.get(k, 0) > 0]
        max_p = max(probs) if probs else 0
        entropy = -sum(p * math.log2(p) for p in probs if p > 0) if probs else 0

        if entropy > 1.5 or max_p < 0.4:
            refine_prompt = (
                f"The initial analysis was uncertain. Let me reconsider.\n\n"
                f"Story: {story}\nQuestion: {question}\n{choices}\n\n"
                f"Initial estimates: {json.dumps(scores)}\n\n"
                f"Think more carefully about:\n"
                f"1. What information asymmetries exist between characters?\n"
                f"2. What would the target character conclude based ONLY on what they know?\n"
                f"3. Are there false beliefs that change the answer?\n\n"
                f'Revised probabilities (JSON): {{"A": <0-1>, "B": <0-1>, "C": <0-1>, "D": <0-1>, "answer": "<letter>"}}'
            )
            try:
                refined = await llm.reason("You are a careful Theory of Mind reasoner. Output valid JSON only.", refine_prompt)
                if isinstance(refined, str):
                    refined = json.loads(refined.replace("```json", "").replace("```", "").strip())
                if isinstance(refined, dict) and refined.get("answer"):
                    return f"[[{refined['answer']}]]"
                scores = refined
            except Exception:
                pass

    # Step 5: Pick highest posterior
    if scores and isinstance(scores, dict):
        best = max("ABCD", key=lambda k: scores.get(k, 0))
        return f"[[{best}]]"

    return None
