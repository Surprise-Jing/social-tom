"""Prompt templates for LLM-based social-event extraction."""

EXTRACTION_SYSTEM = (
    "You are a social event analyzer. Extract social-cognitive information from dialogue. "
    "Output valid JSON only, no markdown or explanation."
)

_EXTRACTION_USER_TEMPLATE = """Analyze the following dialogue for social-cognitive events:

<dialogue>
{dialogue}
</dialogue>

Extract any of these signals if present:
1. desire_conflict — two characters want incompatible things
2. knowledge_gap — a character does not know something relevant
3. emotional_state_inferred — a character's underlying emotion differs from surface behavior
4. social_dynamic_detected — power play, persuasion, deception, or alliance forming
5. novelty_signal — a character encounters something new/unfamiliar
6. scalar_implicature — a quantifier or hedge implies more than the literal meaning

Return JSON:
{{
  "events": [
    {{
      "type": "<event_type>",
      "actorId": "<who>",
      "targetIds": ["<who_else>"],
      "content": "<brief description>",
      "confidence": <0.0-1.0>,
      "metadata": {{}}
    }}
  ]
}}

If no social-cognitive events are detected, return: {{"events": []}}"""


def build_extraction_prompt(dialogue: str) -> str:
    return _EXTRACTION_USER_TEMPLATE.format(dialogue=dialogue)
