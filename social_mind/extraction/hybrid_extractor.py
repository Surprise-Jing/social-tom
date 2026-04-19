"""Hybrid event extractor — rules first, LLM fallback for extended types.

The rule engine always runs (<10 ms).  LLM is invoked only when:
  - Total message length > 200 characters
  - Multiple speakers (≥2)
  - Rule confidence is low (max < 0.7) or no events extracted

Gracefully degrades to rule-only when the LLM provider is unavailable.
"""

from __future__ import annotations

import logging
from typing import Any

from social_mind.extraction.patterns import RULES
from social_mind.extraction.prompts import EXTRACTION_SYSTEM, build_extraction_prompt
from social_mind.extraction.rule_extractor import extract_events as rule_extract
from social_mind.llm.base import LlmProvider
from social_mind.models import EventKind, Message, Scope, SocialEvent, _new_id

logger = logging.getLogger(__name__)

# Extended event types that only LLM extraction can produce.
EXTENDED_KINDS: frozenset[EventKind] = frozenset(
    [
        "desire_conflict",
        "knowledge_gap",
        "emotional_state_inferred",
        "social_dynamic_detected",
        "novelty_signal",
        "scalar_implicature",
    ]
)

_LLM_CONFIDENCE_CAP = 0.85


async def hybrid_extract(
    scope: Scope,
    messages: list[Message],
    llm: LlmProvider,
    *,
    speaker_count: int | None = None,
) -> list[SocialEvent]:
    """Extract events using rules + optional LLM fallback."""

    rule_events = await rule_extract(scope, messages)

    if not _should_invoke_llm(messages, rule_events, llm, speaker_count):
        return rule_events

    llm_events = await _llm_extract(scope, messages, llm)
    return _merge(rule_events, llm_events)


def _should_invoke_llm(
    messages: list[Message],
    rule_events: list[SocialEvent],
    llm: LlmProvider,
    speaker_count: int | None,
) -> bool:
    if not llm.is_available():
        return False

    total_len = sum(len(m.content) for m in messages)
    speakers = speaker_count or len({m.sender_id for m in messages if m.sender_id})

    long_message = total_len > 200
    multi_speaker = speakers >= 2
    low_confidence = (
        len(rule_events) == 0
        or max(e.confidence for e in rule_events) < 0.7
    )

    return long_message or multi_speaker or low_confidence


async def _llm_extract(
    scope: Scope,
    messages: list[Message],
    llm: LlmProvider,
) -> list[SocialEvent]:
    try:
        dialogue = "\n".join(
            f"{m.sender_name or m.sender_id or 'unknown'}: {m.content}"
            for m in messages
        )
        result = await llm.reason(EXTRACTION_SYSTEM, build_extraction_prompt(dialogue))

        if not isinstance(result, dict):
            return []
        raw_events = result.get("events")
        if not isinstance(raw_events, list):
            return []

        events: list[SocialEvent] = []
        for item in raw_events:
            kind = item.get("type", "")
            if kind not in EXTENDED_KINDS:
                continue
            events.append(
                SocialEvent(
                    event_id=_new_id(),
                    agent_id=scope.agent_id,
                    session_key=scope.session_key,
                    kind=kind,
                    actor_id=item.get("actorId"),
                    target_ids=item.get("targetIds"),
                    content=item.get("content", ""),
                    scope="inferred",
                    confidence=min(item.get("confidence", 0.5), _LLM_CONFIDENCE_CAP),
                    metadata={**(item.get("metadata") or {}), "source": "llm-extraction"},
                )
            )
        return events
    except Exception:
        logger.debug("LLM extraction failed, falling back to rule-only", exc_info=True)
        return []


def _merge(
    rule_events: list[SocialEvent],
    llm_events: list[SocialEvent],
) -> list[SocialEvent]:
    """Rule events always included; LLM events added only for new kinds."""
    rule_kinds = {e.kind for e in rule_events}
    unique = [e for e in llm_events if e.kind not in rule_kinds]
    return rule_events + unique
