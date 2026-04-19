"""Rule-based social-event extractor.  No LLM calls, < 10 ms per message."""

from __future__ import annotations

from social_mind.extraction.patterns import RULES
from social_mind.models import Message, Scope, SocialEvent, _new_id


async def extract_events(scope: Scope, messages: list[Message]) -> list[SocialEvent]:
    """Extract social events from a batch of messages using regex rules."""
    events: list[SocialEvent] = []
    for msg in messages:
        events.extend(_extract_from_message(scope, msg))
    return events


def _extract_from_message(scope: Scope, msg: Message) -> list[SocialEvent]:
    content = msg.content.strip()
    if len(content) < 3:
        return []

    events: list[SocialEvent] = []
    matched_kinds: set[str] = set()

    for rule in RULES:
        if rule.kind in matched_kinds:
            continue
        for pat in rule.patterns:
            m = pat.regex.search(content)
            if not m:
                continue
            meta = pat.extract_meta(m, msg) if pat.extract_meta else {}
            events.append(
                SocialEvent(
                    event_id=_new_id(),
                    agent_id=scope.agent_id,
                    session_key=scope.session_key,
                    kind=rule.kind,
                    actor_id=msg.sender_id,
                    target_ids=msg.metadata.get("target_ids") if msg.metadata else None,
                    content=m.group(0) or content,
                    scope=rule.default_scope,  # type: ignore[arg-type]
                    confidence=pat.confidence,
                    present_agent_ids=msg.metadata.get("present_agent_ids") if msg.metadata else None,
                    source_message_ts=msg.timestamp,
                    metadata=meta,
                )
            )
            matched_kinds.add(rule.kind)
            break  # first match per rule kind

    return events
