"""Regex-based extraction rules for 7 social-event categories (EN + CN).

Each rule maps to an ``EventKind`` and contains ranked patterns with
confidence scores and optional metadata extractors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from social_mind.models import EventKind, Message


@dataclass(frozen=True)
class PatternSpec:
    regex: re.Pattern[str]
    confidence: float
    extract_meta: Callable[[re.Match, Message], dict[str, Any]] | None = None


@dataclass(frozen=True)
class ExtractionRule:
    kind: EventKind
    patterns: list[PatternSpec]
    default_scope: str = "shared"  # BeliefScope


# ---------------------------------------------------------------------------
# Helper functions used by metadata extractors
# ---------------------------------------------------------------------------

_CATEGORY_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:brief|concise|short|detailed|long|verbose|simple|plain)\b", re.I), "response_style"),
    (re.compile(r"\b(?:formal|casual|friendly|professional|relaxed)\b", re.I), "tone"),
    (re.compile(r"\b(?:code|programming|typescript|python|java)\b", re.I), "technical"),
    (re.compile(r"\b(?:email|slack|message|chat)\b", re.I), "communication"),
    (re.compile(r"简洁|详细|简短|精简"), "response_style"),
    (re.compile(r"正式|随意|友好|专业"), "tone"),
]


def _infer_category(text: str) -> str:
    for pat, cat in _CATEGORY_HINTS:
        if pat.search(text):
            return cat
    return "general"


_DEADLINE_RE = re.compile(r"(?:by|before|until|no later than)\s+(.+?)(?:\.|$)", re.I)


def _extract_deadline(text: str) -> str | None:
    m = _DEADLINE_RE.search(text)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Rule definitions
# ---------------------------------------------------------------------------

RULES: list[ExtractionRule] = [
    # ── Preference ───────────────────────────────────────────────
    ExtractionRule(
        kind="preference_declared",
        patterns=[
            PatternSpec(
                re.compile(r"i\s+(?:strongly\s+)?prefer\s+(.+)", re.I), 0.9,
                lambda m, _: {"category": _infer_category(m.group(1) or ""), "preference_value": (m.group(1) or "").strip()},
            ),
            PatternSpec(
                re.compile(r"i\s+like\s+(.+?)(?:\s+(?:better|more|over)\s+(.+))", re.I), 0.85,
                lambda m, _: {"category": _infer_category(m.group(1) or ""), "preference_value": (m.group(1) or "").strip(), "over_value": (m.group(2) or "").strip()},
            ),
            PatternSpec(re.compile(r"(?:please|always|usually)\s+(?:use|give|make|keep|provide)\s+(.+)", re.I), 0.75),
            PatternSpec(
                re.compile(r"i\s+(?:don'?t|do\s*n[o']?t|never)\s+(?:like|want|need|enjoy)\s+(.+)", re.I), 0.85,
                lambda m, _: {"category": _infer_category(m.group(1) or ""), "negative": True},
            ),
            PatternSpec(re.compile(r"(?:can you|could you|would you)\s+(?:please\s+)?(?:always|make sure to)\s+(.+)", re.I), 0.7),
            PatternSpec(re.compile(r"my\s+(?:preference|style|choice)\s+(?:is|would be)\s+(.+)", re.I), 0.9),
            # Chinese
            PatternSpec(
                re.compile(r"我(?:比较|更加?)?(?:喜欢|偏好|倾向于?|习惯)\s*(.+)"), 0.9,
                lambda m, _: {"category": _infer_category(m.group(1) or ""), "preference_value": (m.group(1) or "").strip()},
            ),
            PatternSpec(re.compile(r"(?:请|总是|一直|每次都?)(?:用|给我|使用|保持)\s*(.+)"), 0.75),
            PatternSpec(
                re.compile(r"我(?:不太?|不怎么|讨厌|不想)\s*(?:喜欢|要|看到|收到)\s*(.+)"), 0.85,
                lambda m, _: {"category": _infer_category(m.group(1) or ""), "negative": True},
            ),
        ],
    ),

    # ── Commitment Made ──────────────────────────────────────────
    ExtractionRule(
        kind="commitment_made",
        patterns=[
            PatternSpec(
                re.compile(r"i'?ll\s+(.+?)(?:\s+by\s+(.+))?$", re.I), 0.8,
                lambda m, _: {"deadline": (m.group(2) or "").strip() or None},
            ),
            PatternSpec(
                re.compile(r"i\s+(?:will|promise\s+to|commit\s+to|guarantee)\s+(.+)", re.I), 0.85,
                lambda m, _: {"deadline": _extract_deadline(m.group(1) or "")},
            ),
            PatternSpec(re.compile(r"(?:i'?m going to|gonna|plan to|intend to)\s+(.+)", re.I), 0.7),
            PatternSpec(
                re.compile(r"(?:you(?:'ll| will)\s+(?:have|get|receive))\s+(.+?)(?:\s+by\s+(.+))?$", re.I), 0.8,
                lambda m, _: {"deadline": (m.group(2) or "").strip() or None},
            ),
            PatternSpec(
                re.compile(r"(?:let me|allow me to)\s+(.+?)(?:\s+(?:by|before|until)\s+(.+))?$", re.I), 0.75,
                lambda m, _: {"deadline": (m.group(2) or "").strip() or None},
            ),
            # Chinese
            PatternSpec(
                re.compile(r"我(?:会|将|答应|保证|承诺)\s*(.+?)(?:(?:在|到|之前)\s*(.+))?$"), 0.85,
                lambda m, _: {"deadline": (m.group(2) or "").strip() or None},
            ),
            PatternSpec(re.compile(r"(?:我打算|我准备|我计划)\s*(.+)"), 0.7),
        ],
    ),

    # ── Commitment Completed ─────────────────────────────────────
    ExtractionRule(
        kind="commitment_completed",
        patterns=[
            PatternSpec(re.compile(r"(?:done|finished|completed)[.,!]?\s*(.+)", re.I), 0.85),
            PatternSpec(re.compile(r"here(?:'s| is| are)\s+(?:the\s+)?(.+?)(?:\s+(?:i|we)\s+(?:promised|mentioned))", re.I), 0.9),
            PatternSpec(re.compile(r"(?:i'?ve|i have)\s+(?:just\s+)?(?:sent|delivered|submitted|finished|completed)\s+(.+)", re.I), 0.85),
            PatternSpec(re.compile(r"(?:sending|sent)\s+(?:you\s+)?(.+?)(?:\s+now|as\s+(?:promised|discussed))?$", re.I), 0.8),
            PatternSpec(re.compile(r"(?:as (?:promised|agreed)),?\s+(?:here'?s?\s+)?(.+)", re.I), 0.9),
            # Chinese
            PatternSpec(re.compile(r"(?:完成了|做好了|搞定了|交付了|发过去了)\s*(.+)"), 0.85),
            PatternSpec(re.compile(r"(?:已经|刚刚)(?:发送|提交|完成|做完)\s*(.+)"), 0.8),
        ],
    ),

    # ── Fact Shared ──────────────────────────────────────────────
    ExtractionRule(
        kind="fact_shared",
        patterns=[
            PatternSpec(re.compile(r"(?:by the way|fyi|btw|just so you know|heads up)[,:]?\s+(.+)", re.I), 0.8),
            PatternSpec(re.compile(r"(?:i (?:want(?:ed)? to|should) (?:let you know|mention|inform you))[,:]?\s+(.+)", re.I), 0.85),
            PatternSpec(re.compile(r"(?:for your (?:info|information|reference))[,:]?\s+(.+)", re.I), 0.8),
            PatternSpec(re.compile(r"(?:did you (?:know|hear))[,:]?\s+(.+)", re.I), 0.7),
            # Chinese
            PatternSpec(re.compile(r"(?:顺便说一下|告诉你一下|跟你说一下|提醒一下)[,，]?\s*(.+)"), 0.8),
            PatternSpec(re.compile(r"(?:你知道吗|听说了吗)[,，]?\s*(.+)"), 0.7),
        ],
    ),

    # ── Private Fact ─────────────────────────────────────────────
    ExtractionRule(
        kind="private_fact_detected",
        default_scope="private",
        patterns=[
            PatternSpec(re.compile(r"(?:don'?t tell|keep (?:this|it) (?:between|to yourself)|this is (?:confidential|private|secret))\s*[,.]?\s*(.+)", re.I), 0.95),
            PatternSpec(re.compile(r"(?:just between (?:us|you and me))[,.]?\s*(.+)", re.I), 0.9),
            PatternSpec(re.compile(r"(?:off the record|strictly confidential)[,.]?\s*(.+)", re.I), 0.95),
            PatternSpec(re.compile(r"(?:please )?(?:don'?t|do not) (?:share|tell|mention|spread)\s+(?:this|it|that)\s*(.+)?", re.I), 0.9),
            # Chinese
            PatternSpec(re.compile(r"(?:不要告诉|别跟.*说|不要分享|保密)\s*[,，]?\s*(.+)"), 0.95),
            PatternSpec(re.compile(r"(?:这是机密|这是秘密|私下说)\s*[,，]?\s*(.+)"), 0.9),
        ],
    ),

    # ── Relationship Signal ──────────────────────────────────────
    ExtractionRule(
        kind="relationship_signal",
        patterns=[
            PatternSpec(
                re.compile(r"(?:thank(?:s| you)(?: so much)?|really appreciate|i'?m grateful)\s*[,.]?\s*(.+)?", re.I), 0.8,
                lambda *_: {"trust": "high", "relation_kind": "appreciation", "sentiment": "positive"},
            ),
            PatternSpec(
                re.compile(r"(?:you'?re|you are)\s+(?:the best|great|amazing|awesome|incredible|wonderful)", re.I), 0.85,
                lambda *_: {"trust": "high", "closeness": "close", "relation_kind": "admiration", "sentiment": "positive"},
            ),
            PatternSpec(
                re.compile(r"(?:i (?:trust|rely on|count on|depend on)) you", re.I), 0.9,
                lambda *_: {"trust": "high", "relation_kind": "trust", "sentiment": "positive"},
            ),
            PatternSpec(
                re.compile(r"(?:i'?m (?:disappointed|frustrated|upset) (?:with|about|by))\s+(.+)", re.I), 0.8,
                lambda *_: {"trust": "low", "relation_kind": "conflict", "sentiment": "negative"},
            ),
            # Chinese
            PatternSpec(
                re.compile(r"(?:谢谢|感谢|非常感激|太感谢了)\s*(.+)?"), 0.8,
                lambda *_: {"trust": "high", "relation_kind": "appreciation", "sentiment": "positive"},
            ),
            PatternSpec(
                re.compile(r"(?:你真|你太)(?:棒|好|厉害|给力|靠谱)"), 0.85,
                lambda *_: {"trust": "high", "closeness": "close", "sentiment": "positive"},
            ),
            PatternSpec(
                re.compile(r"(?:我对.*(?:失望|不满|生气))\s*(.+)?"), 0.8,
                lambda *_: {"trust": "low", "relation_kind": "conflict", "sentiment": "negative"},
            ),
        ],
    ),

    # ── Misunderstanding Repair ──────────────────────────────────
    ExtractionRule(
        kind="misunderstanding_repair",
        patterns=[
            PatternSpec(re.compile(r"(?:no,?\s+)?(?:i\s+(?:said|meant)|that'?s not what)\s+(.+)", re.I), 0.85),
            PatternSpec(re.compile(r"(?:what i (?:actually )?meant (?:was|is))\s+(.+)", re.I), 0.9),
            PatternSpec(re.compile(r"(?:let me (?:clarify|rephrase|correct))[,:]?\s+(.+)", re.I), 0.85),
            PatternSpec(re.compile(r"(?:sorry,?\s+)?(?:i (?:should have|must have) (?:said|been clearer))\s*[,.]?\s*(.+)?", re.I), 0.8),
            PatternSpec(re.compile(r"(?:to be clear|to clarify|just to be precise)[,:]?\s+(.+)", re.I), 0.8),
            # Chinese
            PatternSpec(re.compile(r"(?:不是的|我说的是|我的意思是|我想说的是)\s*(.+)"), 0.85),
            PatternSpec(re.compile(r"(?:我纠正一下|让我澄清|准确地说)\s*[,，]?\s*(.+)"), 0.85),
        ],
    ),
]
