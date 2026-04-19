"""Core data models for the Social Mind reasoning library.

All domain objects are plain dataclasses — no framework dependencies.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Enumerations as Literal unions (lightweight, JSON-friendly)
# ---------------------------------------------------------------------------

BeliefScope = Literal["shared", "private", "inferred", "system_only"]
TrustLevel = Literal["high", "neutral", "low", "unknown"]
ClosenessLevel = Literal["close", "normal", "distant", "unknown"]
PreferenceStrength = Literal["strong", "moderate", "weak"]
CommitmentStatus = Literal["active", "completed", "overdue", "cancelled"]
VerifierAction = Literal["allow", "warn", "block"]
LeakageRisk = Literal["none", "low", "medium", "high"]
ContextPosition = Literal["prepend", "append"]
PromptStyle = Literal["strict", "balanced", "relationship_heavy"]

EventKind = Literal[
    "preference_declared",
    "commitment_made",
    "commitment_completed",
    "fact_shared",
    "private_fact_detected",
    "relationship_signal",
    "misunderstanding_repair",
    "belief_update",
    "system",
    # V2 extended (require LLM extraction)
    "desire_conflict",
    "knowledge_gap",
    "emotional_state_inferred",
    "social_dynamic_detected",
    "novelty_signal",
    "scalar_implicature",
]

ViolationKind = Literal[
    "private_leak",
    "system_only_exposure",
    "delegate_overreach",
    "scope_mismatch",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str = "evt") -> str:
    return f"{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"

# ---------------------------------------------------------------------------
# Domain entities
# ---------------------------------------------------------------------------

@dataclass
class Entity:
    entity_id: str
    agent_id: str = ""
    session_key: str | None = None
    display_name: str | None = None
    channel_id: str | None = None
    aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)


@dataclass
class Belief:
    agent_id: str
    subject_id: str
    key: str
    value: str
    scope: BeliefScope
    confidence: float
    source_event_id: str
    session_key: str | None = None
    visible_to: list[str] | None = None
    expires_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=_now_iso)


@dataclass
class Relation:
    agent_id: str
    from_entity: str
    to_entity: str
    kind: str
    trust: TrustLevel = "unknown"
    closeness: ClosenessLevel = "unknown"
    session_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=_now_iso)


@dataclass
class Preference:
    agent_id: str
    entity_id: str
    category: str
    value: str
    strength: PreferenceStrength = "moderate"
    source_event_id: str | None = None
    session_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=_now_iso)


@dataclass
class Commitment:
    agent_id: str
    commitment_id: str
    maker_id: str
    receiver_id: str
    content: str
    status: CommitmentStatus = "active"
    deadline: str | None = None
    completed_at: str | None = None
    source_event_id: str | None = None
    session_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)


@dataclass
class SocialEvent:
    event_id: str
    agent_id: str
    kind: EventKind
    content: str
    scope: BeliefScope = "shared"
    confidence: float = 0.5
    actor_id: str | None = None
    target_ids: list[str] | None = None
    present_agent_ids: list[str] | None = None
    source_message_ts: int | None = None
    session_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now_iso)

# ---------------------------------------------------------------------------
# Messages (input to the engine)
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: str
    content: str
    sender_id: str | None = None
    sender_name: str | None = None
    timestamp: int | None = None
    channel_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

# ---------------------------------------------------------------------------
# Scoping
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scope:
    """Identifies whose data we are reading / writing."""
    agent_id: str
    session_key: str | None = None

# ---------------------------------------------------------------------------
# Snapshots & deltas
# ---------------------------------------------------------------------------

@dataclass
class MentalState:
    """Full in-memory picture of social state for one scope."""
    beliefs: list[Belief] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    preferences: list[Preference] = field(default_factory=list)
    commitments: list[Commitment] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    recent_events: list[SocialEvent] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass
class StateDelta:
    """Incremental changes to apply to the store."""
    upsert_beliefs: list[Belief] = field(default_factory=list)
    upsert_relations: list[Relation] = field(default_factory=list)
    upsert_preferences: list[Preference] = field(default_factory=list)
    upsert_commitments: list[Commitment] = field(default_factory=list)
    upsert_entities: list[Entity] = field(default_factory=list)
    append_events: list[SocialEvent] = field(default_factory=list)
    remove_belief_keys: list[str] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass
class StateSnapshot:
    """Serialisable export of the full store for one scope."""
    agent_id: str
    session_key: str | None = None
    entities: list[Entity] = field(default_factory=list)
    beliefs: list[Belief] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    preferences: list[Preference] = field(default_factory=list)
    commitments: list[Commitment] = field(default_factory=list)
    recent_events: list[SocialEvent] = field(default_factory=list)
    exported_at: str = field(default_factory=_now_iso)

# ---------------------------------------------------------------------------
# Verifier types
# ---------------------------------------------------------------------------

@dataclass
class BoundaryViolation:
    kind: ViolationKind
    affected_entity: str
    explanation: str
    confidence: float = 0.5
    source_id: str | None = None
    matched_fragment: str | None = None
    original_scope: BeliefScope = "private"


@dataclass
class VerifierSignal:
    leakage_risk: LeakageRisk
    recommendation: VerifierAction
    violations: list[BoundaryViolation] = field(default_factory=list)
    explanation: str = ""


@dataclass
class VerifierDecision:
    action: VerifierAction
    reasons: list[str] = field(default_factory=list)
    signal: VerifierSignal | None = None
    safe_reply: str | None = None

# ---------------------------------------------------------------------------
# Prompt context (output of inference engine)
# ---------------------------------------------------------------------------

@dataclass
class PromptContext:
    text: str
    position: ContextPosition = "append"
    token_estimate: int = 0
    sources: list[str] = field(default_factory=list)

# ---------------------------------------------------------------------------
# Inference / reasoning options
# ---------------------------------------------------------------------------

@dataclass
class InferenceOptions:
    depth: int = 1
    budget_chars: int = 2000
    perspective_entity: str | None = None
    style: PromptStyle = "balanced"

# ---------------------------------------------------------------------------
# Orchestrator descriptor (for logging / eval)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineDescriptor:
    backend: str
    strategy: str
    engine: str
    preset: str | None = None

# ---------------------------------------------------------------------------
# Update summary (returned by strategy)
# ---------------------------------------------------------------------------

@dataclass
class UpdateSummary:
    events_processed: int = 0
    entities_affected: list[str] = field(default_factory=list)
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)
