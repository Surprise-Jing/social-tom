"""Rule-based update strategy — deterministic event→state mappings (<10 ms)."""

from __future__ import annotations

from social_mind.models import (
    Belief,
    BeliefScope,
    Commitment,
    Preference,
    PreferenceStrength,
    Relation,
    Scope,
    SocialEvent,
    StateDelta,
    UpdateSummary,
    _now_iso,
)
from social_mind.reasoning.interfaces import StateBackend, UpdateStrategy


class RuleBasedStrategy(UpdateStrategy):

    @property
    def strategy_id(self) -> str:
        return "rules"

    async def apply(
        self,
        event: SocialEvent,
        backend: StateBackend,
        scope: Scope,
    ) -> UpdateSummary:
        delta = StateDelta()
        affected: list[str] = []
        warnings: list[str] = []

        kind = event.kind

        if kind == "preference_declared":
            delta.upsert_preferences = [self._to_preference(event, scope)]
            if event.actor_id:
                affected.append(event.actor_id)

        elif kind == "commitment_made":
            delta.upsert_commitments = [self._to_commitment(event, scope, "active")]
            if event.actor_id:
                affected.append(event.actor_id)
            if event.target_ids:
                affected.extend(event.target_ids)

        elif kind == "commitment_completed":
            delta.upsert_commitments = [self._to_commitment(event, scope, "completed")]
            if event.actor_id:
                affected.append(event.actor_id)

        elif kind == "fact_shared":
            delta.upsert_beliefs = [self._to_belief(event, scope, "shared")]
            if event.actor_id:
                affected.append(event.actor_id)

        elif kind == "private_fact_detected":
            delta.upsert_beliefs = [self._to_belief(event, scope, "private")]
            if event.actor_id:
                affected.append(event.actor_id)

        elif kind == "relationship_signal":
            delta.upsert_relations = [self._to_relation(event, scope)]
            if event.actor_id:
                affected.append(event.actor_id)
            if event.target_ids:
                affected.extend(event.target_ids)

        elif kind == "belief_update":
            delta.upsert_beliefs = [self._to_belief(event, scope, event.scope)]
            if event.actor_id:
                affected.append(event.actor_id)

        elif kind == "misunderstanding_repair":
            delta.upsert_beliefs = [self._to_belief(event, scope, "shared")]
            if event.actor_id:
                affected.append(event.actor_id)

        elif kind == "system":
            pass

        else:
            warnings.append(f"Unhandled event kind: {kind}")

        # Always log the event itself
        delta.append_events = [event]
        await backend.write_delta(scope, delta)

        return UpdateSummary(
            events_processed=1,
            entities_affected=list(set(affected)),
            confidence=event.confidence,
            warnings=warnings,
        )

    # -- Mapping helpers ----------------------------------------------------

    @staticmethod
    def _to_belief(event: SocialEvent, scope: Scope, belief_scope: BeliefScope) -> Belief:
        return Belief(
            agent_id=scope.agent_id,
            session_key=scope.session_key,
            subject_id=event.actor_id or "unknown",
            key=f"{event.kind}:{event.event_id}",
            value=event.content,
            scope=belief_scope,
            confidence=event.confidence,
            source_event_id=event.event_id,
            visible_to=event.present_agent_ids,
            updated_at=event.created_at,
        )

    @staticmethod
    def _to_preference(event: SocialEvent, scope: Scope) -> Preference:
        return Preference(
            agent_id=scope.agent_id,
            session_key=scope.session_key,
            entity_id=event.actor_id or "unknown",
            category=(event.metadata or {}).get("category", "general"),
            value=event.content,
            strength=_confidence_to_strength(event.confidence),
            source_event_id=event.event_id,
            updated_at=event.created_at,
        )

    @staticmethod
    def _to_commitment(
        event: SocialEvent, scope: Scope, status: str
    ) -> Commitment:
        ts = event.created_at
        return Commitment(
            agent_id=scope.agent_id,
            session_key=scope.session_key,
            commitment_id=(event.metadata or {}).get("commitment_id", event.event_id),
            maker_id=event.actor_id or "unknown",
            receiver_id=(event.target_ids or ["unknown"])[0],
            content=event.content,
            deadline=(event.metadata or {}).get("deadline"),
            status=status,  # type: ignore[arg-type]
            completed_at=ts if status == "completed" else None,
            source_event_id=event.event_id,
            created_at=ts,
            updated_at=ts,
        )

    @staticmethod
    def _to_relation(event: SocialEvent, scope: Scope) -> Relation:
        meta = event.metadata or {}
        return Relation(
            agent_id=scope.agent_id,
            session_key=scope.session_key,
            from_entity=event.actor_id or "unknown",
            to_entity=(event.target_ids or ["unknown"])[0],
            kind=meta.get("relation_kind", "general"),
            trust=meta.get("trust", "unknown"),
            closeness=meta.get("closeness", "unknown"),
            updated_at=event.created_at,
        )


def _confidence_to_strength(confidence: float) -> PreferenceStrength:
    if confidence >= 0.8:
        return "strong"
    if confidence >= 0.5:
        return "moderate"
    return "weak"
