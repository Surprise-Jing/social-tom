"""SQLite-backed persistent state store using aiosqlite."""

from __future__ import annotations

import json
from typing import Any

import aiosqlite

from social_mind.models import (
    Belief,
    BeliefScope,
    Commitment,
    Entity,
    Preference,
    Relation,
    SocialEvent,
    StateSnapshot,
    _now_iso,
)
from social_mind.state.base import StateStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    agent_id TEXT NOT NULL,
    session_key TEXT,
    entity_id TEXT NOT NULL,
    display_name TEXT,
    channel_id TEXT,
    aliases TEXT,
    metadata TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, entity_id)
);

CREATE TABLE IF NOT EXISTS beliefs (
    agent_id TEXT NOT NULL,
    session_key TEXT,
    subject_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    scope TEXT NOT NULL,
    confidence REAL NOT NULL,
    source_event_id TEXT NOT NULL,
    visible_to TEXT,
    expires_at TEXT,
    metadata TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, session_key, subject_id, key)
);
CREATE INDEX IF NOT EXISTS idx_beliefs_agent ON beliefs(agent_id, session_key);

CREATE TABLE IF NOT EXISTS relations (
    agent_id TEXT NOT NULL,
    session_key TEXT,
    from_entity TEXT NOT NULL,
    to_entity TEXT NOT NULL,
    kind TEXT NOT NULL,
    trust TEXT NOT NULL,
    closeness TEXT NOT NULL,
    metadata TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, from_entity, to_entity)
);

CREATE TABLE IF NOT EXISTS preferences (
    agent_id TEXT NOT NULL,
    session_key TEXT,
    entity_id TEXT NOT NULL,
    category TEXT NOT NULL,
    value TEXT NOT NULL,
    strength TEXT NOT NULL,
    source_event_id TEXT,
    metadata TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, entity_id, category)
);

CREATE TABLE IF NOT EXISTS commitments (
    agent_id TEXT NOT NULL,
    session_key TEXT,
    commitment_id TEXT NOT NULL,
    maker_id TEXT NOT NULL,
    receiver_id TEXT NOT NULL,
    content TEXT NOT NULL,
    deadline TEXT,
    status TEXT NOT NULL,
    completed_at TEXT,
    source_event_id TEXT,
    metadata TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (commitment_id)
);
CREATE INDEX IF NOT EXISTS idx_commitments_agent ON commitments(agent_id, session_key, status);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    session_key TEXT,
    kind TEXT NOT NULL,
    actor_id TEXT,
    target_ids TEXT,
    content TEXT NOT NULL,
    scope TEXT NOT NULL,
    confidence REAL NOT NULL,
    present_agent_ids TEXT,
    source_message_ts INTEGER,
    metadata TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (event_id)
);
CREATE INDEX IF NOT EXISTS idx_events_agent ON events(agent_id, session_key, created_at);
"""


def _json_dumps(obj: Any) -> str | None:
    if obj is None:
        return None
    return json.dumps(obj, ensure_ascii=False)


def _json_loads(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None


class SqliteStore(StateStore):
    """Persistent store backed by aiosqlite."""

    def __init__(self, path: str = ":memory:") -> None:
        self._path = path
        self._db: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self._db = await aiosqlite.connect(self._path)
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(_SCHEMA)
        await self._db.commit()

    def _get_db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("SqliteStore not initialised. Call init() first.")
        return self._db

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    # -- Entity -------------------------------------------------------------

    async def upsert_entity(self, entity: Entity) -> None:
        await self._get_db().execute(
            """INSERT OR REPLACE INTO entities
               (agent_id, session_key, entity_id, display_name, channel_id, aliases, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (entity.agent_id, entity.session_key, entity.entity_id, entity.display_name,
             entity.channel_id, _json_dumps(entity.aliases), _json_dumps(entity.metadata),
             entity.created_at, entity.updated_at),
        )
        await self._get_db().commit()

    async def get_entity(self, agent_id: str, entity_id: str) -> Entity | None:
        cur = await self._get_db().execute(
            "SELECT * FROM entities WHERE agent_id = ? AND entity_id = ?",
            (agent_id, entity_id),
        )
        row = await cur.fetchone()
        return _row_to_entity(row) if row else None

    # -- Belief -------------------------------------------------------------

    async def upsert_belief(self, belief: Belief) -> None:
        await self._get_db().execute(
            """INSERT OR REPLACE INTO beliefs
               (agent_id, session_key, subject_id, key, value, scope, confidence,
                source_event_id, visible_to, expires_at, metadata, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (belief.agent_id, belief.session_key or "", belief.subject_id, belief.key,
             belief.value, belief.scope, belief.confidence, belief.source_event_id,
             _json_dumps(belief.visible_to), belief.expires_at,
             _json_dumps(belief.metadata), belief.updated_at),
        )
        await self._get_db().commit()

    async def query_beliefs(
        self, agent_id: str, *,
        subject_id: str | None = None,
        scope: BeliefScope | None = None,
        session_key: str | None = None,
        belief_key: str | None = None,
    ) -> list[Belief]:
        sql = "SELECT * FROM beliefs WHERE agent_id = ?"
        params: list[Any] = [agent_id]
        if session_key is not None:
            sql += " AND session_key = ?"
            params.append(session_key)
        if subject_id is not None:
            sql += " AND subject_id = ?"
            params.append(subject_id)
        if scope is not None:
            sql += " AND scope = ?"
            params.append(scope)
        if belief_key is not None:
            sql += " AND key = ?"
            params.append(belief_key)
        cur = await self._get_db().execute(sql, params)
        return [_row_to_belief(r) for r in await cur.fetchall()]

    # -- Relation -----------------------------------------------------------

    async def upsert_relation(self, relation: Relation) -> None:
        await self._get_db().execute(
            """INSERT OR REPLACE INTO relations
               (agent_id, session_key, from_entity, to_entity, kind, trust, closeness, metadata, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (relation.agent_id, relation.session_key or "", relation.from_entity,
             relation.to_entity, relation.kind, relation.trust, relation.closeness,
             _json_dumps(relation.metadata), relation.updated_at),
        )
        await self._get_db().commit()

    async def query_relations(self, agent_id: str, entity_id: str) -> list[Relation]:
        cur = await self._get_db().execute(
            "SELECT * FROM relations WHERE agent_id = ? AND (from_entity = ? OR to_entity = ?)",
            (agent_id, entity_id, entity_id),
        )
        return [_row_to_relation(r) for r in await cur.fetchall()]

    # -- Preference ---------------------------------------------------------

    async def upsert_preference(self, pref: Preference) -> None:
        await self._get_db().execute(
            """INSERT OR REPLACE INTO preferences
               (agent_id, session_key, entity_id, category, value, strength,
                source_event_id, metadata, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (pref.agent_id, pref.session_key or "", pref.entity_id, pref.category,
             pref.value, pref.strength, pref.source_event_id,
             _json_dumps(pref.metadata), pref.updated_at),
        )
        await self._get_db().commit()

    async def query_preferences(
        self, agent_id: str, *,
        entity_id: str | None = None,
        category: str | None = None,
        session_key: str | None = None,
    ) -> list[Preference]:
        sql = "SELECT * FROM preferences WHERE agent_id = ?"
        params: list[Any] = [agent_id]
        if session_key is not None:
            sql += " AND session_key = ?"
            params.append(session_key)
        if entity_id is not None:
            sql += " AND entity_id = ?"
            params.append(entity_id)
        if category is not None:
            sql += " AND category = ?"
            params.append(category)
        cur = await self._get_db().execute(sql, params)
        return [_row_to_preference(r) for r in await cur.fetchall()]

    # -- Commitment ---------------------------------------------------------

    async def upsert_commitment(self, c: Commitment) -> None:
        await self._get_db().execute(
            """INSERT OR REPLACE INTO commitments
               (agent_id, session_key, commitment_id, maker_id, receiver_id, content,
                deadline, status, completed_at, source_event_id, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (c.agent_id, c.session_key or "", c.commitment_id, c.maker_id, c.receiver_id,
             c.content, c.deadline, c.status, c.completed_at, c.source_event_id,
             _json_dumps(c.metadata), c.created_at, c.updated_at),
        )
        await self._get_db().commit()

    async def query_active_commitments(
        self, agent_id: str, session_key: str | None = None
    ) -> list[Commitment]:
        sql = "SELECT * FROM commitments WHERE agent_id = ? AND status IN ('active', 'overdue')"
        params: list[Any] = [agent_id]
        if session_key is not None:
            sql += " AND session_key = ?"
            params.append(session_key)
        cur = await self._get_db().execute(sql, params)
        return [_row_to_commitment(r) for r in await cur.fetchall()]

    # -- Event log ----------------------------------------------------------

    async def append_event(self, event: SocialEvent) -> None:
        await self._get_db().execute(
            """INSERT INTO events
               (event_id, agent_id, session_key, kind, actor_id, target_ids, content,
                scope, confidence, present_agent_ids, source_message_ts, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (event.event_id, event.agent_id, event.session_key or "", event.kind,
             event.actor_id, _json_dumps(event.target_ids), event.content, event.scope,
             event.confidence, _json_dumps(event.present_agent_ids),
             event.source_message_ts, _json_dumps(event.metadata), event.created_at),
        )
        await self._get_db().commit()

    async def query_recent_events(
        self, agent_id: str, limit: int = 50, session_key: str | None = None
    ) -> list[SocialEvent]:
        sql = "SELECT * FROM events WHERE agent_id = ?"
        params: list[Any] = [agent_id]
        if session_key is not None:
            sql += " AND session_key = ?"
            params.append(session_key)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur = await self._get_db().execute(sql, params)
        rows = await cur.fetchall()
        return [_row_to_event(r) for r in reversed(rows)]

    # -- Snapshot & reset ---------------------------------------------------

    async def export_snapshot(
        self, agent_id: str, session_key: str | None = None
    ) -> StateSnapshot:
        return StateSnapshot(
            agent_id=agent_id,
            session_key=session_key,
            entities=await self._all_entities(agent_id),
            beliefs=await self.query_beliefs(agent_id, session_key=session_key),
            relations=await self._all_relations(agent_id),
            preferences=await self.query_preferences(agent_id, session_key=session_key),
            commitments=await self._all_commitments(agent_id, session_key),
            recent_events=await self.query_recent_events(agent_id, 100, session_key),
        )

    async def reset(self, agent_id: str, session_key: str | None = None) -> None:
        db = self._get_db()
        for table in ("entities", "beliefs", "relations", "preferences", "commitments", "events"):
            if session_key is not None:
                await db.execute(f"DELETE FROM {table} WHERE agent_id = ? AND session_key = ?",
                                 (agent_id, session_key))
            else:
                await db.execute(f"DELETE FROM {table} WHERE agent_id = ?", (agent_id,))
        await db.commit()

    # -- Private helpers ----------------------------------------------------

    async def _all_entities(self, agent_id: str) -> list[Entity]:
        cur = await self._get_db().execute("SELECT * FROM entities WHERE agent_id = ?", (agent_id,))
        return [_row_to_entity(r) for r in await cur.fetchall()]

    async def _all_relations(self, agent_id: str) -> list[Relation]:
        cur = await self._get_db().execute("SELECT * FROM relations WHERE agent_id = ?", (agent_id,))
        return [_row_to_relation(r) for r in await cur.fetchall()]

    async def _all_commitments(self, agent_id: str, session_key: str | None) -> list[Commitment]:
        sql = "SELECT * FROM commitments WHERE agent_id = ?"
        params: list[Any] = [agent_id]
        if session_key is not None:
            sql += " AND session_key = ?"
            params.append(session_key)
        cur = await self._get_db().execute(sql, params)
        return [_row_to_commitment(r) for r in await cur.fetchall()]


# ---------------------------------------------------------------------------
# Row → dataclass converters
# ---------------------------------------------------------------------------

def _row_to_entity(row) -> Entity:
    return Entity(
        entity_id=row["entity_id"],
        agent_id=row["agent_id"],
        session_key=row["session_key"] or None,
        display_name=row["display_name"],
        channel_id=row["channel_id"],
        aliases=_json_loads(row["aliases"]) or [],
        metadata=_json_loads(row["metadata"]) or {},
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_belief(row) -> Belief:
    return Belief(
        agent_id=row["agent_id"],
        session_key=row["session_key"] or None,
        subject_id=row["subject_id"],
        key=row["key"],
        value=row["value"],
        scope=row["scope"],
        confidence=row["confidence"],
        source_event_id=row["source_event_id"],
        visible_to=_json_loads(row["visible_to"]),
        expires_at=row["expires_at"],
        metadata=_json_loads(row["metadata"]) or {},
        updated_at=row["updated_at"],
    )


def _row_to_relation(row) -> Relation:
    return Relation(
        agent_id=row["agent_id"],
        session_key=row["session_key"] or None,
        from_entity=row["from_entity"],
        to_entity=row["to_entity"],
        kind=row["kind"],
        trust=row["trust"],
        closeness=row["closeness"],
        metadata=_json_loads(row["metadata"]) or {},
        updated_at=row["updated_at"],
    )


def _row_to_preference(row) -> Preference:
    return Preference(
        agent_id=row["agent_id"],
        session_key=row["session_key"] or None,
        entity_id=row["entity_id"],
        category=row["category"],
        value=row["value"],
        strength=row["strength"],
        source_event_id=row["source_event_id"],
        metadata=_json_loads(row["metadata"]) or {},
        updated_at=row["updated_at"],
    )


def _row_to_commitment(row) -> Commitment:
    return Commitment(
        agent_id=row["agent_id"],
        session_key=row["session_key"] or None,
        commitment_id=row["commitment_id"],
        maker_id=row["maker_id"],
        receiver_id=row["receiver_id"],
        content=row["content"],
        deadline=row["deadline"],
        status=row["status"],
        completed_at=row["completed_at"],
        source_event_id=row["source_event_id"],
        metadata=_json_loads(row["metadata"]) or {},
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_event(row) -> SocialEvent:
    return SocialEvent(
        event_id=row["event_id"],
        agent_id=row["agent_id"],
        session_key=row["session_key"] or None,
        kind=row["kind"],
        actor_id=row["actor_id"],
        target_ids=_json_loads(row["target_ids"]),
        content=row["content"],
        scope=row["scope"],
        confidence=row["confidence"],
        present_agent_ids=_json_loads(row["present_agent_ids"]),
        source_message_ts=row["source_message_ts"],
        metadata=_json_loads(row["metadata"]) or {},
        created_at=row["created_at"],
    )
