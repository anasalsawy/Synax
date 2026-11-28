"""Durable R-lane records: one row per (persona, lane), so a lane can be
listed, paused, resumed or stopped from any conversation of its persona, and a
paused lane survives a restart.

Saved state is text (the lane's assignments, calls, results and what its hands
wrote), never GPU tensors: those cannot outlive the process that holds them.
Resuming gives the lane's saved record to a new big R.

``persona_id`` is the identity the host's authentication resolved; this file
keeps no accounts of its own. ``conversation_key`` is only indexed here, never
interpreted (conversation_identity.py makes it).
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time

_SCHEMA = """
CREATE TABLE IF NOT EXISTS r_lanes (
    id                INTEGER PRIMARY KEY,
    persona_id        INTEGER NOT NULL,
    lane_key          TEXT NOT NULL,               -- e.g. "R7", unique per persona
    conversation_key  TEXT NOT NULL DEFAULT '',
    source            TEXT NOT NULL DEFAULT '',    -- what opened it
    goal              TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL DEFAULT 'active',  -- active|paused|done|stopped
    saved_state       TEXT NOT NULL DEFAULT '{}',
    created_at        REAL NOT NULL,
    updated_at        REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_r_lanes_persona ON r_lanes(persona_id, status, id);
CREATE UNIQUE INDEX IF NOT EXISTS ix_r_lanes_key ON r_lanes(persona_id, lane_key);
"""


class LaneNotFound(KeyError):
    pass


class LaneRegistry:
    def __init__(self, path: str):
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _query(self, sql: str, params: tuple) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, params).fetchall()]

    def _write(self, sql: str, params: tuple) -> tuple[int, int]:
        with self._lock:
            cur = self._db.execute(sql, params)
            return cur.rowcount, int(cur.lastrowid or 0)

    async def create(
        self, persona_id: int, lane_key: str, *, conversation_key: str, source: str, goal: str,
    ) -> int:
        now = time.time()
        _, row_id = await asyncio.to_thread(
            self._write,
            "INSERT INTO r_lanes (persona_id, lane_key, conversation_key, source, goal, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (persona_id, lane_key, conversation_key, source, goal, now, now),
        )
        return row_id

    async def get(self, persona_id: int, lane_key: str) -> dict | None:
        rows = await asyncio.to_thread(
            self._query, "SELECT * FROM r_lanes WHERE persona_id = ? AND lane_key = ?", (persona_id, lane_key))
        return rows[0] if rows else None

    async def list_for_persona(self, persona_id: int, *, status: str | None = None) -> list[dict]:
        """Every lane of this persona, whichever conversation opened it."""
        sql, params = "SELECT * FROM r_lanes WHERE persona_id = ?", (persona_id,)
        if status:
            sql, params = sql + " AND status = ?", (persona_id, status)
        return await asyncio.to_thread(self._query, sql + " ORDER BY id", params)

    async def _mark(self, persona_id: int, lane_key: str, status: str, saved_state: dict | None = None) -> None:
        sets, params = "status = ?, updated_at = ?", [status, time.time()]
        if saved_state is not None:
            sets, params = sets + ", saved_state = ?", params + [json.dumps(saved_state)]
        count, _ = await asyncio.to_thread(
            self._write, f"UPDATE r_lanes SET {sets} WHERE persona_id = ? AND lane_key = ?",
            (*params, persona_id, lane_key))
        if not count:
            raise LaneNotFound(lane_key)

    async def mark_active(self, persona_id: int, lane_key: str) -> None:
        await self._mark(persona_id, lane_key, "active")

    async def mark_paused(self, persona_id: int, lane_key: str, saved_state: dict) -> None:
        await self._mark(persona_id, lane_key, "paused", saved_state)

    async def mark_done(self, persona_id: int, lane_key: str, saved_state: dict) -> None:
        await self._mark(persona_id, lane_key, "done", saved_state)

    async def mark_stopped(self, persona_id: int, lane_key: str, saved_state: dict | None = None) -> None:
        await self._mark(persona_id, lane_key, "stopped", saved_state)
