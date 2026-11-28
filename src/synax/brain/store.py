"""Durable state on the GPU box: the verbatim conversation log and B's boards.

One SQLite file (PERSONA_STORE_DIR/mind.db). Every row is scoped to one
persona_id; nothing here ever reads across personas.

messages  every user / assistant line, verbatim, with an optional embedding
boards    B's two persistent boards per persona -- "personal" (who the person
          is, preferences, people, everything about them) and "execution"
          (projects, tasks, outcomes). Edited in place, never rebuilt; the
          revision number guards against lost updates.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

BOARD_KINDS = ("personal", "execution")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  persona_id INTEGER NOT NULL,
  conv_key TEXT NOT NULL DEFAULT '',
  role TEXT NOT NULL,
  text TEXT NOT NULL,
  ts REAL NOT NULL,
  emb_model TEXT,
  emb BLOB
);
CREATE INDEX IF NOT EXISTS messages_persona ON messages(persona_id, id);
CREATE TABLE IF NOT EXISTS boards (
  persona_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  body TEXT NOT NULL,
  revision INTEGER NOT NULL DEFAULT 0,
  updated_at REAL NOT NULL,
  PRIMARY KEY (persona_id, kind)
);
"""

_WORD = re.compile(r"[\w؀-ۿ']+")
_STOP = frozenset("""a an the and or but if then so to of in on at for with from by is are was were be been
being it its this that these those i you he she we they me my your our their them him her as do does did
not no yes can could would should will just what which who how when where why there here about into over
than too very have has had get got""".split())


def _terms(text: str) -> list[str]:
    words = [w for w in _WORD.findall((text or "").lower()) if len(w) >= 3 and w not in _STOP]
    return sorted(set(words), key=lambda w: -len(w))[:12]


class Store:
    """Thread-safe (one connection, one lock); async wrappers run in a thread."""

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        base = Path(path or os.environ.get("PERSONA_STORE_DIR") or (Path.home() / "persona_store"))
        if base.suffix != ".db":
            base.mkdir(parents=True, exist_ok=True)
            base = base / "mind.db"
        self.path = str(base)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def _q(self, sql: str, args: tuple = (), *, many: bool = True):
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return [dict(r) for r in cur.fetchall()] if many else cur.lastrowid

    # ---- conversation log ---------------------------------------------------------
    def add_message(self, persona_id: int, role: str, text: str, *, conv_key: str = "",
                    emb_model: str | None = None, emb: list[float] | None = None) -> int:
        blob = np.asarray(emb, dtype=np.float32).tobytes() if emb is not None else None
        return self._q("INSERT INTO messages (persona_id, conv_key, role, text, ts, emb_model, emb) "
                       "VALUES (?,?,?,?,?,?,?)",
                       (int(persona_id), conv_key, role, text, time.time(), emb_model, blob), many=False)

    def set_embedding(self, message_id: int, emb_model: str, emb: list[float]) -> None:
        self._q("UPDATE messages SET emb_model=?, emb=? WHERE id=?",
                (emb_model, np.asarray(emb, dtype=np.float32).tobytes(), int(message_id)))

    def recent(self, persona_id: int, n: int = 20) -> list[dict]:
        rows = self._q("SELECT id, conv_key, role, text, ts FROM messages WHERE persona_id=? "
                       "ORDER BY id DESC LIMIT ?", (int(persona_id), int(n)))
        return rows[::-1]

    def search(self, persona_id: int, query: str, *, query_vec: list[float] | None = None,
               emb_model: str | None = None, k: int = 8, exclude_ids: set[int] | None = None,
               scan: int = 4000) -> list[dict]:
        """Lexical + (when vectors exist for this model) semantic match over this
        persona's log. Returns rows with a ``score``; newest wins ties."""
        exclude_ids = exclude_ids or set()
        rows = self._q("SELECT id, conv_key, role, text, ts, emb_model, emb FROM messages "
                       "WHERE persona_id=? ORDER BY id DESC LIMIT ?", (int(persona_id), int(scan)))
        terms = _terms(query)
        q = (query or "").strip().lower()
        qv = np.asarray(query_vec, dtype=np.float32) if query_vec is not None else None
        if qv is not None:
            n = float(np.linalg.norm(qv))
            qv = qv / n if n else None
        # Score whole exchanges (a user line + the reply that followed it, same
        # conversation): the fact and the words that match it are often in
        # different halves.
        units: list[list[dict]] = []
        used: set[int] = set()
        ordered = sorted(rows, key=lambda x: x["id"])   # this persona only; ids interleave across personas
        next_in_conv: dict[int, dict] = {}
        last_by_conv: dict[str, dict] = {}
        for r in ordered:
            prev = last_by_conv.get(r["conv_key"])
            if prev is not None:
                next_in_conv[prev["id"]] = r
            last_by_conv[r["conv_key"]] = r
        for r in ordered:
            if r["id"] in used:
                continue
            unit = [r]
            nxt = next_in_conv.get(r["id"])
            if r["role"] == "user" and nxt is not None and nxt["role"] != "user":
                unit.append(nxt)
            used.update(x["id"] for x in unit)
            units.append(unit)

        def _vec_sim(row) -> float:
            if qv is None or not row["emb"] or row["emb_model"] != emb_model:
                return 0.0
            v = np.frombuffer(row["emb"], dtype=np.float32)
            nv = float(np.linalg.norm(v))
            return float(v @ qv) / nv if nv and v.shape == qv.shape else 0.0

        scored = []
        for unit in units:
            ids = [x["id"] for x in unit]
            if any(i in exclude_ids for i in ids):
                continue
            text = " ".join((x["text"] or "") for x in unit).lower()
            lex = (sum(1 for t in terms if t in text) / len(terms)) if terms else 0.0
            if len(q) >= 6 and q in text:
                lex += 0.5
            sem = max(_vec_sim(x) for x in unit)
            score = 0.55 * sem + 0.45 * lex if qv is not None else lex
            if score > 0.12:
                scored.append((score, ids[-1], unit))
        scored.sort(key=lambda s: (-s[0], -s[1]))
        out = []
        for score, _, unit in scored[:k]:
            first = unit[0]
            out.append({
                "id": first["id"], "ids": [x["id"] for x in unit], "conv_key": first["conv_key"],
                "role": first["role"], "ts": first["ts"], "score": round(score, 3),
                "text": "\n".join(f"{x['role']}: {x['text']}" for x in unit),
            })
        return out

    # ---- boards ---------------------------------------------------------------------
    def board(self, persona_id: int, kind: str) -> tuple[dict, int]:
        if kind not in BOARD_KINDS:
            raise ValueError(f"unknown board {kind!r}")
        rows = self._q("SELECT body, revision FROM boards WHERE persona_id=? AND kind=?", (int(persona_id), kind))
        if not rows:
            return {}, 0
        return json.loads(rows[0]["body"]), int(rows[0]["revision"])

    def put_board(self, persona_id: int, kind: str, body: dict, *, expected_revision: int) -> int:
        """Write a board only if nobody else changed it since ``expected_revision``.
        Returns the new revision; raises RuntimeError on a conflict."""
        if kind not in BOARD_KINDS:
            raise ValueError(f"unknown board {kind!r}")
        with self._lock:
            cur = self._db.execute("SELECT revision FROM boards WHERE persona_id=? AND kind=?", (int(persona_id), kind))
            row = cur.fetchone()
            have = int(row["revision"]) if row else 0
            if have != expected_revision:
                raise RuntimeError(f"board {kind} changed (have rev {have}, expected {expected_revision})")
            self._db.execute(
                "INSERT INTO boards (persona_id, kind, body, revision, updated_at) VALUES (?,?,?,?,?) "
                "ON CONFLICT(persona_id, kind) DO UPDATE SET body=excluded.body, revision=excluded.revision, "
                "updated_at=excluded.updated_at",
                (int(persona_id), kind, json.dumps(body, ensure_ascii=False), have + 1, time.time()))
            self._db.commit()
            return have + 1

    # ---- async wrappers -------------------------------------------------------------
    async def a(self, fn, *args, **kw):
        return await asyncio.to_thread(fn, *args, **kw)
