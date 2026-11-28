"""B's memory loop and boards, on the GPU box.

Nothing here ever runs before L or writes into L's prompt:

* boards_text()  B's own two boards, read from the local store (microseconds),
                 rendered into B's OWN prompt -- the role_stream of B's hand.
* feed()         runs alongside the turn. It searches this persona's log
                 (local embedder + lexical) in widening passes -- the person's
                 message, then the recent conversation, then what L is
                 saying -- and puts each new batch of memories on a queue the
                 group runner writes into B's OWN region of shared attention.
                 L picks them up only by attending to B's activations.
* after_turn()   after the reply: store both lines verbatim (+ embeddings),
                 then let B edit its boards (a separate unseen B hand that
                 emits edit operations). Never on the reply's path.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Callable

from .embed import LocalEmbedder
from .store import BOARD_KINDS, Store

log = logging.getLogger(__name__)

BOARD_TITLES = {
    "personal": "PERSONAL BOARD (who they are, preferences, people, circumstances, everything about them)",
    "execution": "EXECUTION BOARD (projects, tasks, decisions, outcomes, what's next)",
}
_MAX_VALUE = 300
_MAX_KEYS = 400


def render_board(body: dict, prefix: str = "") -> list[str]:
    """Nested dict of short facts -> 'a.b.c: value' lines (one look, no prose)."""
    lines: list[str] = []
    for k in sorted(body):
        v = body[k]
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            lines.extend(render_board(v, path + "."))
        else:
            lines.append(f"{path}: {v}")
    return lines


def _count(body: dict) -> int:
    return sum(_count(v) if isinstance(v, dict) else 1 for v in body.values())


def apply_ops(body: dict, ops: list) -> dict:
    """Apply B's edits: {"op": "set", "path": "a.b", "value": "..."} or
    {"op": "delete", "path": "a.b"}. Invalid ops are skipped, never raise."""
    out = json.loads(json.dumps(body))
    for op in ops if isinstance(ops, list) else []:
        if not isinstance(op, dict):
            continue
        path = [p.strip() for p in str(op.get("path", "")).split(".") if p.strip()][:6]
        if not path:
            continue
        kind = str(op.get("op", "")).lower()
        node = out
        if kind == "set":
            value = op.get("value")
            if not isinstance(value, (str, int, float, bool)) or value == "":
                continue
            for p in path[:-1]:
                if not isinstance(node.get(p), dict):
                    node[p] = {}
                node = node[p]
            if isinstance(node.get(path[-1]), dict):
                continue  # never flatten a whole section by accident
            node[path[-1]] = str(value)[:_MAX_VALUE]
            if _count(out) > _MAX_KEYS:  # keep it a board, not a dump
                node.pop(path[-1], None)
        elif kind == "delete":
            for p in path[:-1]:
                node = node.get(p) if isinstance(node.get(p), dict) else None
                if node is None:
                    break
            if node is not None:
                node.pop(path[-1], None)
    return out


_EDIT_TASK = (
    "You maintain this mind's two boards. Below are both boards as they are now, then the latest "
    "exchange. Return ONLY a JSON list of edit operations that keep the boards true and complete: "
    '{"op": "set", "board": "personal"|"execution", "path": "section.key", "value": "short fact"} or '
    '{"op": "delete", "board": ..., "path": ...}. Personal: who the person is, preferences, people in '
    "their life, circumstances, feelings that persist. Execution: projects, tasks, decisions, outcomes, "
    "next steps. Only record what the exchange actually shows; use the person's own words for anything "
    "they said about themselves. Return [] if nothing changes."
)


class BMind:
    def __init__(self, store: Store | None = None, embedder: LocalEmbedder | None = None) -> None:
        self.store = store or Store()
        self.embedder = embedder or LocalEmbedder()
        self._bg: set[asyncio.Task] = set()
        self._board_locks: dict[int, asyncio.Lock] = {}

    # ---- B's own prompt -------------------------------------------------------------
    def boards_text(self, persona_id: int) -> str:
        parts = []
        for kind in BOARD_KINDS:
            body, _ = self.store.board(persona_id, kind)
            lines = render_board(body)
            parts.append(BOARD_TITLES[kind] + ":\n" + ("\n".join(lines) if lines else "(empty)"))
        return "\n\n".join(parts)

    def history(self, persona_id: int, conv_key: str, n: int = 24) -> list[dict]:
        """This conversation's recent lines from the box's log, as chat turns."""
        rows = [r for r in self.store.recent(persona_id, n * 4) if r["conv_key"] == conv_key][-n:]
        return [{"role": "assistant" if r["role"] == "assistant" else "user", "content": r["text"]}
                for r in rows if r["role"] in ("user", "assistant")]

    def time_note(self, persona_id: int, tz: str | None = None) -> str:
        """Time awareness, computed here: the current time and how long since
        this person's last message (from the box's own log)."""
        import time as _t
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        note = f"Current time: {now.strftime('%A %d %B %Y, %H:%M')} UTC."
        try:  # the person's own clock, when B's personal board knows their timezone
            from zoneinfo import ZoneInfo
            body, _ = self.store.board(persona_id, "personal")
            tz = next((v for k, v in _walk(body) if k.split(".")[-1].lower() in ("timezone", "time_zone", "tz")), None) or tz
            if tz:
                local = now.astimezone(ZoneInfo(str(tz).strip()))
                note = f"Current time for them: {local.strftime('%A %d %B %Y, %H:%M')} ({tz})."
        except Exception:  # noqa: BLE001 -- unknown zone: UTC stands
            pass
        try:
            rows = self.store.recent(persona_id, 1)
        except Exception:  # noqa: BLE001
            rows = []
        if rows:
            gap = max(0, int(_t.time() - float(rows[-1]["ts"])))
            h, m = divmod(gap // 60, 60)
            d, h = divmod(h, 24)
            span = (f"{d}d " if d else "") + (f"{h}h " if h or d else "") + f"{m}m"
            note += f" Last exchange with this person: {span} ago."
        else:
            note += " This is the first conversation with this person."
        return note

    # ---- during the turn: memories into B's region ------------------------------------
    async def feed(self, persona_id: int, user_text: str, queue: asyncio.Queue, *,
                   recent_text: str = "", live_text: Callable[[], str] | None = None,
                   exclude_ids: set[int] | None = None, done: asyncio.Event | None = None) -> None:
        """Widening search passes; each NEW batch of hits goes on ``queue`` as
        one text block for B's region. Stops when ``done`` is set."""
        seen = set(exclude_ids or ())
        passes = [user_text, (recent_text + "\n" + user_text).strip()]
        try:
            for i in range(4):
                if done is not None and done.is_set():
                    return
                if i < len(passes):
                    query = passes[i]
                else:
                    # widen with what L is saying right now
                    if live_text is None:
                        return
                    for _ in range(40):
                        if done is not None and done.is_set():
                            return
                        if len(live_text()) >= 160:
                            break
                        await asyncio.sleep(0.1)
                    query = live_text()[-600:]
                if not query.strip():
                    continue
                model, vec = await self.embedder.embed_one(query, query=True)
                hits = await asyncio.to_thread(self.store.search, persona_id, query, query_vec=vec,
                                               emb_model=model, k=6, exclude_ids=seen)
                fresh = [h for h in hits if not set(h.get("ids", [h["id"]])) & seen]
                for h in fresh:
                    seen.update(h.get("ids", [h["id"]]))
                if fresh:
                    block = "\n".join(f"[memory] {h['text'][:800]}" for h in fresh)
                    await queue.put("\n\nmemory found:\n" + block + "\n")
        except Exception as exc:  # noqa: BLE001 -- memory must never break a turn
            log.warning("B feed failed for persona %s: %s", persona_id, exc)

    # ---- after the turn ---------------------------------------------------------------
    def after_turn(self, persona_id: int, conv_key: str, user_text: str, reply: str,
                   edit_boards: Callable[[str], Any] | None = None) -> None:
        t = asyncio.get_running_loop().create_task(
            self._after_turn(persona_id, conv_key, user_text, reply, edit_boards))
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def _after_turn(self, persona_id, conv_key, user_text, reply, edit_boards) -> None:
        try:
            texts = [t for t in (user_text, reply) if t and t.strip()]
            model, vecs = await self.embedder.embed(texts) if texts else (None, [])
            it = iter(vecs)
            if user_text and user_text.strip():
                await asyncio.to_thread(self.store.add_message, persona_id, "user", user_text,
                                        conv_key=conv_key, emb_model=model, emb=next(it))
            if reply and reply.strip():
                await asyncio.to_thread(self.store.add_message, persona_id, "assistant", reply,
                                        conv_key=conv_key, emb_model=model, emb=next(it))
        except Exception as exc:  # noqa: BLE001
            log.warning("storing turn failed for persona %s: %s", persona_id, exc)
        if edit_boards is not None:
            await self.edit_boards(persona_id, user_text, reply, edit_boards)

    async def edit_boards(self, persona_id: int, user_text: str, reply: str,
                          generate: Callable[[str], Any]) -> int:
        """``generate(prompt) -> text`` runs one unseen B hand on the model.
        Returns the number of operations applied."""
        lock = self._board_locks.setdefault(persona_id, asyncio.Lock())
        async with lock:
            boards = {k: self.store.board(persona_id, k) for k in BOARD_KINDS}
            view = "\n\n".join(f"{BOARD_TITLES[k]}:\n" + json.dumps(boards[k][0], ensure_ascii=False)
                               for k in BOARD_KINDS)
            prompt = f"{view}\n\nLatest exchange:\nPerson: {user_text}\nReply: {reply}"
            try:
                raw = await generate(prompt)
            except Exception as exc:  # noqa: BLE001
                log.warning("board edit generation failed for persona %s: %s", persona_id, exc)
                return 0
            ops = _parse_ops(raw)
            applied = 0
            for kind in BOARD_KINDS:
                mine = [o for o in ops if str(o.get("board", "")).lower() == kind]
                if not mine:
                    continue
                body, rev = boards[kind]
                new = apply_ops(body, mine)
                if new != body:
                    try:
                        await asyncio.to_thread(self.store.put_board, persona_id, kind, new, expected_revision=rev)
                        applied += len(mine)
                    except RuntimeError as exc:
                        log.warning("board %s not saved: %s", kind, exc)
            return applied


def _parse_ops(raw: str) -> list[dict]:
    text = (raw or "").strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return []
    return [o for o in data if isinstance(o, dict)] if isinstance(data, list) else []


EDIT_TASK = _EDIT_TASK


def _walk(body: dict, prefix: str = ""):
    for k, v in body.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from _walk(v, path + ".")
        else:
            yield path, v
