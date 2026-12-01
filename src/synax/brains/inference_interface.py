"""Persona's inference interface: the layer the OpenAI adapter (and any
other caller) talks to. Exposes exactly three things -- tool-call
decisions, token streaming, and cancellation -- and does NOT execute any
tool itself. A tool call is surfaced as a structured decision the moment
L finishes emitting it; what happens with that decision (calling a real
API, running code, asking a human) is entirely the caller's job.

Built on the Hogwild session/scheduler work verified earlier this
session (CUDA-graph decode + L-priority dispatch -> solo-latency parity
for L even while B/C/V keep working in the same shared-attention group),
not the older injection-based BatchedLobeGroup path -- this is the
mechanism that actually hits the real-time-voice latency goal.

One PersonaInferenceInterface per PersonaCrossing container: it owns one
persistent HogwildSession + HogwildScheduler for the life of the
container (created lazily on first use, never torn down between calls --
tearing down and rebuilding SharedAttention on every request would throw
away the whole point of keeping a warm session).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Callable

from .hogwild_session import HogwildSession, HogwildScheduler
from .hogwild_group import run_group_on_session
from .lane_registry import LaneNotFound, LaneRegistry
from .prompts import _now_stamp, role_prompt_shared_first
from .results import WorkerResult
from .big_r import VERIFIER, BigRound
from .cognition import (
    C_WATCH_NOTE, INJECTED, L_ALLOCATION_NOTE, L_WATCH_NOTE, Assignment, BlockStream, CallGate, LaneLedger, LaneState,
    LineNotices, SpeechFilter, _clip_middle, b_lane_note, b_note, call_ids, injected,
    l_execution_note, new_tool_results, parse_assignment, restrict_tools,
)
from .scoring import B_SCORE_TASK, L_SCORE_TASK, R_SCORE_TASK, ScoreLog, parse_score
from . import neural
from .verification import RequireLines, VerificationLedger, neutralise, parse_verdict

_log = logging.getLogger(__name__)

def _parse_verdict(text: str):
    """True/False from the verifier's last 'COMPLETE: yes|no' line, else None."""
    m = re.findall(r"COMPLETE:\s*(yes|no)", text, flags=re.I)
    return None if not m else m[-1].lower() == "yes"


@dataclass
class InferenceEvent:
    type: str  # "token" | "tool_call" | "done"
    text: str = ""
    tool_name: str | None = None
    tool_arguments: dict | None = None
    tool_call_id: str | None = None
    finish_reason: str | None = None  # "stop" | "tool_calls" | "cancelled" | "length"
    verification: dict | None = None  # on "done", when a verification was required

    def to_dict(self) -> dict:
        d = {"type": self.type}
        if self.type == "token":
            d["text"] = self.text
        elif self.type == "tool_call":
            d["id"] = self.tool_call_id
            d["name"] = self.tool_name
            d["arguments"] = self.tool_arguments
        elif self.type == "done":
            d["finish_reason"] = self.finish_reason
            if self.verification is not None:
                d["verification"] = self.verification
        return d


VERIFY_NOTE = ("If this reply must carry a verification result, begin your answer with a line starting "
               "VERIFY: that says what has to be checked. Add another VERIFY: line as soon as something else "
               "comes up while the reply is being written.")
VERIFY_CUE = (
    "A verification result is required for the reply below, which has just been written. Check it "
    "against the request and the receipts: is what it says supported, is anything claimed done "
    "without a result, is something required missing? Answer briefly and end with exactly "
    "'COMPLETE: yes' or 'COMPLETE: no'.")


def _framing(unified):
    """How each lobe reads its peers (shared_mind/framing), from the deploy settings. On unless
    PERSONA_PEER_FRAMING=0. PERSONA_LIVE_LOBES: lobes that read every word live (default none);
    PERSONA_PIECE_WORDS: the longest wait, in words, for a peer without a sentence end."""
    import os
    if os.environ.get("PERSONA_PEER_FRAMING", "1") == "0" or os.environ.get("PERSONA_PEER_READER"):
        return False
    live = os.environ.get("PERSONA_LIVE_LOBES", "")
    options: dict = {"live": [x.strip() for x in live.split(",") if x.strip()]}
    if os.environ.get("PERSONA_PIECE_WORDS"):
        options["chunk"] = int(os.environ["PERSONA_PIECE_WORDS"])
    return options


def _lane_owner(name: str, context: str) -> str:
    """A B lane's identity across turns: its name (or, unnamed, its context)."""
    return "B:" + " ".join((name or context).split()).lower()


class PersonaInferenceInterface:
    """Owns the persistent Hogwild session of one box and exposes streaming,
    tool-call decisions, cancellation and lane control on top of it. Nothing
    here calls a tool: it only reports a decision to call one.

    One process, one copy of the weights, many personas, and within each many
    concurrent R lanes. Every hand is persona-scoped: the mind is
    (persona_id, "*"), a lane is (persona_id, lane_key). What may flow between
    them is shared_mind/sharing_policy (attention and activation, decided
    separately); nothing crosses personas.
    ``self._lanes`` holds the lanes live in this process, ``self.registry``
    their durable records.
    """

    def __init__(
        self, hf: Any, *,
        max_hands: int = 14, common_cap: int = 2048, hand_cap: int = 2048,
        n_personas: int = 8, persona_common_cap: int = 4096,
        registry: LaneRegistry | None = None,
        on_lane_finished: "Callable[[Any, str, dict], Any] | None" = None,
        score_log: "ScoreLog | None" = None,
    ):
        self.hf = hf
        # Capacity: each can be set at deploy time. A hand must hold the whole
        # conversation plus what it writes.
        import os as _os
        hand_cap = int(_os.environ.get("PERSONA_HAND_CAP", hand_cap))
        persona_common_cap = int(_os.environ.get("PERSONA_PERSONA_COMMON_CAP", persona_common_cap))
        # Same KV budget traded differently: bigger hands need fewer of them.
        max_hands = int(_os.environ.get("PERSONA_MAX_HANDS", max_hands))
        n_personas = int(_os.environ.get("PERSONA_N_PERSONAS", n_personas))
        # Shared-prefix regions: one per concurrently live group (a turn's
        # L/B/C/V, a lane's hands), each holding that group's common prompt
        # (the conversation / the goal) once.
        n_ctx = int(_os.environ.get("PERSONA_N_CTX", 4))
        ctx_cap = int(_os.environ.get("PERSONA_CTX_CAP", 8192))
        # Called with (persona_id, lane_key, saved_state) after a lane's record
        # is marked done; may be async. Its failures never fail the lane. This
        # class itself imports no memory system.
        self.on_lane_finished = on_lane_finished
        # One history region per live execution lane (a running lane's history
        # is kept apart until it ends). Sized to hold a finished hand.
        # Enough regions that hand slots, not this pool, limit how many R lanes
        # run at once (a lane needs two hands); the pool's total size stays that
        # of four persona histories, but no region is smaller than one hand.
        n_lanes = int(_os.environ.get("PERSONA_N_LANES", max(4, max_hands // 2)))
        lane_cap = int(_os.environ.get(
            "PERSONA_LANE_CAP", max(hand_cap, 4 * max(hand_cap, persona_common_cap) // n_lanes)))
        # Continuous sharing (shared_mind/unified): on unless PERSONA_UNIFIED=0.
        # PERSONA_UNIFIED_WEIGHTS names trained weights with their detectors and
        # steering vectors; without a file the gate starts at its initial share, the
        # bridge is silent and nothing is detected automatically. PERSONA_PEER_READER
        # is the other way of reading peers, and naming one leaves this off.
        unified = None
        if _os.environ.get("PERSONA_UNIFIED", "1") != "0" and not _os.environ.get("PERSONA_PEER_READER"):
            unified = _os.environ.get("PERSONA_UNIFIED_WEIGHTS") or "init"
        self._session = HogwildSession(
            hf, framing=_framing(unified), unified=unified, n_pins=int(_os.environ.get("PERSONA_N_PINS", 16)), max_hands=max_hands, common_cap=common_cap, hand_cap=hand_cap,
            use_cuda_graph=(getattr(getattr(hf, "device", None), "type", "cuda") == "cuda"
                            and _os.environ.get("PERSONA_CUDA_GRAPH", "1") != "0"),
            graph_cache=int(_os.environ.get("PERSONA_GRAPH_CACHE", 2)),
            graph_max_batch=int(_os.environ.get("PERSONA_GRAPH_MAX_BATCH", 6)),
            n_personas=n_personas, persona_common_cap=persona_common_cap,
            n_ctx=n_ctx, ctx_cap=ctx_cap, n_lanes=n_lanes, lane_cap=lane_cap,
        )
        self._scheduler = HogwildScheduler(self._session, debounce_s=0.008, priority_names={"L"})
        self._scheduler.start()
        self._turn_counter = 0
        self._lane_counters: dict[Any, int] = {}  # persona_id -> next lane number, for naming only
        # Per lane live in this process: {"task", "round", "pieces", "goal", ...};
        # task is None while paused.
        self._lanes: dict[tuple[Any, str], dict] = {}
        self.registry = registry
        # Execution state that outlives a response: which lane issued which
        # call (so its receipts come back to it and to no other lane).
        self._exec_lanes: "dict[tuple[Any, str], LaneState]" = {}
        self._call_lane: dict[tuple[Any, str], list[str]] = {}
        self.ledger = LaneLedger()
        # No number of lanes or workers is set anywhere: each follows its task.
        # This is only a guard against a model that keeps spawning, per turn for
        # lanes and pathways and per lane round for workers; tripping it is logged.
        self.spawn_guard = int(_os.environ.get("PERSONA_SPAWN_BREAKER", 64))
        # R lane and thinking-lane objections go to whichever turns are listening.
        self._notice_listeners: "dict[tuple[Any, int], list]" = {}
        # C scores each allocation: L's B lanes, each B lane's big Rs, each big R's workers.
        self.score_log = score_log or ScoreLog(_os.environ.get("PERSONA_SCORE_LOG") or None)
        self.c_scoring = _os.environ.get("PERSONA_C_SCORING", "1") != "0"
        self.score_budget = int(_os.environ.get("PERSONA_SCORE_BUDGET", 200))
        self._feedback: "dict[tuple[Any, str], str]" = {}  # (persona, "L" or a B lane) -> C's last view
        # L writes its B lane blocks in its own stream; this room is on top of
        # the caller's limit, which still bounds what is spoken.
        self.l_allocation_budget = int(_os.environ.get("PERSONA_L_ALLOCATION_BUDGET", 400))
        self._background: "set[asyncio.Task]" = set()
        self.lane_budget = int(_os.environ.get("PERSONA_LANE_BUDGET", 600))
        # Hand slots are finite: lanes and pathways wait for room, and a turn
        # about to start (its L hand not yet live) goes first.
        self.admit_timeout = float(_os.environ.get("PERSONA_ADMIT_TIMEOUT", 300))
        self._claiming: set[str] = set()
        # Level 5 of C's authority (verification.py). A caller can always require
        # a verification; C can ask for one itself when this is on.
        self.verifications = VerificationLedger()
        self.c_may_require = _os.environ.get("PERSONA_VERIFICATION", "1" if unified else "0") == "1"
        self.verify_timeout = float(_os.environ.get("PERSONA_VERIFY_TIMEOUT", 120))

    async def shutdown(self) -> None:
        running = [e["task"] for e in self._lanes.values() if e.get("task") is not None and not e["task"].done()]
        running += [t for t in (*self._background, *self.__dict__.get("_live_group_tasks", ())) if not t.done()]
        for t in running:
            t.cancel()
        if running:  # let their cleanup free the hands while the session is still up
            await asyncio.wait(running, timeout=10)
        await self._scheduler.stop()
        self._session.shutdown()

    # ------------------------------------------------------------------ admission

    def _turn_claiming(self) -> bool:
        live = set(self._session.live_hands())
        return any(name not in live for name in self._claiming)

    async def _admit(self, claim: "Callable[[], Any]", ready: "Callable[[], bool]",
                     waiting: "Callable[[], None]") -> Any:
        """Awaits ``claim()`` as soon as there is room for it. A shortage of
        slots is a real resource conflict, so work waits for them (up to
        ``admit_timeout``) instead of being dropped."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.admit_timeout
        noted = False
        while True:
            late = loop.time() > deadline
            if late or (ready() and not self._turn_claiming()):
                try:
                    return await claim()
                except RuntimeError as exc:
                    if late or "slots" not in str(exc):
                        raise
            if not noted:
                waiting()
                noted = True
            await asyncio.sleep(0.05)

    # ------------------------------------------------------------------ lanes

    async def _mint_lane_key(self, persona_id: Any) -> str:
        """The next lane key. The counter is in-process, so after a restart it
        first picks up from the highest key in the durable registry."""
        if persona_id not in self._lane_counters and self.registry is not None:
            existing = await self.registry.list_for_persona(persona_id)
            highest = 0
            for row in existing:
                key = row.get("lane_key", "")
                if key.startswith("R") and key[1:].isdigit():
                    highest = max(highest, int(key[1:]))
            # lanes can be opened concurrently: never step the counter back
            self._lane_counters[persona_id] = max(highest, self._lane_counters.get(persona_id, 0))
        n = self._lane_counters.get(persona_id, 0) + 1
        self._lane_counters[persona_id] = n
        return f"R{n}"

    async def start_lane(
        self, persona_id: Any, goal: str, *, conversation_key: str = "", source: str = "",
        hand_budget: int | None = None,
    ) -> str:
        """Execution asked for outright (a host's subagent, /start_lane): the
        goal is the assignment of a new R lane, led by its big R like any
        other. No reply is open to carry calls, so the lane is given no tools.
        Returns as soon as the lane exists; its hands wait for room."""
        lane_key = await self._mint_lane_key(persona_id)
        state = LaneState(lane_key, assignments=[Assignment(task=goal)], origin=("caller", lane_key),
                          conversation_key=conversation_key)
        if self.registry is not None:
            create = asyncio.ensure_future(self.registry.create(
                persona_id, lane_key, conversation_key=conversation_key, source=source, goal=state.brief()))
            try:
                await asyncio.shield(create)
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await create
                    await self.registry.mark_stopped(persona_id, lane_key)
                raise
        round = BigRound(self, persona_id, state, tools=None, continuing=False,
                         budget=hand_budget or self.lane_budget)
        round.source = source
        state.round = round
        self._remember_lane(persona_id, state)
        round.start()
        self._lanes[(persona_id, lane_key)] = {
            "task": round.task, "pieces": round.pieces, "goal": state.brief(), "hand_timing": {},
            "verifier": {}, "round": round,
        }
        return lane_key

    def active_lanes(self, persona_id: Any | None = None) -> tuple[str, ...]:
        """Lane keys with a LIVE task right now, optionally filtered to
        one persona. For the durable, cross-persona-boundary-safe view
        (including paused lanes from earlier processes), use
        list_persona_lanes instead -- this is just "what's running in
        THIS process right now."""
        return tuple(
            lk for (pid, lk), entry in self._lanes.items()
            if (persona_id is None or pid == persona_id)
            and entry.get("task") is not None and not entry["task"].done()
        )

    def lane_running(self, persona_id: Any, lane_key: str) -> bool:
        entry = self._lanes.get((persona_id, lane_key))
        return entry is not None and entry.get("task") is not None and not entry["task"].done()

    async def collect_lane(
        self, persona_id: Any, lane_key: str, *, timeout_s: float | None = None,
    ) -> "WorkerResult":
        """Awaits this lane's current round: one result for the whole lane.
        KeyError for a lane this process does not know."""
        task = self._lanes[(persona_id, lane_key)]["task"]
        if task is None:
            raise RuntimeError(f"lane {lane_key!r} is paused, not running -- call resume_lane first")
        return await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s)

    async def pause_lane(self, persona_id: Any, lane_key: str) -> dict:
        """Releases the lane's hand slots and saves its record, so any
        conversation of this persona can resume it."""
        entry = self._lanes.get((persona_id, lane_key))
        if entry is None or entry.get("task") is None:
            raise KeyError(f"no live lane {lane_key!r} for this persona to pause")
        task = entry["task"]
        state = self._lane_snapshot(entry["round"])
        if self.registry is not None:
            await self.registry.mark_paused(persona_id, lane_key, state)
        entry["paused"] = True
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        entry["task"] = None
        return state

    async def resume_lane(self, persona_id: Any, lane_key: str, *, hand_budget: int = 300) -> None:
        """A new big R takes a paused lane's saved record up again."""
        if self.registry is None:
            raise RuntimeError("no durable registry configured -- cannot resume a lane across restarts")
        row = await self.registry.get(persona_id, lane_key)
        if row is None:
            raise KeyError(f"no lane {lane_key!r} on record for this persona")
        if row["status"] != "paused":
            raise RuntimeError(f"lane {lane_key!r} is {row['status']!r}, not paused -- nothing to resume")
        await self._resume_big_r(persona_id, lane_key, row, json.loads(row["saved_state"] or "{}"), hand_budget)

    async def stop_lane(self, persona_id: Any, lane_key: str) -> None:
        """Hard stop: cancels the lane and marks its record 'stopped' (not
        resumable), keeping what it was and did."""
        entry = self._lanes.pop((persona_id, lane_key), None)
        state = None
        # a stopped lane takes no more work and no more receipts
        stopped = self._exec_lanes.pop((persona_id, lane_key), None)
        if stopped is not None:
            self._forget_calls(persona_id, stopped)
        if entry is not None:
            state = self._lane_snapshot(entry["round"])
            task = entry.get("task")
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        if self.registry is not None:
            if state is None:
                row = await self.registry.get(persona_id, lane_key)
                state = json.loads(row["saved_state"]) if row and row["saved_state"] else {}
            with contextlib.suppress(LaneNotFound):
                await self.registry.mark_stopped(persona_id, lane_key, state)

    async def list_persona_lanes(self, persona_id: Any, *, status: str | None = None) -> list[dict]:
        """Every lane L can see for its OWN persona -- req #4: cross-
        conversation control. Falls back to an empty list with no
        registry configured rather than raising, since a dev/test
        PersonaInferenceInterface may run without one."""
        if self.registry is None:
            return []
        return await self.registry.list_for_persona(persona_id, status=status)

    async def side_generate(self, persona_id: Any, system: str, user: str, *, budget: int = 400) -> str:
        """One unseen hand of this persona (it reads the live shared mind, no
        hand attends to it, nothing it writes enters history) -- used for B's
        board edits after a turn. Never on a reply's path."""
        tok = self.hf.tokenizer
        prompt = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)
        self._turn_counter += 1
        res = await run_group_on_session(
            self._session, ("b_side",), {"b_side": prompt}, {"b_side": budget}, tok,
            scheduler=self._scheduler, name_prefix=f"{persona_id}.S{self._turn_counter}.",
            task=(persona_id, "*"), unseen=True,
        )
        return res["b_side"].text

    def _remember_lane(self, persona_id: Any, state: LaneState, keep: int = 256) -> None:
        self._exec_lanes.pop((persona_id, state.lane_key), None)
        self._exec_lanes[(persona_id, state.lane_key)] = state
        while len(self._exec_lanes) > keep:
            old = next((k for k, v in self._exec_lanes.items() if v.round is None or v.round.closed), None)
            if old is None:
                break
            self._forget_calls(old[0], self._exec_lanes.pop(old))

    def _forget_calls(self, persona_id: Any, state: LaneState) -> None:
        for call_id in state.calls:
            waiting = self._call_lane.get((persona_id, call_id), [])
            if state.lane_key in waiting:
                waiting.remove(state.lane_key)
            if not waiting:
                self._call_lane.pop((persona_id, call_id), None)

    # ------------------------------------------------------------------ lanes led by a big R

    def _lane_snapshot(self, round: BigRound) -> dict:
        """What a lane is, in saveable form: its own record and its hands' words."""
        state = round.state
        words = {n: "".join(x for x in p if INJECTED not in x) for n, p in round.pieces.items()}
        verdict = words.pop(VERIFIER, "")
        saved = {
            "kind": "big_r", "goal": state.brief(), "pieces": words,
            "assignments": [[a.task, a.next_step] for a in state.assignments],
            "origin": list(state.origin), "conversation_key": state.conversation_key,
            "calls": {c: list(v) for c, v in state.calls.items()}, "results": dict(state.results),
            "reports": [list(r) for r in state.reports], "workers_spawned": state.workers_spawned,
        }
        if verdict:
            saved["verifier"] = {"text": verdict, "complete": _parse_verdict(verdict)}
        return saved

    async def _lane_opened(self, round: BigRound) -> None:
        """A round holds its lane and is about to start its big R."""
        pid, state = round.persona_id, round.state
        goal = state.brief()
        if self.registry is not None:
            if await self.registry.get(pid, state.lane_key) is not None:
                await self.registry.mark_active(pid, state.lane_key)
            else:
                await self.registry.create(
                    pid, state.lane_key, conversation_key=state.conversation_key,
                    source=round.source or ("continuation" if round.continuing else "assignment"), goal=goal)
        self._lanes[(pid, state.lane_key)] = {
            "task": round.task, "pieces": round.pieces, "goal": goal, "hand_timing": {}, "verifier": {},
            "round": round,
        }
        self._remember_lane(pid, state)
        self.ledger.record(pid, "continued" if round.continuing else "opened", state.lane_key,
                           detail=state.assignments[-1].task if state.assignments else "",
                           conversation=state.conversation_key)

    async def _lane_closed(self, round: BigRound, *, cancelled: bool) -> None:
        pid, state = round.persona_id, round.state
        if cancelled:
            return  # pause_lane / stop_lane write their own record
        self.ledger.record(pid, "finished a round", state.lane_key, detail=round.result().text,
                           conversation=state.conversation_key)
        saved = self._lane_snapshot(round)
        entry = self._lanes.get((pid, state.lane_key))
        if entry is not None and entry.get("round") is round:
            entry["hand_timing"] = {n: vars(h).copy() for n, h in round.trace.hands.items()}
            entry["verifier"] = saved.get("verifier", {})
        if self.registry is not None:
            with contextlib.suppress(LaneNotFound):
                await self.registry.mark_done(pid, state.lane_key, saved)
            if self.on_lane_finished is not None:
                try:
                    done = self.on_lane_finished(pid, state.lane_key, saved)
                    if asyncio.iscoroutine(done):
                        await done
                except Exception:  # noqa: BLE001 -- a memory write never fails the lane
                    pass

    async def _resume_big_r(self, persona_id: Any, lane_key: str, row: dict, saved: dict, budget: int) -> None:
        state = self._exec_lanes.get((persona_id, lane_key))
        if state is None:  # after a restart: rebuild the lane from what was saved
            state = LaneState(
                lane_key, assignments=[Assignment(*a) for a in saved.get("assignments", [])],
                origin=tuple(saved.get("origin") or ("B", "")),
                conversation_key=saved.get("conversation_key") or row.get("conversation_key", ""),
                calls={c: tuple(v) for c, v in saved.get("calls", {}).items()},
                results=dict(saved.get("results", {})), reports=[tuple(r) for r in saved.get("reports", [])],
                workers_spawned=int(saved.get("workers_spawned", 0)))
            for call_id in state.calls:
                if call_id not in state.results:
                    self._call_lane.setdefault((persona_id, call_id), []).append(lane_key)
        # no reply is open to carry calls, so the resumed lane is given no tools
        round = BigRound(self, persona_id, state, tools=None, continuing=True, budget=max(budget, self.lane_budget))
        state.round = round
        self._remember_lane(persona_id, state)
        self._lanes[(persona_id, lane_key)] = {
            "task": None, "pieces": round.pieces, "goal": state.brief(), "hand_timing": {}, "verifier": {},
            "round": round,
        }
        if self.registry is not None:
            await self.registry.mark_active(persona_id, lane_key)
        round.start()
        self._lanes[(persona_id, lane_key)]["task"] = round.task

    # ------------------------------------------------------------------ C's scoring

    def _in_background(self, coro, label: str) -> None:
        task = asyncio.create_task(coro, name=label)
        self._background.add(task)

        def done(t: asyncio.Task) -> None:
            self._background.discard(t)
            if not t.cancelled() and t.exception() is not None:
                _log.warning("%s failed: %r", label, t.exception())

        task.add_done_callback(done)

    async def settle(self) -> None:
        """Until the judgements still being written are done."""
        while self._background:
            await asyncio.wait(set(self._background))

    async def _c_judge(self, persona_id: Any, task: tuple, cue: str, budget: int) -> str:
        self._turn_counter += 1
        prefix = f"{persona_id}.J{self._turn_counter}."
        cap = getattr(self._session, "hand_cap", 2048)
        while True:  # the evidence is shortened until it fits the judging hand
            prompt = role_prompt_shared_first("C", cue, "", tokenizer=self.hf.tokenizer)
            used = len(self.hf.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            if used <= cap - 250 or len(cue) <= 1200:
                break
            cue = _clip_middle(cue, int(len(cue) * 0.75))
        budget = max(48, min(budget, cap - used - 24))
        result = await self._admit(
            lambda: run_group_on_session(
                self._session, ("c_score",), {"c_score": prompt}, {"c_score": budget}, self.hf.tokenizer,
                scheduler=self._scheduler, name_prefix=prefix, task=task, unseen=True),
            lambda: self._session.can_admit(1), lambda: None)
        return result["c_score"].text

    async def _verify_reply(self, persona_id: Any, request: str, reply: str, rounds: "list[BigRound]",
                            required_by: list) -> "tuple[Any, str]":
        """Runs a C hand over exactly this reply and records what really happened."""
        lanes = [(r.state.lane_key,
                  parse_verdict("".join(r.pieces.get(VERIFIER, []))) if r.closed else None) for r in rounds]
        reports = "\n".join(f"{r.state.lane_key} {name}: {said}" for r in rounds
                            for name, _, said in r.state.reports[-8:])
        wanted = "\n".join(f"- {x}" for x in required_by if x != "caller")
        cap = getattr(self._session, "hand_cap", 2048)
        checker, note = None, ""
        for room in (6000, 3000, 1500, 600):
            cue = (VERIFY_CUE + (f"\n\nTo check:\n{wanted}" if wanted else "")
                   + f"\n\nRequest:\n{_clip_middle(request, room)}"
                   + (f"\n\nReceipts:\n{_clip_middle(reports, room)}" if reports else "")
                   + f"\n\nReply to verify:\n{reply}")
            prompt = role_prompt_shared_first("C", cue, "", tokenizer=self.hf.tokenizer)
            if len(self.hf.tokenizer(prompt, add_special_tokens=False)["input_ids"]) <= cap - 250:
                try:
                    checker = await asyncio.wait_for(
                        self._c_judge(persona_id, (persona_id, "*"), cue, self.score_budget),
                        self.verify_timeout)
                except Exception as exc:  # noqa: BLE001 -- reported as not completed, never as passed
                    note = f"the check did not finish: {exc!r}"
                break
        else:
            note = "the reply is too long to be checked whole"
        record = self.verifications.complete(reply, checker, required_by=required_by, lanes=lanes, note=note)
        self.ledger.record(persona_id, f"verification {record.status}", "C", detail=record.note or record.verdict_text)
        return record, self.verifications.statement(record, reply)

    async def _score_turn(self, persona_id: Any, conversation_key: str, request: str, work: dict,
                          mind: "list[asyncio.Task]", rounds: "list[BigRound]",
                          pathways: "list[asyncio.Task]") -> None:
        """After the turn's thinking and execution are over, C judges how each
        spread its work. Recorded and told to whoever is judged; nothing else."""
        if mind:
            await asyncio.wait(mind)
        await asyncio.sleep(0)  # a lane L asked for in its last words opens first
        while any(not p.done() for p in pathways):
            await asyncio.wait([p for p in pathways if not p.done()])
        running = [r.task for r in rounds if r.task is not None]
        if running:
            await asyncio.wait(running)
        limit = max(600, getattr(self._session, "hand_cap", 2048) // 2)
        asked = f"The request:\n{_clip_middle(request, limit)}"

        def words(owner: str) -> str:
            return _clip_middle("".join(work["words"].get(owner, [])), limit // 2)

        opened = "\n".join(f"- B lane '{n}': {_clip_middle(c, 300)}" for n, c in work["b_lanes"]) \
            or "- L opened no further B lane"
        jobs: list[tuple[str, str, tuple, str, dict, "BigRound | None"]] = []
        jobs.append(("L", "", (persona_id, "*"), f"{L_SCORE_TASK}\n\n{asked}\n\nWhat L opened:\n{opened}",
                     {"b_lanes": len(work["b_lanes"]), "refused": work["refused"]}, None))
        if work["could_execute"]:  # without tools a B lane has no big R to decide about
            for owner, duty in [("B", "the whole objective")] + [
                    (_lane_owner(n, c), f"{n}: {c}") for n, c in work["b_lanes"]]:
                given = [(k, t) for o, k, t in work["tasks"] if o == owner]
                listed = "\n".join(f"- big R lane {k}: {_clip_middle(t, 300)}" for k, t in given) \
                    or "- it engaged no big R"
                jobs.append((
                    "B", owner, (persona_id, "*"),
                    f"{B_SCORE_TASK}\n\n{asked}\n\nThis B lane's responsibility: {_clip_middle(duty, 300)}\n\n"
                    f"What it gave to execution:\n{listed}\n\nIts own words:\n{words(owner)}",
                    {"big_rs": len({k for k, _ in given}), "tasks": len(given)}, None))
        for r in rounds:
            if r.task is None or r.task.cancelled() or r.scored:
                continue
            r.scored = True  # a round several replies waited on is judged once
            measured = r.trace.measured()
            hands = "\n".join(
                f"- {h.name} (started by {h.spawned_by or 'the runtime'}; part: "
                f"{_clip_middle(h.part, 160) or 'lead the lane'}): {h.tokens} tokens, {h.calls} calls, {h.outcome}"
                for h in r.trace.hands.values() if h.name != VERIFIER)
            seen = (f"{r.state.brief(per_result=300, total=limit)}\n\nHands:\n{hands}\n\n"
                    f"Measured by the runtime: {json.dumps(measured)}")
            jobs.append(("R", r.state.lane_key, (persona_id, f"score-{r.state.lane_key}"),
                         f"{R_SCORE_TASK}\n\n{seen}", measured, r))

        for lobe, lane, task, cue, measured, r in jobs:
            raw = await self._c_judge(persona_id, task, cue, self.score_budget)
            score, why = parse_score(raw)
            self.score_log.add(persona_id=persona_id, conversation=conversation_key, lobe=lobe, lane=lane,
                               score=score, why=why, measured=measured, input=cue, raw=raw)
            if score is None:
                self.ledger.record(persona_id, "gave no usable score", lane or lobe, conversation=conversation_key)
                continue
            said = f"{score:.2f} out of 1. {why}"
            if r is None:
                self._feedback[(persona_id, lane or lobe)] = said
            else:
                r.state.feedback = said
            self.ledger.record(persona_id, "scored its spreading of work", lane or lobe, detail=said,
                               conversation=conversation_key)

    # ------------------------------------------------------------------ the turn

    async def stream(
        self,
        persona_id: Any,
        conversation: str,
        *,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        conversation_key: str = "",
        b_fact: str = "",
        c_fact: str = "",
        v_fact: str = "",
        l_budget: int = 400,
        bcv_budget: int = 150,
        cancel_event: "asyncio.Event | None" = None,
        b_inject: "asyncio.Queue | None" = None,
        messages: "list[dict] | None" = None,
        time_note: str = "",
        require_verification: bool = False,
    ) -> AsyncGenerator[InferenceEvent, None]:
        """One turn of the one mind, as InferenceEvents.

        "token" events are L's speech and nobody else's; control blocks are
        removed from it. "tool_call" events come only from execution: an R
        hand wrote the call, it names an offered tool, and it has not already
        left in this response. A final "done" closes the stream.

        L, B, C and V start together; L waits for none of them. Allocation is
        decided where the responsibility is: L alone opens further B lanes
        (<b_lane>); each B lane, B included, engages as many big Rs as it wants
        (<assign>, one R lane per task name); each big R alone starts its small
        r workers (<spawn>). ``tools`` are execution's. A big R is told its
        lane's work and nothing else; the same task name from the same B lane
        reaches the same R lane, running or not, and receipts for a lane's
        earlier calls (the request's trailing tool messages) go to exactly that
        lane. Nothing fixes how many of any of these there are: they wait for
        hand slots, and ``spawn_guard`` only stops a runaway. When tools are
        offered the response ends once L has spoken, the B lanes have finished
        deciding and the R lanes given work here have finished their rounds.

        ``messages`` (the caller's chat, as real turns) is preferred over the
        flattened ``conversation``; every mind lobe's prompt starts with the
        identical conversation, stored once. ``b_inject`` receives B's memory
        search results mid-turn; they go into B's region only, as do R lanes'
        objections and questions about the work B gave them.

        All hands register under this persona only: the mind as
        task=(persona_id, "*"), each R lane as (persona_id, lane_key).
        What may flow between them is shared_mind/sharing_policy.

        ``require_verification``: the reply ends with the marked result of a C
        check run on the finished text, or says none was completed
        (verification.py); the "done" event carries the record. With
        PERSONA_VERIFICATION=1, C can require the same with a VERIFY: line.

        Afterwards, in the background, C scores each of those allocations
        (``score_log``).

        cancel_event, set mid-stream, cancels generation itself, including
        R lanes no other open reply is waiting on.
        """
        self._turn_counter += 1
        turn = self._turn_counter
        name_prefix = f"{persona_id}.T{turn}."
        tok = self.hf.tokenizer
        exec_tools, call_required = restrict_tools(tools, tool_choice)
        gate = CallGate(exec_tools)

        stamp = time_note or f"current time (UTC): {_now_stamp()}"
        # Each receipt goes to the lane that asked, whether or not this request
        # allows further calls.
        returned: dict[str, tuple[LaneState, list[str]]] = {}
        for call_id, text in new_tool_results(messages).items():
            waiting = self._call_lane.get((persona_id, call_id), [])
            for lane_key in list(waiting):
                state = self._exec_lanes.get((persona_id, lane_key))
                if state is None:
                    continue
                waiting.remove(lane_key)
                state.results[call_id] = text
                name, arguments = state.calls[call_id]
                returned.setdefault(lane_key, (state, []))[1].append(
                    f"Result of {name}({json.dumps(arguments, ensure_ascii=False)}): {_clip_middle(text, 1500)}")
                self.ledger.record(persona_id, "received a result", lane_key, detail=call_id,
                                   conversation=state.conversation_key)
            if not waiting:
                self._call_lane.pop((persona_id, call_id), None)
        # read after the receipts are filed, so B and C see who is already going on
        mentioned = call_ids(messages)
        related = {conversation_key} if conversation_key else set()
        related |= {s.conversation_key for (p, _), s in self._exec_lanes.items()
                    if p == persona_id and mentioned & set(s.calls)}
        # a turn that names no conversation and returns no receipt is shown no
        # one else's record
        record = self.ledger.report(persona_id, related) if related else ""

        def mind_prompt(role: str, role_stream: str, note: str = "") -> str:
            return role_prompt_shared_first(role, conversation, role_stream, tokenizer=tok, now=stamp,
                                            messages=messages, note=note)

        def assessed(owner: str) -> str:
            said = self._feedback.get((persona_id, owner))
            return f"\n\nThe verifier's last assessment of how you allocated: {said}" if said else ""

        prompts = {
            "L": mind_prompt("L", "", l_execution_note(exec_tools) + "\n\n" + L_ALLOCATION_NOTE
                             + "\n\n" + L_WATCH_NOTE + assessed("L")),
            "B": mind_prompt("B", b_fact, "\n\n" + b_note(exec_tools) + assessed("B")
                             + (f"\n\n{record}" if record else "")),
            "C": mind_prompt("C", "\n\n".join(x for x in (c_fact, record) if x),
                             "\n\n" + C_WATCH_NOTE
                             + (f"\n{VERIFY_NOTE}" if self.c_may_require else "")),
            "V": mind_prompt("V", v_fact),
        }
        # B keeps thinking for as long as L speaks: memories it finds mid-turn
        # are only useful to L while L is still generating.
        max_new = {"L": l_budget + self.l_allocation_budget, "B": max(bcv_budget, l_budget),
                   "C": max(bcv_budget, l_budget), "V": bcv_budget}  # C watches for as long as L can speak
        roles: tuple[str, ...] = ("L", "B", "C", "V")

        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()
        pending: set[str] = {"speech"} | ({"strategy"} if exec_tools else set())
        if self.c_may_require:
            pending.add("c-window")  # until C shows whether it opens by requiring a verification
        c_requires = RequireLines()
        reply_open = True
        required_by: list[str] = ["caller"] if require_verification else []
        said_parts: list[str] = []
        marks: dict[str, neural.Marks] = {}

        def mark(role: str, piece: str) -> "neural.Marks | None":
            if not neural.enabled(self._session):
                return None
            hand = name_prefix + role
            if hand not in marks:
                marks[hand] = neural.Marks(self._session, hand)
            marks[hand].add(piece)
            return marks[hand]

        def unsignalled(detail: str) -> None:
            self.ledger.record(persona_id, "signal not sent", "mind", detail=detail, conversation=conversation_key)
        failures: list[str] = []
        children: set[asyncio.Task] = set()   # waiting on this reply's R lane rounds
        attached: list[BigRound] = []         # the rounds this reply carries calls for
        listening: list[tuple[tuple, Any]] = []
        pathways: list[asyncio.Task] = []
        inboxes: dict[str, asyncio.Queue] = {"B": asyncio.Queue()}  # who can still be told something
        work: dict[str, Any] = {"b_lanes": [], "tasks": [], "words": {}, "refused": 0,
                                "could_execute": bool(exec_tools)}
        calls_out = 0
        assigned = 0

        def post(kind: str, value: Any = None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, value))

        def spawn(coro, label: str) -> None:
            pending.add(label)
            child = asyncio.create_task(coro)
            children.add(child)

            def _finished(t: asyncio.Task) -> None:
                children.discard(t)
                if not t.cancelled() and t.exception() is not None:
                    post("failed", (label, t.exception()))
                post("finished", label)

            child.add_done_callback(_finished)

        def tell(owner: str, text: str) -> None:
            """To the B lane that gave a task; to B itself once that one is done."""
            q = inboxes.get(owner) or inboxes.get("B")
            if q is not None:
                q.put_nowait(injected(text))

        def sink(state: LaneState, raw: str) -> None:
            post("call", (state, raw))

        def attach(round: BigRound) -> None:
            if round in attached:
                return
            attached.append(round)
            round.sinks.append(sink)
            key = (persona_id, id(round.state))
            listener = (lambda owner: lambda text: tell(owner, text))(round.state.origin[0])
            self._notice_listeners.setdefault(key, []).append(listener)
            listening.append((key, listener))
            spawn(round.wait(), f"{round.state.lane_key} round {id(round)}")

        def reach(state: LaneState, message: str) -> None:
            """More work or a result for a lane: into its running round, else a new one."""
            entry = self._lanes.get((persona_id, state.lane_key))
            if entry is not None and entry.get("paused") and entry.get("task") is None:
                self.ledger.record(persona_id, "held: the lane is paused", state.lane_key,
                                   conversation=state.conversation_key)
                return
            if state.round is not None and state.round.send(message):
                if exec_tools:
                    attach(state.round)
            elif exec_tools:
                begin(state, continuing=True)

        def begin(state: LaneState, *, continuing: bool) -> None:
            previous = state.round
            round = BigRound(self, persona_id, state, tools=exec_tools, continuing=continuing,
                             budget=self.lane_budget)
            if previous is not None and previous.task is not None and not previous.task.done():
                round.after = previous.task
            state.round = round
            attach(round)
            round.start()

        def mine(state: LaneState) -> bool:
            """Does this lane belong to the work of this conversation?"""
            return (bool(conversation_key) and state.conversation_key == conversation_key) \
                or bool(mentioned & set(state.calls)) or any(r.state is state for r in attached)

        async def give(owner: str, name: str, assignment: Assignment) -> None:
            """One task of one B lane: its own R lane."""
            nonlocal assigned
            origin = (owner, " ".join((name or assignment.task).split()).lower())
            state = next((v for (p, _), v in self._exec_lanes.items()
                          if p == persona_id and v.origin == origin and mine(v)), None)
            if state is None:
                if len(work["tasks"]) >= self.spawn_guard:
                    work["refused"] += 1
                    self.ledger.record(persona_id, "lane refused", owner, detail=f"runaway guard: {assignment.task}",
                                       conversation=conversation_key)
                    return
                state = LaneState(await self._mint_lane_key(persona_id), assignments=[assignment], origin=origin,
                                  conversation_key=conversation_key)
                self._remember_lane(persona_id, state)
                assigned += 1
                work["tasks"].append((owner, state.lane_key, assignment.task))
                begin(state, continuing=False)
                return
            if assignment in state.assignments:
                self.ledger.record(persona_id, "already has this task", state.lane_key, detail=assignment.task,
                                   conversation=state.conversation_key)
                if state.round is not None and not state.round.closed:
                    assigned += 1
                    attach(state.round)
                return
            state.assignments.append(assignment)
            assigned += 1
            work["tasks"].append((owner, state.lane_key, assignment.task))
            self.ledger.record(persona_id, "was given more", state.lane_key, detail=f"{owner}: {assignment.task}",
                               conversation=state.conversation_key)
            reach(state, f"More from the one who gave your task: {assignment.render()}")

        def wrote(owner: str, piece: str, blocks: BlockStream) -> None:
            """What a B lane wrote: work for execution. It cannot open B lanes."""
            work["words"].setdefault(owner, []).append(piece)
            for kind, m in blocks.feed(piece):
                if kind == "b_lane":
                    self.ledger.record(persona_id, "asked L for a B lane", owner, detail=m.group(1) or m.group(2),
                                       conversation=conversation_key)
                elif exec_tools:
                    post("assign", (owner, m.group(1) or "", m.group(2)))

        async def think(role: str, name: str, context: str, inbox: asyncio.Queue, asked: str = "") -> None:
            owner = _lane_owner(name, context)
            inboxes[owner] = inbox
            self.ledger.record(persona_id, "B lane opened", role, detail=name, conversation=conversation_key)
            blocks = BlockStream("assign", "b_lane")

            def heard(_: str, piece: str, step: int) -> None:
                nonlocal asked
                if asked:  # the lane's hand is live now: L's words for it are signalled once
                    words, asked = asked, ""
                    neural.point(self._session, marks.get(name_prefix + "L"), words,
                                 [name_prefix + role], "assign", unsignalled)
                if INJECTED not in piece:  # read, not written
                    mark(role, piece)
                    wrote(owner, piece, blocks)

            outcome, detail = "finished", name
            label_as = getattr(self._session, "label_as", None)
            if label_as is not None and name:
                label_as(name_prefix + role, f"B, on {name}")
            try:
                await self._admit(
                    lambda: run_group_on_session(
                        self._session, (role,),
                        {role: mind_prompt("T", "", "\n\n" + b_lane_note(name, context, exec_tools)
                                           + assessed(owner))},
                        {role: max(bcv_budget, l_budget)}, tok, scheduler=self._scheduler, on_token=heard,
                        name_prefix=name_prefix, task=(persona_id, "*"), inject={role: inbox},
                    ),
                    lambda: self._session.can_admit(1),
                    lambda: self.ledger.record(persona_id, "waiting for room", role, detail=name,
                                               conversation=conversation_key))
            except Exception as exc:  # noqa: BLE001 -- recorded for C; never fails the reply
                outcome, detail = "failed", f"{name}: {exc!r}"
            finally:
                if inboxes.get(owner) is inbox:
                    del inboxes[owner]
            self.ledger.record(persona_id, f"B lane {outcome}", role, detail=detail,
                               conversation=conversation_key)

        opened_lanes: set[str] = set()

        def open_b_lane(name: str, context: str, written: str = "") -> None:
            """L decided on another B lane."""
            owner = _lane_owner(name, context)
            if owner in opened_lanes or len(opened_lanes) >= self.spawn_guard:
                work["refused"] += 1
                self.ledger.record(persona_id, "B lane refused", name or "unnamed",
                                   detail="already open" if owner in opened_lanes else "runaway guard",
                                   conversation=conversation_key)
                return
            opened_lanes.add(owner)
            work["b_lanes"].append((name, context))
            role = f"dim{len(opened_lanes)}"
            child = asyncio.create_task(think(role, name, context, asyncio.Queue(), written))
            # B lanes belong to the mind, not to this reply: they keep thinking
            # even when the reply is already complete
            pathways.append(child)
            live.add(child)
            child.add_done_callback(live.discard)
            if exec_tools:  # they may give work whose calls this reply must carry
                pending.add(role)
                child.add_done_callback(lambda _: post("finished", role))

        # This turn goes ahead of queued work: L is waiting to speak. If
        # running hands hold the slots it needs, it waits for them.
        l_hand = name_prefix + "L"
        self._claiming.add(l_hand)

        def require(found: list[str]) -> None:
            """C's requirements, taken while it writes (same thread as the reply's loop)."""
            for words in found:
                if reply_open:
                    required_by.append(f"C: {words}")
                else:  # too late for this reply: on the record, never silently dropped
                    self.ledger.record(persona_id, "asked for verification after the reply ended", "C",
                                       detail=words, conversation=conversation_key)
            if reply_open and c_requires.waiting != ("c-window" in pending):
                pending.symmetric_difference_update({"c-window"})
                post("wake")
        try:
            deadline = loop.time() + self.admit_timeout
            while (not self._session.can_admit(len(roles)) and loop.time() < deadline
                   and not (cancel_event is not None and cancel_event.is_set())
                   and self._session.live_hands()):
                await asyncio.sleep(0.05)
        except BaseException:
            self._claiming.discard(l_hand)
            raise

        # Receipts first: a lane that was waiting goes on without waiting for B.
        for lane_key, (state, results) in returned.items():
            reach(state, "\n".join(results))

        l_blocks = BlockStream("b_lane")
        l_meter = SpeechFilter()
        l_said = 0
        b_blocks = BlockStream("assign", "b_lane")
        c_notices = LineNotices()

        def on_token(role: str, piece: str, step: int) -> None:
            nonlocal l_said
            own = mark(role, piece) if INJECTED not in piece else None
            if role == "L":
                self._claiming.discard(l_hand)
                post("L", piece)
                # not tied to the reply's loop: a lane opens the moment L's block closes
                for _, m in l_blocks.feed(piece):
                    loop.call_soon_threadsafe(open_b_lane, m.group(1) or "", m.group(2), m.group(0))
                if l_meter.feed(piece):
                    l_said += 1
                if l_said >= l_budget and not l_meter.holding:
                    max_new["L"] = 0  # the caller's limit is on speech: L is done
            elif INJECTED in piece:
                return  # read, not written: it can start nothing
            elif role == "B":
                wrote("B", piece, b_blocks)
            elif role == "C":
                if self.c_may_require:
                    require(c_requires.feed(piece))
                for kind, words in c_notices.feed(piece):
                    if kind == "OBJECT":
                        self.ledger.record(persona_id, "objected", "C", detail=words, conversation=conversation_key)
                        # a global function: whatever lobe is generating (speech, every B lane, execution,
                        # workers) is pointed at the flag, and told in words where it has a way to hear
                        heard_by = sorted({h for lobe in ("L", "B", "R") for h in self._session.live_of(persona_id, lobe)
                                           if h.startswith(name_prefix) or lobe == "R"} | {name_prefix + "L", name_prefix + "B"})
                        neural.point(self._session, own, words, heard_by, "contradiction", unsignalled)
                        neural.nudge(self._session, name_prefix + "C", heard_by, unsignalled)
                        loop.call_soon_threadsafe(tell, "B", f"The verifier objects: {words}")
                        for lane_owner in [o for o in inboxes if o != "B"]:
                            loop.call_soon_threadsafe(tell, lane_owner, f"The verifier objects: {words}")
                        for running in list(attached):
                            if not running.closed:
                                loop.call_soon_threadsafe(running.send, f"The verifier objects: {words}")

        forwarding: "asyncio.Task | None" = None
        b_local = inboxes["B"]
        if b_inject is not None:
            while not b_inject.empty():
                b_local.put_nowait(injected(b_inject.get_nowait()))

            async def forward() -> None:
                while True:
                    b_local.put_nowait(injected(await b_inject.get()))

            forwarding = asyncio.create_task(forward())

        def b_is_done() -> None:
            inboxes.pop("B", None)
            if forwarding is not None:
                forwarding.cancel()

        def on_role_finished(role: str, result: Any) -> None:
            if role == "L":
                # stopped by a limit rather than by its own end: not a whole reply
                if not result.token_ids or result.token_ids[-1] != tok.eos_token_id:
                    post("cut", "L")
                post("finished", "speech")
            elif role == "B":
                loop.call_soon_threadsafe(b_is_done)
                post("finished", "strategy")
            elif role == "C" and self.c_may_require:
                require(c_requires.close())

        task = asyncio.create_task(
            run_group_on_session(
                self._session, roles, prompts, max_new, tok,
                scheduler=self._scheduler,
                on_token=on_token, on_role_finished=on_role_finished,
                name_prefix=name_prefix, task=(persona_id, "*"),
                inject={"B": b_local},
                fatal_roles=frozenset({"L"}),
            )
        )
        # Strong reference: asyncio holds tasks only weakly. When a consumer
        # dropped this generator mid-stream, the group task was garbage
        # collected while still pending ("Task was destroyed but it is
        # pending!") and its hands were never removed -- every slot leaked
        # until the box answered "out of hand slots" to every turn.
        live = self.__dict__.setdefault("_live_group_tasks", set())
        live.add(task)
        task.add_done_callback(live.discard)
        task.add_done_callback(lambda _: self._claiming.discard(l_hand))
        task.add_done_callback(lambda _: b_is_done())

        speech = SpeechFilter()
        spoken = 0
        cut = False  # L's reply was stopped by its length limit
        cancelled = False
        loop_exited = False
        forced = False
        task_error: BaseException | None = None
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if not pending and queue.empty():
                    if call_required and not assigned and not calls_out and not forced:
                        # The caller demands a call and B assigned nothing: the
                        # person's own words are the assignment.
                        forced = True
                        asked = next((str(m.get("content") or "") for m in reversed(messages or [])
                                      if m.get("role") == "user"), conversation)
                        await give("B", "", Assignment(task=_clip_middle(asked, 4000)))
                        continue
                    break
                if task.done() and queue.empty():
                    # The group ended; whatever it never reported finished is over
                    # (surface its error instead of waiting forever).
                    if not task.cancelled() and task.exception() is not None:
                        task_error = task.exception()
                        break
                    pending.discard("speech")
                    pending.discard("strategy")
                    pending.discard("c-window")
                    if not pending:
                        continue
                try:
                    kind, value = await asyncio.wait_for(queue.get(), 0.05)
                except asyncio.TimeoutError:
                    continue  # poll tick: re-check cancellation and the group
                if kind == "L":
                    text = neutralise(speech.feed(value))
                    if text and spoken < l_budget:
                        spoken += 1
                        said_parts.append(text)
                        yield InferenceEvent(type="token", text=text)
                    elif text:
                        cut = True
                elif kind == "cut":
                    cut = True
                elif kind == "assign":
                    owner, name, body = value
                    assignment = parse_assignment(body)
                    if assignment is not None:
                        await give(owner, name, assignment)
                elif kind == "call":
                    state, raw = value
                    admitted = gate.admit(raw)
                    if admitted is None:
                        shared = gate.duplicate_of
                        if shared is not None and shared not in state.calls:
                            # another lane already sent this very call: it
                            # leaves once, and both lanes get its receipt
                            state.calls[shared] = next(
                                s.calls[shared] for (p, _), s in self._exec_lanes.items()
                                if p == persona_id and shared in s.calls)
                            self._call_lane.setdefault((persona_id, shared), []).append(state.lane_key)
                            self.ledger.record(persona_id, "shares a call", state.lane_key, detail=shared,
                                               conversation=state.conversation_key)
                            continue
                        if state.round is not None:
                            state.round.trace.calls_refused += 1
                        self.ledger.record(persona_id, "call refused", state.lane_key,
                                           detail=f"{gate.rejected[-1][0]}: {raw}", conversation=conversation_key)
                        continue
                    name, arguments = admitted
                    call_id = f"call_{uuid.uuid4().hex[:24]}"
                    state.calls[call_id] = (name, arguments)
                    gate.issued(call_id)
                    self._call_lane[(persona_id, call_id)] = [state.lane_key]
                    self.ledger.record(persona_id, "issued a call", state.lane_key, detail=name,
                                       conversation=state.conversation_key)
                    calls_out += 1
                    yield InferenceEvent(type="tool_call", tool_call_id=call_id, tool_name=name,
                                         tool_arguments=arguments)
                elif kind == "finished":
                    pending.discard(value)
                    if value == "speech":
                        text = neutralise(speech.flush())
                        if text and spoken < l_budget:
                            said_parts.append(text)
                            yield InferenceEvent(type="token", text=text)
                elif kind == "failed":
                    label, exc = value
                    failures.append(f"{label}: {exc!r}")
                    self.ledger.record(persona_id, "failed", label, detail=repr(exc),
                                       conversation=conversation_key)
            loop_exited = True
        finally:
            reply_open = False
            abandoned = cancelled or not loop_exited
            for round in attached:
                if sink in round.sinks:
                    round.sinks.remove(sink)
            for key, listener in listening:
                held = self._notice_listeners.get(key, [])
                if listener in held:
                    held.remove(listener)
                if not held:
                    self._notice_listeners.pop(key, None)
            if abandoned:
                # The consumer cancelled or went away: stop the group, its
                # thinking, and every R lane no other open reply is waiting on.
                # Their own cleanup frees the hands.
                task.cancel()
                for child in (*children, *pathways):
                    child.cancel()
                for round in attached:
                    if not round.sinks:
                        round.cancel()
                if forwarding is not None:
                    forwarding.cancel()
            elif self.c_scoring and task_error is None:
                self._in_background(self._score_turn(
                    persona_id, conversation_key, conversation, work, [task], list(attached), pathways),
                    f"score-{name_prefix}")

        # L is done. C/V and B lanes may still be finishing: they run
        # on in the background (strong references above, own cleanup).
        verification = None
        if required_by:
            if cancelled or task_error is not None or calls_out:
                # nothing finished to check: say so in the record, never in the words of a pass
                verification = {
                    "status": "pending" if calls_out and not (cancelled or task_error) else "not_completed",
                    "required_by": required_by,
                    "note": "the reply ends in tool calls" if calls_out else "the reply did not finish"}
            else:
                reply = "".join(said_parts)
                if cut:  # half a reply cannot pass
                    record = self.verifications.complete(
                        reply, None, required_by=required_by,
                        note="the reply was cut off at its length limit")
                    statement = self.verifications.statement(record, reply)
                    self.ledger.record(persona_id, f"verification {record.status}", "C", detail=record.note)
                else:
                    record, statement = await self._verify_reply(
                        persona_id, conversation, reply, attached, required_by)
                verification = record.to_dict()
                yield InferenceEvent(type="token", text=("\n\n" if said_parts else "") + statement)
        if task_error is not None:
            reason = f"error: {task_error!r}"
        elif cancelled:
            reason = "cancelled"
        elif calls_out:
            reason = "tool_calls"
        elif failures:
            reason = "error: " + "; ".join(failures)
        else:
            reason = "stop"
        yield InferenceEvent(type="done", finish_reason=reason, verification=verification)
