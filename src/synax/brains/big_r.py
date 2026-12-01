"""One R lane: its big R and the team it builds.

Every task of each B lane has an R lane of its own. Only its big R starts small
r workers, by writing <spawn> blocks, and the task decides how many; a worker
that writes one is asking the big R. What a hand may read and who may steer it
is shared_mind/sharing_policy (B and execution read each other and neither steers the other). A verifier, C's hand in
this lane, watches it and can object while it works.

A *round* is one stretch of activity: from the first hand to the last one
finishing. Between rounds the big R holds no hand slot; it persists as its
record (cognition.LaneState), which the next round is told.

The only limits are physical (hand slots: work waits for them) and a runaway
guard on spawns per round, which is logged when it trips.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import neural
from .cognition import (INJECTED, BlockStream, LaneState, LineNotices, _clip_middle, big_r_note, injected,
                        worker_note)
from .hogwild_group import run_group_on_session
from .prompts import role_prompt_shared_first
from .results import WorkerResult, WorkerTiming

log = logging.getLogger(__name__)

BIG = "big"
VERIFIER = "v_live"
_LANE_SYSTEM = "You are one hand of an execution lane. Your role and work are given right after this."


@dataclass
class HandTrace:
    """What the runtime itself measured about one hand."""
    name: str
    part: str
    spawned_by: str
    spawned_at: float
    started_at: float | None = None
    finished_at: float | None = None
    tokens: int = 0
    calls: int = 0
    outcome: str = "running"


@dataclass
class RoundTrace:
    opened_at: float = field(default_factory=time.time)
    hands: dict[str, HandTrace] = field(default_factory=dict)
    waited_for_room: int = 0
    spawns_refused: int = 0
    calls_refused: int = 0
    objections: list[str] = field(default_factory=list)

    def measured(self) -> dict:
        ran = [h for h in self.hands.values()
               if h.name != VERIFIER and h.started_at is not None and h.finished_at is not None]
        wall = (max(h.finished_at for h in ran) - min(h.started_at for h in ran)) if ran else 0.0
        busy = sum(h.finished_at - h.started_at for h in ran)
        edges = sorted([(h.started_at, 1) for h in ran] + [(h.finished_at, -1) for h in ran])
        now = peak = 0
        for _, step in edges:
            now += step
            peak = max(peak, now)
        return {
            "workers_spawned": sum(1 for h in self.hands.values() if h.spawned_by not in ("", "runtime")),
            "hands_ran": len(ran), "peak_concurrent": peak,
            "wall_seconds": round(wall, 3), "summed_hand_seconds": round(busy, 3),
            "waited_for_room": self.waited_for_room, "spawns_refused": self.spawns_refused,
            "calls_refused": self.calls_refused,
            "calls": sum(h.calls for h in self.hands.values()),
        }


class BigRound:
    """One round of one R lane. ``host`` is the inference interface."""

    def __init__(self, host: Any, persona_id: Any, state: LaneState, *, tools: list[dict] | None,
                 continuing: bool, budget: int) -> None:
        self.host, self.persona_id, self.state = host, persona_id, state
        self.tools, self.continuing, self.budget = tools, continuing, budget
        self.trace = RoundTrace()
        self.closed = False
        self.sinks: list[Callable[[LaneState, str], None]] = []
        self.pieces: dict[str, list[str]] = {}
        self.task: asyncio.Task | None = None
        self._running: set[asyncio.Task] = set()
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._undelivered: list[str] = []
        self._big_task: asyncio.Task | None = None
        self._big_passes = 0
        self._parts: set[str] = set()
        self._asked: set[str] = set()
        self._open = False
        self._reopened = False
        self.after: asyncio.Task | None = None  # this lane's previous round, if still closing
        self.scored = False
        self.source = ""  # what opened the lane, for its durable record

    # ------------------------------------------------------------ the outside
    def start(self) -> None:
        self.task = asyncio.create_task(self._run(), name=f"big-r-{self.persona_id}")

    async def wait(self) -> None:
        """Until the round ends; cancelling the waiter leaves the round alone."""
        await asyncio.shield(self.task)

    def cancel(self) -> None:
        self.closed = True  # nothing more is accepted, even if it never ran
        if self.task is not None and not self.task.done():
            self.task.cancel()

    def send(self, message: str) -> bool:
        """More from B, or a result, for this round; False when it is over and
        a new round is needed. Before its first hand starts there is nothing to
        send: that hand's brief will hold it."""
        if self.closed or (self.task is not None and self.task.done()):
            return False
        if not self._open:
            return True
        if self._big_task is not None and not self._big_task.done():
            text = injected(message)
            self._undelivered.append(text)
            self._inbox.put_nowait(text)
        else:
            self._start_big(message)
        return True

    # ------------------------------------------------------------ the round
    async def _run(self) -> WorkerResult:
        host, state = self.host, self.state
        key = None
        cancelled = False
        try:
            if self.after is not None:
                await asyncio.wait({self.after})
                self.after = None
            if not state.lane_key:
                state.lane_key = await host._mint_lane_key(self.persona_id)
            key = (self.persona_id, state.lane_key)

            async def hold() -> None:
                host._session.hold_lane(key)

            await host._admit(hold, lambda: True, self._waiting)
            try:
                await host._lane_opened(self)
                self._open = True
                self._start_big()
                self._start_verifier()
                while self._running:
                    done, _ = await asyncio.wait(set(self._running), return_when=asyncio.FIRST_COMPLETED)
                    self._running -= done
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                self.closed = True
                for t in self._running:
                    t.cancel()
                if self._running:
                    await asyncio.gather(*self._running, return_exceptions=True)
                host._session.release_lane(key)
                if self._open:
                    await host._lane_closed(self, cancelled=cancelled)
        finally:
            self.closed = True
        return self.result()

    def result(self) -> WorkerResult:
        words = [("".join(x for x in p if INJECTED not in x)).strip()
                 for n, p in self.pieces.items() if n != VERIFIER]
        timing = WorkerTiming(lobe=self.state.lane_key)
        timing.compute_started_at = self.trace.opened_at
        timing.finished_at = time.time()
        return WorkerResult(lobe=self.state.lane_key, text="\n\n".join(w for w in words if w),
                            token_ids=[], timing=timing)

    def _waiting(self) -> None:
        self.trace.waited_for_room += 1
        self.host.ledger.record(self.persona_id, "waiting for room", self.state.lane_key,
                                conversation=self.state.conversation_key)

    # ------------------------------------------------------------ hands
    def _start_big(self, also: str = "") -> None:
        self._big_passes += 1
        name = BIG if self._big_passes == 1 else f"{BIG}{self._big_passes}"
        # a new pass is told everything in its brief
        self._undelivered.clear()
        while not self._inbox.empty():
            self._inbox.get_nowait()
        self._big_task = self._start_hand(
            name, "", "runtime", lambda brief: big_r_note(brief) + (f"\n\n{also}" if also else ""), inbox=self._inbox)

    def spawn(self, part: str, by: str) -> None:
        """The big R starts a worker; from anyone else it is a request to the big R."""
        norm = " ".join(part.split()).lower()
        if self.closed or not norm:
            return
        if not by.startswith(BIG):
            if norm not in self._asked and norm not in self._parts and len(self._asked) < self.host.spawn_guard:
                self._asked.add(norm)
                self.host.ledger.record(self.persona_id, "asked for a worker", self.state.lane_key,
                                        detail=f"{by}: {part}", conversation=self.state.conversation_key)
                self.send(f"Worker {by} asks for another worker: {part}. You decide.")
            return
        if norm in self._parts or len(self._parts) >= self.host.spawn_guard:
            why = "same part already given out" if norm in self._parts else "runaway guard reached"
            self.trace.spawns_refused += 1
            self.host.ledger.record(self.persona_id, "spawn refused", self.state.lane_key,
                                    detail=f"{why}: {part}", conversation=self.state.conversation_key)
            return
        self._parts.add(norm)
        self.state.workers_spawned += 1
        name = f"r{self.state.workers_spawned}"
        team = [(h.name, h.part) for h in self.trace.hands.values() if h.part and h.finished_at is None]
        self.host.ledger.record(self.persona_id, "spawned a worker", self.state.lane_key,
                                detail=f"{name} (by {by}): {part}", conversation=self.state.conversation_key)
        self._start_hand(name, part, by, lambda brief: worker_note(brief, name, part, team))

    def _start_hand(self, name: str, part: str, by: str, note: Callable[[str], str],
                    inbox: asyncio.Queue | None = None) -> asyncio.Task:
        prompt, budget = self._fit(note)
        trace = self.trace.hands[name] = HandTrace(name, part, by, time.time())
        self.pieces[name] = []
        blocks = BlockStream("spawn", "tool_call")
        notices = LineNotices()
        heard: list[str] = []
        marks = self._marks(name)

        def on_token(role: str, piece: str, step: int) -> None:
            if trace.started_at is None:
                trace.started_at = time.time()
            self.pieces[name].append(piece)
            if inbox is not None and INJECTED in piece:
                heard.append(piece)  # read, not written: never parsed
                return
            trace.tokens += 1
            if marks is not None:
                marks.add(piece)
            for kind, m in blocks.feed(piece):
                if kind == "spawn":
                    self.spawn(m.group(1), name)
                else:
                    trace.calls += 1
                    self._emit(m.group(1))
            for kind, words in notices.feed(piece):
                self._notice(name, kind, words)
                if marks is not None and name.startswith(BIG):  # R highlights it for B
                    neural.point(self.host._session, marks, words,
                                 self.host._session.live_of(self.persona_id, "B"),
                                 "contradiction" if kind == "OBJECT" else "requirement", self._unsignalled)

        async def run() -> None:
            try:
                await self._decode(name, prompt, budget, on_token, inbox)
                trace.outcome = "finished"
            except asyncio.CancelledError:
                trace.outcome = "cancelled"
                raise
            except Exception as exc:  # noqa: BLE001 -- one hand failing ends only itself
                trace.outcome = f"failed: {exc!r}"
                self.host.ledger.record(self.persona_id, "failed", self.state.lane_key,
                                        detail=f"{name}: {exc!r}", conversation=self.state.conversation_key)
            finally:
                trace.finished_at = time.time()
                for kind, words in notices.flush():
                    self._notice(name, kind, words)
                said = "".join(p for p in self.pieces[name] if p not in heard).strip()
                if said:
                    self.state.reports.append((name, part, said))
                    del self.state.reports[:-48]
            if inbox is not None and not self.closed:
                missed = [m for m in self._undelivered if not any(m[:80] in p for p in heard)]
                if missed:
                    self._big_task = None
                    self._start_big("\n".join(m.replace(INJECTED, "").strip() for m in missed))

        task = asyncio.create_task(run())
        self._running.add(task)
        return task

    def _start_verifier(self) -> None:
        cue = (
            "The execution lane below is working right now and you can see its hands' words as they are "
            "written; they can see yours. You do none of the work and make no calls. Speak to them whenever "
            "it would help: duplicated work, something missing, a mistake, a call beyond the work given or "
            "what the person permitted, something claimed done without a result. Object if parts that could "
            "run at the same time are being done one after another or left waiting, and if workers were "
            "started that add nothing. Start a line that needs action with OBJECT:. When you judge the whole "
            "work, end with 'COMPLETE: yes' or 'COMPLETE: no'.\n\n" + _clip_middle(self.state.brief(), 4000)
        )
        prompt = role_prompt_shared_first("C", cue, "", tokenizer=self.host.hf.tokenizer)
        trace = self.trace.hands[VERIFIER] = HandTrace(VERIFIER, "", "", time.time())
        self.pieces[VERIFIER] = []
        notices = LineNotices()
        marks = self._marks(VERIFIER)

        def objected(words: str) -> None:
            self.trace.objections.append(words)
            self.host.ledger.record(self.persona_id, "verifier objected", self.state.lane_key, detail=words,
                                    conversation=self.state.conversation_key)
            running = self._big_task is not None and not self._big_task.done()
            if running or not self._reopened:
                # a big R that had already finished gets one more pass to answer
                self._reopened = self._reopened or not running
                self.send(f"The verifier objects: {words}")

        def on_token(role: str, piece: str, step: int) -> None:
            if trace.started_at is None:
                trace.started_at = time.time()
            self.pieces[VERIFIER].append(piece)
            trace.tokens += 1
            if marks is not None:
                marks.add(piece)
            for kind, words in notices.feed(piece):
                if kind == "OBJECT":
                    objected(words)
                    if marks is not None:  # C draws the lane's big R to it
                        mine = self._hand("")
                        flagged = [n for n in self.host._session.live_of(self.persona_id, "R")
                                   if n.startswith(mine)]
                        neural.point(self.host._session, marks, words, flagged, "contradiction", self._unsignalled)
                        neural.nudge(self.host._session, marks.hand, flagged, self._unsignalled)

        used = len(self.host.hf.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        room = getattr(self.host._session, "hand_cap", 2048) - used - 24

        async def run() -> None:
            try:
                await self._decode(VERIFIER, prompt, max(48, min(self.budget, 400, room)), on_token, None)
            except Exception as exc:  # noqa: BLE001
                self.host.ledger.record(self.persona_id, "failed", self.state.lane_key,
                                        detail=f"verifier: {exc!r}", conversation=self.state.conversation_key)
            finally:
                trace.finished_at = time.time()
                for kind, words in notices.flush():
                    if kind == "OBJECT":
                        objected(words)

        self._running.add(asyncio.create_task(run()))

    def _hand(self, name: str) -> str:
        return f"{self.persona_id}.{self.state.lane_key}.{name}"

    def _marks(self, name: str) -> "neural.Marks | None":
        session = getattr(self.host, "_session", None)
        return neural.Marks(session, self._hand(name)) if neural.enabled(session) else None

    def _unsignalled(self, detail: str) -> None:
        self.host.ledger.record(self.persona_id, "signal not sent", self.state.lane_key, detail=detail,
                                conversation=self.state.conversation_key)

    async def _decode(self, name: str, prompt: str, budget: int, on_token: Callable,
                      inbox: asyncio.Queue | None) -> None:
        host = self.host

        label_as = getattr(host._session, "label_as", None)
        if label_as is not None and name.startswith("big") and self.state.assignments:
            label_as(self._hand(name), f"R, on {self.state.assignments[-1].task}")

        async def claim() -> None:
            await run_group_on_session(
                host._session, (name,), {name: prompt}, {name: budget}, host.hf.tokenizer,
                scheduler=host._scheduler, on_token=on_token,
                name_prefix=self._hand(""),
                task=(self.persona_id, self.state.lane_key),
                inject={name: inbox} if inbox is not None else None,
            )

        await host._admit(claim, lambda: host._session.can_admit(1), self._waiting)

    def _fit(self, note: Callable[[str], str]) -> tuple[str, int]:
        """The hand's prompt, with the lane record shortened until it fits."""
        tok = self.host.hf.tokenizer
        cap = getattr(self.host._session, "hand_cap", 2048)
        for total in (12000, 6000, 3000, 1500, 600):
            brief = self.state.brief(per_result=total // 3, total=total)
            prompt = role_prompt_shared_first(
                "R", "Execution lane.", "", tokenizer=tok, tools=self.tools, shared_system=_LANE_SYSTEM,
                note=note(brief))
            used = len(tok(prompt, add_special_tokens=False)["input_ids"])
            if used <= cap - 200:
                break
        return prompt, max(48, min(self.budget, cap - used - 24))

    # ------------------------------------------------------------ what leaves
    def _emit(self, raw: str) -> None:
        if self.sinks:
            self.sinks[-1](self.state, raw)
        else:
            self.host.ledger.record(self.persona_id, "call with no open reply to carry it",
                                    self.state.lane_key, detail=raw,
                                    conversation=self.state.conversation_key)

    def _notice(self, name: str, kind: str, words: str) -> None:
        what = "objected" if kind == "OBJECT" else "asked"
        self.host.ledger.record(self.persona_id, what, self.state.lane_key, detail=f"{name}: {words}",
                                conversation=self.state.conversation_key)
        for listener in list(self.host._notice_listeners.get((self.persona_id, id(self.state)), ())):
            with contextlib.suppress(Exception):
                listener(f"{self.state.lane_key} {name} {'objects' if kind == 'OBJECT' else 'asks'}: {words}")
