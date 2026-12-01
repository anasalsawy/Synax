"""The parts of Persona's cognitive laws that are ordinary, testable code
(docs/architecture/README.md). No model, no torch.

* L decides how many B lanes the thinking needs: <b_lane> blocks. B always
  holds the whole objective; each further B lane holds one responsibility.
* Each B lane decides how many big Rs it engages: <assign> blocks, one R lane
  per task name.
* Each big R decides how many small r workers it needs: <spawn> blocks. A
  worker may ask; only the big R starts one.
  Nothing here fixes how many lanes or workers there are.
* R alone executes: only tool calls written by execution workers, and naming a
  tool the caller offered, ever leave the system.
* L alone speaks: control blocks never reach the user.
* The runtime records lane creation, assignments, calls and timing, so C has
  evidence that does not depend on a model's own account.

Nothing here decides *what* to think or do; it only moves what a lobe wrote to
where the boundaries allow it to go.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

BLOCK_RES = {
    "assign": re.compile(r"<assign(?:\s+name\s*=\s*\"([^\"]*)\")?\s*>\s*(.*?)\s*</assign>", re.S),
    "b_lane": re.compile(r"<b_lane(?:\s+name\s*=\s*\"([^\"]*)\")?\s*>\s*(.*?)\s*</b_lane>", re.S),
    "tool_call": re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S),
    "spawn": re.compile(r"<spawn>\s*(.*?)\s*</spawn>", re.S),
}
_CONTROL_TAG = re.compile(r"<(/?)(tool_call|assign|b_lane|spawn)\b", re.I)
# how text fed into a lobe mid-thought is marked, so it is never read back as its own
INJECTED = "[While you work:]"


def injected(text: str) -> str:
    return f"\n\n{INJECTED} {defang(text)}\n"


# a line one lobe addresses to another: an objection or a request to clarify
NOTICE_RE = re.compile(r"^[ \t]*(OBJECT|CLARIFY):[ \t]*(\S.*)$", re.M)


def defang(text: str) -> str:
    """Text fed into a lobe's own stream (a memory, a result, a peer's
    objection) is something it reads, never something it wrote: control tags in
    it must not be able to start work."""
    return _CONTROL_TAG.sub(lambda m: f"[{m.group(1)}{m.group(2)}", text)


class LineNotices:
    """OBJECT: / CLARIFY: lines, each reported once as soon as it is complete."""

    def __init__(self) -> None:
        self._line = ""

    def feed(self, piece: str) -> list[tuple[str, str]]:
        self._line += piece
        done, sep, self._line = self._line.rpartition("\n")
        return [(m.group(1), m.group(2).strip()) for m in NOTICE_RE.finditer(done)] if sep else []

    def flush(self) -> list[tuple[str, str]]:
        rest, self._line = self._line, ""
        return [(m.group(1), m.group(2).strip()) for m in NOTICE_RE.finditer(rest)]


class BlockStream:
    """Finds each complete control block once, as a stream of text pieces
    closes it -- so work starts when it is written, not when its author ends."""

    def __init__(self, *kinds: str) -> None:
        self.kinds = kinds
        self.text = ""
        self._seen = {k: 0 for k in kinds}

    def feed(self, piece: str) -> list[tuple[str, re.Match]]:
        self.text += piece
        out: list[tuple[str, re.Match]] = []
        if ">" not in piece:
            return out
        for kind in self.kinds:
            found = list(BLOCK_RES[kind].finditer(self.text))
            out.extend((kind, m) for m in found[self._seen[kind]:])
            self._seen[kind] = len(found)
        return out


class SpeechFilter:
    """L is the only speaker, and it speaks words: control blocks (a tool call,
    an assignment, a dimension) are removed from the stream, including one that
    is cut off mid-way. Everything else passes through as soon as it cannot be
    the start of such a block."""

    _TAGS = (("<tool_call>", "</tool_call>"), ("<assign", "</assign>"),
             ("<b_lane", "</b_lane>"), ("<spawn>", "</spawn>"))

    def __init__(self) -> None:
        self._buf = ""
        self._closing: str | None = None

    @property
    def holding(self) -> bool:
        """Inside a block, or in what may still become one."""
        return self._closing is not None or bool(self._buf)

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while self._buf:
            if self._closing is not None:
                end = self._buf.find(self._closing)
                if end < 0:
                    break
                self._buf = self._buf[end + len(self._closing):]
                self._closing = None
                continue
            lt = self._buf.find("<")
            if lt < 0:
                out.append(self._buf)
                self._buf = ""
                break
            out.append(self._buf[:lt])
            self._buf = self._buf[lt:]
            opened = next(((o, c) for o, c in self._TAGS if self._buf.startswith(o)), None)
            if opened:
                self._buf = self._buf[len(opened[0]):]
                self._closing = opened[1]
            elif any(o.startswith(self._buf) for o, _ in self._TAGS):
                break  # could still become a tag: wait for more text
            else:
                out.append("<")
                self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        """End of speech: release a lone '<' tail; drop an unfinished block."""
        tail = "" if self._closing is not None or any(
            self._buf and o.startswith(self._buf) and len(self._buf) > 1 for o, _ in self._TAGS) else self._buf
        self._buf, self._closing = "", None
        return tail


@dataclass(frozen=True)
class Assignment:
    """Everything execution is told about the objective."""
    task: str
    next_step: str = ""

    def render(self) -> str:
        return f"Assignment: {self.task}" + (f"\nNext step: {self.next_step}" if self.next_step else "")


def parse_assignment(body: str) -> Assignment | None:
    body = (body or "").strip()
    if not body:
        return None
    try:
        data = json.loads(body)
    except ValueError:
        return Assignment(task=body)  # plain words are an assignment too
    if not isinstance(data, dict):
        return Assignment(task=body)
    task = str(data.get("task") or "").strip()
    if not task:
        return None
    return Assignment(task=task, next_step=str(data.get("next_step") or "").strip())


# ------------------------------------------------------------------ tool calls
def tool_names(tools: list[dict] | None) -> set[str]:
    names = set()
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        name = (fn or t or {}).get("name") if isinstance(fn or t, dict) else None
        if name:
            names.add(str(name))
    return names


def restrict_tools(tools: list[dict] | None, tool_choice: Any) -> tuple[list[dict] | None, bool]:
    """Apply the caller's ``tool_choice``: (tools execution may use, whether a
    call is required)."""
    if not tools or tool_choice == "none":
        return None, False
    if isinstance(tool_choice, dict):
        wanted = str((tool_choice.get("function") or tool_choice).get("name") or "")
        only = [t for t in tools if wanted in tool_names([t])]
        return (only or None), bool(only)
    return tools, tool_choice == "required"


class CallGate:
    """The execution boundary for one response: a call leaves only if its tool
    was offered, its arguments parse, and an identical call has not already
    left (several workers share one lane; a side effect happens once)."""

    def __init__(self, tools: list[dict] | None) -> None:
        self.allowed = tool_names(tools)
        self._issued: dict[str, str] = {}  # the call -> the id it left with
        self._admitted = ""
        self.duplicate_of: str | None = None  # id of the call the last refusal repeated
        self.rejected: list[tuple[str, str]] = []  # (reason, raw)

    def issued(self, call_id: str) -> None:
        """The id the last admitted call left with."""
        self._issued[self._admitted] = call_id

    def admit(self, raw: str) -> tuple[str, dict] | None:
        self.duplicate_of = None
        try:
            data = json.loads(raw)
            name, args = data["name"], data.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(name, str) or not isinstance(args, dict):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.rejected.append(("unparseable", raw))
            return None
        if name not in self.allowed:
            self.rejected.append(("tool not offered", raw))
            return None
        key = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
        if key in self._issued:
            self.rejected.append(("duplicate", raw))
            self.duplicate_of = self._issued[key] or None
            return None
        self._issued[key] = ""
        self._admitted = key
        return name, args


# ------------------------------------------------------- lanes and their record
def _clip_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-(limit - head):]}"


@dataclass
class LaneState:
    """One R lane's own record, kept for as long as its task needs it: the
    work its B lane gave it, the calls its workers issued, the receipts for exactly
    those calls, what its workers reported, and C's view of how it split work."""
    lane_key: str
    assignments: list[Assignment] = field(default_factory=list)
    origin: tuple[str, str] = ("B", "")  # the B lane that owns this task, and the task's name
    conversation_key: str = ""
    calls: dict[str, tuple[str, dict]] = field(default_factory=dict)
    results: dict[str, str] = field(default_factory=dict)
    reports: list[tuple[str, str, str]] = field(default_factory=list)  # worker, its part, its words
    feedback: str = ""
    workers_spawned: int = 0
    round: Any = field(default=None, repr=False, compare=False)

    def brief(self, *, per_result: int = 4000, total: int = 12000) -> str:
        """What this lane's hands are told: nothing but this lane's own."""
        work = "\n".join(f"{i}. {a.render()}" for i, a in enumerate(self.assignments, 1))
        lines = ["This lane's task, oldest first (later entries add to or correct earlier ones):\n"
                 + _clip_middle(work, total)]
        if self.calls:
            receipts = []
            for cid, (name, args) in self.calls.items():
                got = self.results.get(cid)
                receipts.append(
                    f"- {name}({json.dumps(args, ensure_ascii=False)}) -> "
                    + ("(no result yet)" if got is None else _clip_middle(got, per_result)))
            lines.append("Calls this lane already issued, with their results:\n"
                         + _clip_middle("\n".join(receipts), total))
        if self.reports:
            said = "\n".join(f"- {who} ({_clip_middle(part, 120) or 'whole task'}): {_clip_middle(words, 800)}"
                             for who, part, words in self.reports[-12:])
            lines.append("What this lane's workers reported before:\n" + _clip_middle(said, total // 2))
        if self.feedback:
            lines.append("The verifier's last assessment of how this lane split its work: " + self.feedback)
        return "\n\n".join(lines)


def _content_text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def call_ids(messages: list[dict] | None) -> set[str]:
    """Every tool call id the request's history mentions. The runtime issued
    them, so they say which earlier work belongs to this conversation even
    when the host sends no conversation identifier."""
    ids: set[str] = set()
    for m in messages or []:
        if m.get("tool_call_id"):
            ids.add(str(m["tool_call_id"]))
        ids.update(str(c["id"]) for c in m.get("tool_calls") or [] if isinstance(c, dict) and c.get("id"))
    return ids


def new_tool_results(messages: list[dict] | None) -> dict[str, str]:
    """The receipts this request brings: the tool messages after the last
    assistant message."""
    out: dict[str, str] = {}
    for m in reversed(messages or []):
        if m.get("role") != "tool":
            break
        if m.get("tool_call_id"):
            out[str(m["tool_call_id"])] = _content_text(m.get("content"))
    return out


class LaneLedger:
    """What the runtime itself saw: lanes opening, what each was assigned,
    calls leaving, receipts arriving, lanes ending -- each with its time."""

    def __init__(self, keep: int = 400) -> None:
        self._events: dict[Any, deque] = {}
        self.keep = keep

    def record(self, persona_id: Any, kind: str, lane: str, **info: Any) -> None:
        q = self._events.setdefault(persona_id, deque(maxlen=self.keep))
        q.append({"at": time.time(), "kind": kind, "lane": lane, **info})

    def events(self, persona_id: Any, conversations: set[str] | None = None) -> list[dict]:
        """This persona's events; limited to ``conversations`` when given."""
        rows = list(self._events.get(persona_id, ()))
        if conversations is None:
            return rows
        return [r for r in rows if r.get("conversation") in conversations]

    def report(self, persona_id: Any, conversations: set[str] | None = None, last: int = 24) -> str:
        rows = self.events(persona_id, conversations)[-last:]
        if not rows:
            return ""
        now = time.time()
        return "Lane record (observed by the runtime):\n" + "\n".join(
            f"- {int(now - r['at'])}s ago {r['lane']} {r['kind']}"
            + (f": {_clip_middle(str(r['detail']), 160)}" if r.get("detail") else "")
            for r in rows)


# --------------------------------------------------------------------- the laws
B_SPAWNING_LAW = (
    "Whenever an essential dimension of a problem has its own substantial body of relevant context, it "
    "must receive a dedicated cognitive pathway so that its reasoning is not compromised by competing "
    "context from other dimensions."
)
R_SPAWNING_LAW = (
    "Whenever multiple useful operations can progress concurrently, distribute them across execution "
    "lanes and begin them immediately. Never delay an available operation merely because another "
    "operation is unfinished. Sequential execution is permitted when an actual dependency, resource "
    "conflict or correctness requirement makes concurrency inappropriate."
)

L_ALLOCATION_NOTE = (
    "You also decide how the thinking is spread. " + B_SPAWNING_LAW + " To open such a B lane, write "
    "<b_lane name=\"short name\">what it is responsible for, with the context that belongs to it</b_lane>. "
    "Judge how many from the nature, complexity and intellectual demands of the task: enough that nothing "
    "essential is neglected, none that would only repeat another, and none for a simple question. B already "
    "holds the whole objective. The person never sees these blocks. Open them as soon as you know them and "
    "do not wait for them before answering."
)
# C is the only lobe that influences another while it writes: it reads L's words as they are written
# and flags a fault at once, and L, which reads C as C writes, reconsiders before going on.
C_WATCH_NOTE = (
    "Every other lobe is writing right now (speech, strategy, execution, workers) and you can read their words "
    "as they appear. Watch them as they are written. The moment a word, number, claim, step or call is "
    "wrong, unsupported, off what the person asked, or contradicts the conversation, start a line with "
    "OBJECT: that names whose work and what the fault is, and gives what is right, in a few words. They read "
    "you as you write and will correct themselves. Say nothing while the work is sound."
)
L_WATCH_NOTE = (
    "The verifier reads your words as you write them. If a line starting OBJECT: from it appears, stop "
    "and reconsider what you were saying: if it is right, correct yourself in your next words (say what "
    "was wrong and give the right answer) before going on; if it is mistaken, carry on."
)
_ONLY_L_OPENS_LANES = (
    "Only L opens B lanes. If an essential dimension has none, say so plainly: L reads you as you write."
)

SPAWN_PROTOCOL = (
    "To start a small r worker, write <spawn>exactly what it must do, with the facts it needs</spawn>. It "
    "starts the moment the block closes and works at the same time as you."
)
_NOTICE_PROTOCOL = (
    "You read B's thinking as it is written and may challenge it. To object or to ask the one who gave the "
    "work, write a line starting OBJECT: or CLARIFY:."
)


def big_r_note(brief: str) -> str:
    return (
        "\n\nYou are the big R of this lane. The task below is this lane's alone; you are responsible for getting "
        "it done as soon as it can correctly be done. You alone decide how many small r workers it needs: weigh "
        "what can really run at the same time, how much sooner that finishes, what each worker costs, which "
        "operations depend on others, and accuracy, reliability and correctness. " + R_SPAWNING_LAW
        + " None is a good number when the task does not divide; do yourself what is not worth handing out. "
        + SPAWN_PROTOCOL + " " + _NOTICE_PROTOCOL + " Never repeat a call that already has a result.\n\n" + brief
    )


def worker_note(brief: str, name: str, part: str, team: list[tuple[str, str]]) -> str:
    others = "\n".join(f"- {n}: {_clip_middle(p, 160)}" for n, p in team if n != name)
    return (
        f"\n\nYou are small r worker {name} under this lane's big R. Do your part; others are working at the "
        "same time and you see their words as they write them, so do not repeat what one of them is doing. "
        "Only the big R starts workers: if your part needs another one, ask with <spawn>what it should do</spawn> "
        "and the big R decides. " + _NOTICE_PROTOCOL + " Never repeat a call that already has a result.\n\n"
        + brief + (f"\n\nAlso working now:\n{others}" if others else "") + f"\n\nYour part: {part}"
    )


def b_execution_note(tools: list[dict] | None) -> str:
    if not tools:
        return ""
    lines = []
    for t in tools:
        fn = t.get("function", t)
        lines.append(f"- {fn.get('name')}: {_clip_middle(str(fn.get('description', '')), 200)}")
    return (
        "\n\nYou cannot use tools. Your execution side can. To have something done or looked up, engage a big R: "
        "write <assign name=\"short task name\">{\"task\": \"what to achieve, with the facts needed to do it\", "
        "\"next_step\": \"where to start\"}</assign> as soon as you know it. You decide how many big Rs you need. "
        "The thinking is already spread across B lanes, so one is often enough; give another its own new name "
        "whenever further operational distribution would help. The same name again reaches the same big R with "
        "more work or a correction, even while it works. A big R reads your thinking as you write it, but its work is "
        "what you assign to it; it may object or ask you back, and you may challenge it the same way you assign. "
        "It decides its own workers. Do not assign again what the lane record shows is already assigned.\n"
        "Tools the execution side has:\n" + "\n".join(lines)
    )


def b_note(tools: list[dict] | None) -> str:
    """The standing B: the whole objective."""
    return (
        "L may open further B lanes, each responsible for one dimension; you read them as they write, so cover "
        "what they do not. " + _ONLY_L_OPENS_LANES + b_execution_note(tools)
    )


def l_execution_note(tools: list[dict] | None) -> str:
    if not tools:
        return ""
    return (
        "\n\nYou do not call tools. Acting is done by your execution side, which can use: "
        + ", ".join(sorted(tool_names(tools)))
        + ". Speak of that work as yours, and say something was done only when a result in front of you "
        "shows it."
    )


def b_lane_note(name: str, context: str, tools: list[dict] | None = None) -> str:
    return (
        f"You are a B lane, with primary responsibility for one dimension of this problem: {name or 'unnamed'}.\n"
        f"Its context: {context}\n"
        "Reason about it as deeply as it needs while the other lanes work on theirs; what you write is visible "
        "to the whole mind as you write it. You do not address the person. " + _ONLY_L_OPENS_LANES
        + b_execution_note(tools)
    )
