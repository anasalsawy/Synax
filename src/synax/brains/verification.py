"""Level 5 of C's authority: a verification result in L's reply, guaranteed by
the runtime and never by what a model writes or by steering it.

What is guaranteed
  * When a verification is required, a finished reply ends with a statement of
    the result of a check that ran after the reply was written, bound to that
    exact text; or says that it was not completed.
  * "passed" appears only when that check ran to a verdict, the verdict was yes,
    and every execution lane the reply rests on was verified yes.
  * A reply stopped by its length limit is not checked and cannot pass.
  * The statement's marker uses brackets no model text can contain here: L's
    words have them replaced before they leave (``neutralise``).

What is not guaranteed: that the verifier model judged correctly, or that L
never claims in ordinary words to have checked something. Free text cannot be
told apart mechanically; only the marked statement and the response metadata
are authentic.

No model, no torch.
"""
from __future__ import annotations

import hashlib
import itertools
import re
import time
from dataclasses import asdict, dataclass

OPEN, CLOSE = "⟦", "⟧"
# a line in which C asks for the reply to carry a verification result
REQUIRE_RE = re.compile(r"^[ \t]*VERIFY:[ \t]*(\S.*)$", re.M)
_BRACKETS = str.maketrans({OPEN: "[", CLOSE: "]"})


class RequireLines:
    """C's VERIFY: lines, read while C is writing, so the reply never waits for C
    to finish. ``waiting`` says whether the reply has anything to wait for from C:
    only until C's first words show whether it opens with a VERIFY: line, and
    while it is in the middle of one."""

    MARK = "VERIFY:"

    def __init__(self) -> None:
        self._line = ""
        self.opened = False  # C has shown how it opens
        self.waiting = True

    def feed(self, piece: str) -> list[str]:
        """The requirements completed by this piece."""
        *done, self._line = (self._line + piece).split("\n")
        found = [m.group(1).strip() for line in done for m in [REQUIRE_RE.match(line)] if m]
        self.opened = self.opened or any(line.strip() for line in done)
        head = self._line.lstrip()
        inside = head.startswith(self.MARK)
        if head and not inside and not self.MARK.startswith(head):
            self.opened = True
        self.waiting = inside or not self.opened
        return found

    def close(self) -> list[str]:
        """C has finished: what its last line required."""
        found = self.feed("\n")
        self.waiting = False
        return found

STATEMENTS = {
    "passed": "the verifier checked this reply after it was written and passed it",
    "failed": "the verifier checked this work and did NOT pass it",
    "inconclusive": "a check ran but gave no clear verdict; treat this reply as unverified",
    "not_completed": "no check was completed; treat this reply as unverified",
}


def neutralise(text: str) -> str:
    """A model's words cannot carry the runtime's marker."""
    return text.translate(_BRACKETS)


def parse_verdict(text: str):
    """True/False from the last 'COMPLETE: yes|no' line, else None."""
    m = re.findall(r"COMPLETE:\s*(yes|no)\b", text or "", flags=re.I)
    return None if not m else m[-1].lower() == "yes"


def digest(reply: str) -> str:
    return hashlib.sha256(reply.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VerificationRecord:
    id: int
    status: str                 # passed | failed | inconclusive | not_completed
    reply_sha256: str
    required_by: tuple          # who asked: "caller", "C: <what to check>"
    lanes: tuple                # (lane key, True | False | None) the reply rests on
    verdict_text: str
    completed_at: float | None
    note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lanes"] = [list(x) for x in self.lanes]
        d["required_by"] = list(self.required_by)
        return d


class VerificationLedger:
    """The only maker of records. A record's status follows from what ran."""

    def __init__(self, keep: int = 256) -> None:
        self.records: dict[int, VerificationRecord] = {}
        self.keep = keep
        self._ids = itertools.count(1)

    def complete(self, reply: str, checker_text: str | None, *, required_by=(), lanes=(),
                 note: str = "") -> VerificationRecord:
        """``checker_text``: what the verification hand wrote about exactly
        ``reply``; None if no check ran to its end."""
        verdict = None if checker_text is None else parse_verdict(checker_text)
        lane_verdicts = tuple((str(k), v) for k, v in lanes)
        if checker_text is None:
            status = "not_completed"
        elif verdict is False or any(v is False for _, v in lane_verdicts):
            status = "failed"
        elif verdict is None or any(v is None for _, v in lane_verdicts):
            status = "inconclusive"
        else:
            status = "passed"
        record = VerificationRecord(
            next(self._ids), status, digest(reply), tuple(required_by), lane_verdicts,
            (checker_text or "")[-600:], None if checker_text is None else time.time(), note)
        self.records[record.id] = record
        while len(self.records) > self.keep:
            del self.records[next(iter(self.records))]
        return record

    def statement(self, record: VerificationRecord, reply: str) -> str:
        """The marked sentence for this record, for exactly the reply it judged."""
        if self.records.get(record.id) is not record:
            raise ValueError("not a record of this ledger")
        if record.reply_sha256 != digest(reply):
            raise ValueError("this record judged a different reply")
        return f"{OPEN}Verification {record.status.replace('_', ' ')}: {STATEMENTS[record.status]}{CLOSE}"
