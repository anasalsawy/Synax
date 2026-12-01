"""Where the runtime turns what lobes already do into directed attention.

  L opens a B lane         L marks the words of that block for the new lane
  C or a lane's verifier   its OBJECT: line is marked for B and L, or for the
  objects                  lane's big R
  R objects or asks        the line is marked for B

The words still travel as before (they are read through shared attention, and
the existing notices are unchanged); this adds a signal pointing at them. It does
nothing unless the session has signals enabled, and a refusal (no route, source
already finished, no free slot) is recorded, never raised into the reply.
"""
from __future__ import annotations

from typing import Any, Callable


class Marks:
    """Where the words a hand is writing sit in its own region.

    ``add`` is called with each piece as it is chosen: it will be written at the
    region's current end by the hand's next step, so everything before the newest
    piece can be marked."""

    def __init__(self, session: Any, hand: str) -> None:
        self.session, self.hand = session, hand
        self.text = ""
        self._pieces: list[tuple[int, int, int]] = []  # (first char, end char, token position)

    def add(self, piece: str) -> None:
        position = self.session.written(self.hand)
        if position is None:
            return
        self._pieces.append((len(self.text), len(self.text) + len(piece), position))
        self.text += piece

    def span(self, words: str, limit: int) -> tuple[int, int] | None:
        """Token positions [start, end) of the last time ``words`` was written,
        among tokens already in the region; at most its last ``limit``."""
        at = self.text.rfind(words) if words else -1
        if at < 0 or not self._pieces:
            return None
        newest = self._pieces[-1][2]
        inside = [p for a, b, p in self._pieces if b > at and a < at + len(words) and p < newest]
        if not inside:
            return None
        start, end = min(inside), max(inside) + 1
        return max(start, end - limit), end


def enabled(session: Any) -> bool:
    return getattr(session, "signals", None) is not None


def point(session: Any, marks: Marks | None, words: str, targets, kind: str,
          record: Callable[[str], None] | None = None) -> int:
    """The writer of ``words`` draws each target's attention to them. Returns how
    many signals were issued."""
    from ..shared_mind.signals import Refused
    if marks is None or not enabled(session):
        return 0
    span = marks.span(words, session.pin_cap)
    if span is None:
        return 0
    issued = 0
    for target in targets:
        if target == marks.hand:
            continue
        try:
            session.direct(marks.hand, target, marks.hand, *span, kind)
            issued += 1
        except Refused as exc:
            if record is not None:
                record(f"no signal to {target.rsplit('.', 1)[-1]}: {exc}")
    return issued


FLAG_VECTOR = "reconsider"  # the saved vector C sends with a flag: "stop and check what you are writing"


def nudge(session: Any, issuer: str, targets, record: Callable[[str], None] | None = None,
          behaviour: str = FLAG_VECTOR) -> int:
    """C's flag carried by activation as well as attention: one bounded nudge with the saved vector
    for ``behaviour`` to each generating hand. Activation is not shared otherwise; this is the one
    goal it serves. A refusal (no vector for this model, no route, hand gone) is recorded."""
    from ..shared_mind.steering import Refused
    if getattr(session, "steering", None) is None:
        return 0
    sent = 0
    for target in targets:
        if target == issuer:
            continue
        try:
            session.steer(issuer, target, behaviour, strength="nudge", multiplier=1.0)
            sent += 1
        except Refused as exc:
            if record is not None:
                record(f"no nudge to {target.rsplit('.', 1)[-1]}: {exc}")
    return sent
