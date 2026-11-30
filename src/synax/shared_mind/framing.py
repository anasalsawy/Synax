"""Peers' thoughts as finished, labelled pieces.

Each receiving lobe has a way of reading its peers:

  finished  a peer's words up to its last finished sentence or line (or, without one,
            every CHUNK words), under a short label saying whose they are
  live      every word as it is written, no label (what the engine did before)

Every lobe reads finished pieces unless it is named as live: measured on a small
model, live reading damaged the reader's own answers and finished labelled pieces
mostly did not. A directed signal shows its words at once either way. Nothing
waits: a reader reads whatever is finished at the moment it steps.

A label says which lobe, and for a lane what it is working on, so lanes sharing a
task can tell each other's parts apart. It is read by the model alone, and kept
for the next hand with the same label.
"""
from __future__ import annotations

NOTE = ("\n\n[What other parts of you are thinking right now. Use what helps your own task; "
        "it is not addressed to you and not yours to continue.]")
LABEL = "\n[{who} is thinking] "
END = "\n[End of the others' thoughts.]\n\n"
WHO = {"L": "L, who speaks", "B": "B", "R": "R", "r": "an r worker", "C": "C, the verifier", "V": "V"}
CHUNK = 48
LIVE_LOBES: tuple = ()
_CLOSERS = " \t\"')]*_`"


def ends_piece(text: str) -> bool:
    """Does a word with this text finish a sentence or a line?"""
    if "\n" in text:
        return True
    t = text.rstrip(_CLOSERS)
    return bool(t) and t[-1] in ".!?;。！？"


class Framing:
    def __init__(self, tokenizer, *, live=LIVE_LOBES, chunk: int = CHUNK):
        if chunk < 1:
            raise ValueError("a piece is at least one word")
        self.tok, self.live, self.chunk = tokenizer, frozenset(live), chunk
        self._ends: dict[int, bool] = {}

    def ids(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def ends(self, token: int) -> bool:
        known = self._ends.get(token)
        if known is None:
            known = self._ends[token] = ends_piece(self.tok.decode([token]))
        return known

    def finished(self, published: int, start: int, tokens: list[int]) -> int:
        """How much of a region peers may read after ``tokens`` were written at ``start``."""
        for i, t in enumerate(tokens, start + 1):
            if self.ends(t) or i - published >= self.chunk:
                published = i
        return published

    def label(self, lobe, hand: str = "") -> str:
        """The default label of a hand: its lobe, told apart from others of the same lobe."""
        parts = hand.split(".")
        number = "".join(c for c in parts[-1] if c.isdigit())
        who = WHO.get(lobe, "another part")
        if lobe == "B" and number:
            who = f"B lane {number}"
        elif lobe == "r" and number:
            who = f"r worker {number}"
        elif lobe == "R" and len(parts) >= 2:
            who = f"R of {parts[-2]}"
        return who

    def label_ids(self, who: str, cap: int) -> list[int]:
        """The words of one label, with ``who`` shortened until it fits ``cap``."""
        who = " ".join(who.split())
        ids = self.ids(LABEL.format(who=who))
        while len(ids) > cap and who:
            who = who[:max(len(who) * cap // len(ids) - 1, 0)].rstrip()
            ids = self.ids(LABEL.format(who=who))
        return ids
