"""C's judgement of how the mind spread its work, kept as evidence.

C scores each allocation decision where it is made: L on the B lanes it opened
(nothing essential left without its own lane, nothing split for no reason), each
B lane on the big Rs it engaged, and each big R on the small r workers it
started (nothing independent left waiting, no worker that adds nothing). The
score is for the benefit, never for the number of lanes. Beside each judgement sits what the runtime itself measured.

This only records. No weights are changed anywhere. The learning proposal
(docs/architecture/source/04-piar-proposal.md) requires a frozen baseline,
held-out validation and rollback before any permanent update.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import deque
from typing import Any

log = logging.getLogger(__name__)

_REPLY = (
    " Judge the benefit, not the amount: more lanes or workers are worth nothing unless they made the "
    "result more complete or sooner. Needing no split can be the right choice and then scores high. "
    "Reply with one JSON object only: {\"score\": 0.0 to 1.0, \"why\": \"one or two sentences\"}."
)
L_SCORE_TASK = (
    "You are the verifier. Score how well L spread the thinking for this request across B lanes. Penalise an "
    "essential dimension with substantial context of its own that got no lane, lanes that repeated each other "
    "or added nothing, and anything essential that was neglected." + _REPLY
)
B_SCORE_TASK = (
    "You are the verifier. Score how well this B lane used execution for its responsibility: the big Rs it "
    "engaged. One is often right. Penalise needed work that was never assigned, separate operations crowded "
    "into one big R when distributing them would have helped, big Rs that duplicated each other, and "
    "assignments too thin to act on." + _REPLY
)
R_SCORE_TASK = (
    "You are the verifier. Score how well this big R spread its task across small r workers. Penalise parts "
    "that could have run at the same time but ran one after another or were left waiting, workers that "
    "duplicated each other or added nothing, and any loss of correctness for the sake of speed. Waiting forced "
    "by a real dependency, or by a shortage of hand slots, is not its fault." + _REPLY
)


def parse_score(text: str) -> tuple[float | None, str]:
    """(score, why) from C's reply; (None, "") when it gave no usable score."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            data, _ = decoder.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("score"), (int, float)) \
                and not isinstance(data.get("score"), bool) and 0 <= data["score"] <= 1:
            return float(data["score"]), str(data.get("why") or "").strip()
    return None, ""


class ScoreLog:
    """Every judgement, with the evidence it was made on: in memory, and one
    JSON line each in ``path`` when given (it holds conversation content, so it
    belongs on the same private storage as the persona's memory)."""

    def __init__(self, path: str | None = None, keep: int = 500) -> None:
        self.path = path
        self._rows: deque = deque(maxlen=keep)

    def add(self, **row: Any) -> dict:
        row = {"at": time.time(), **row}
        self._rows.append(row)
        if self.path:
            try:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            except OSError as exc:
                log.warning("could not write the spawn score log: %s", exc)
        return row

    def rows(self, persona_id: Any = None) -> list[dict]:
        return [r for r in self._rows if persona_id is None or r.get("persona_id") == persona_id]
