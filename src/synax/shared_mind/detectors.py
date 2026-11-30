"""Noticing, in a lobe's own states, that it is writing something others must see.

A detector per kind (discovery, contradiction, requirement) is a direction in
the states of one layer, calibrated on the same model
(training/calibrate_detectors.py). While a hand writes, the mean projection of
its last ``window`` words is compared with that detector's threshold. Above it,
those words are marked for the hands it may direct (signals.Signals): their
attention is drawn to the span and their gate opens, and nobody writes a
message. The writer is not asked and does not know.

A mark made here is released once its target has looked and kept it for
``hold`` of its own steps; one nobody looks at stays, and the engine's own
neglect report carries it to C. A detector is only as good as its calibration:
the file records its held-out recall and false alarms.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .peer_reader import KINDS
from .sharing_policy import can_direct
from .signals import Refused

WATCHED = ("contradiction", "requirement", "discovery")  # most urgent first
# who is told first when there are more permitted targets than places
PRIORITY = ("L", "R", "B", "r", "V", "C")


@dataclass
class Detection:
    kind: str
    writer: str
    start: int
    end: int
    score: float
    targets: tuple          # hands whose attention was drawn
    refused: tuple = ()     # (hand, reason)


class Detectors:
    def __init__(self, session, spec: dict, *, max_targets: int = 3, hold: int = 24, cooldown: int | None = None):
        self.session = session
        self.layer, self.window = int(spec["layer"]), int(spec["window"])
        self.kinds = tuple(k for k in WATCHED if k in spec["kinds"])
        unknown = set(spec["kinds"]) - set(KINDS)
        if unknown or not self.kinds:
            raise ValueError(f"detectors for unknown or no kinds: {sorted(unknown)}")
        self.directions = torch.stack([spec["kinds"][k]["direction"].float() for k in self.kinds])
        self.thresholds = [float(spec["kinds"][k]["threshold"]) for k in self.kinds]
        self.meta = dict(spec.get("meta", {}))
        self.max_targets, self.hold = max_targets, hold
        self.cooldown = 2 * self.window if cooldown is None else cooldown
        self.recent: dict[str, list] = {}       # writer -> its last words' scores [kinds]
        self.quiet: dict[tuple, int] = {}       # (writer, kind) -> steps before it may fire again
        self.mine: dict[int, int | None] = {}   # directive id -> target steps when first seen attended
        self.log: list[Detection] = []

    def forget(self, name: str) -> None:
        self.recent.pop(name, None)
        for key in [k for k in self.quiet if k[0] == name]:
            del self.quiet[key]

    def after_step(self, hands: list[int], names: list[str], states: torch.Tensor) -> list[Detection]:
        """states: [rows, hidden], this step's own states at self.layer (LiveBridge keeps them)."""
        st, signals = self.session._st, self.session.signals
        self._release(signals)
        x = F.normalize(states.float(), dim=-1)
        scores = (x @ self.directions.to(x.device).T).cpu()
        found = []
        for row, (h, name) in enumerate(zip(hands, names)):
            if h in st.unseen:
                continue
            prompt = st.prompt_len.get(h, 0)
            end = st.length[f"hand{h}"]
            if end <= prompt:
                continue
            recent = self.recent.setdefault(name, [])
            recent.append(scores[row])
            del recent[:-self.window]
            for k, kind in enumerate(self.kinds):
                left = self.quiet.get((name, kind), 0)
                if left:
                    self.quiet[(name, kind)] = left - 1
                    continue
                if len(recent) < self.window:
                    continue
                score = float(torch.stack(recent)[:, k].mean())
                if score <= self.thresholds[k]:
                    continue
                start = max(prompt, end - min(self.window, st.pin_cap))
                done = self._tell(signals, st, h, name, kind, start, end, score)
                if done is not None:
                    self.quiet[(name, kind)] = self.cooldown
                    found.append(done)
        return found

    def _targets(self, st, h: int) -> list[str]:
        out = [(PRIORITY.index(st.lobes[o]), name, o) for name, o in self.session._name_to_hand.items()
               if o != h and o not in st.unseen and st.lobes[o] in PRIORITY
               and can_direct(st.tasks[h], st.lobes[h], st.tasks[o], st.lobes[o])]
        return [(name, o) for _, name, o in sorted(out)]

    def _tell(self, signals, st, h, name, kind, start, end, score):
        targets = self._targets(st, h)
        if not targets:
            return None
        told, refused = [], []
        for target, o in targets:
            if len(told) >= self.max_targets:
                break
            if any(d.source == name and d.target == target and d.kind == kind and d.id in self.mine
                   for d in signals.open.values()):
                continue  # already looking at an earlier span of the same kind
            # keep slots free for the marks lobes and C make themselves
            if len(self.mine) >= max(st.n_pins // 2, 1):
                refused.append((target, "automatic marks hold their half of the slots"))
                continue
            try:
                d = signals.direct(h, o, h, start, end, kind)
            except Refused as e:
                refused.append((target, str(e)))
                continue
            self.mine[d.id] = None
            told.append(target)
        if not told and not refused:
            return None
        found = Detection(kind, name, start, end, score, tuple(told), tuple(refused))
        self.log.append(found)
        del self.log[:-256]
        return found

    def _release(self, signals) -> None:
        for i in list(self.mine):
            d = signals.open.get(i)
            if d is None:
                del self.mine[i]
                continue
            if d.status not in ("attended", "acknowledged"):
                continue
            if self.mine[i] is None:
                self.mine[i] = d.steps
            elif d.steps - self.mine[i] >= self.hold:
                signals.release(i, "automatic mark: looked at and held")
                del self.mine[i]
