"""C's graduated corrective authority over a live session.

  0  observe              neglected and unresolved signals, per-sender coverage,
                          direction readings, interventions in force
  1  directed attention   signals.direct
  2  activation nudge     steering, bound "nudge"
  3  strong steering      steering, bound "strong" (C only)
  4  controlled override  one component set to a validated value; refused unless
                          a validation for this model records it (C only)
  5  verification         brains/verification: the reply carries the result of a
                          check that really ran. Not an activation change.

Levels 1 to 4 act through the engine, which enforces the routes and bounds; this
class adds that the caller is a live C hand, and keeps the record. C receives
nothing: no route leads to it.

``automatic`` is a runtime rule, off unless asked for: a signal that stays
neglected earns a nudge toward what it was about -- in C's name where a C hand is
live, otherwise in its issuer's if that route exists -- and, if still neglected
when the nudge has ended, one strong intervention by C. It is a rule on measured
attention, not C's judgement.
"""
from __future__ import annotations

import time

from .sharing_policy import C, can_inject
from .signals import Refused as SignalRefused
from .steering import Refused as SteerRefused

LEVELS = ("observe", "directed attention", "nudge", "strong steering", "validated override",
          "verification enforcement")
# what a neglected signal of each kind is nudged toward
RECOVERY = {"assign": "objective", "contradiction": "contradiction", "requirement": "requirement",
            "discovery": "reconsider"}


class Refused(ValueError):
    """Not C, or the level is not available."""


class Authority:
    def __init__(self, session):
        self.session = session
        self.log: list[dict] = []
        self._auto: dict[int, tuple] = {}   # signal id -> (level given, intervention id)

    def _c(self, name: str) -> int:
        h = self.session._name_to_hand.get(name)
        st = self.session._st
        if h is None or st.lobes[h] != C:
            raise Refused("only a live C hand holds this authority")
        return h

    def _record(self, level: int, issuer: str, target: str | None, detail: str, auto: bool = False) -> None:
        self.log.append({"level": level, "name": LEVELS[level], "issuer": issuer, "target": target,
                         "detail": detail, "automatic": auto, "at": time.time()})
        del self.log[:-512]

    # ---- level 0 -------------------------------------------------------------------
    def observe(self, c: str) -> dict:
        """What C can see about the persona's communication, as measured."""
        with self.session._lock:
            h = self._c(c)
            st = self.session._st
            persona = st.tasks[h][0] if isinstance(st.tasks[h], tuple) else None
            out: dict = {"neglected": [], "unresolved": [], "coverage": [], "readings": {}, "interventions": []}
            signals, steering = self.session.signals, self.session.steering
            if signals is not None:
                out["unresolved"] = signals.unresolved(persona)
                out["neglected"] = signals.neglected(persona)
                out["coverage"] = signals.coverage(persona)
            if steering is not None:
                mine = [n for n, x in self.session._name_to_hand.items()
                        if isinstance(st.tasks[x], tuple) and st.tasks[x][0] == persona and x not in st.unseen]
                out["readings"] = {n: steering.readings(n) for n in mine}
                out["interventions"] = [i for i in steering.active.values() if i.target in mine]
            self._record(0, c, None, f"{len(out['neglected'])} neglected, {len(out['unresolved'])} unresolved")
            return out

    # ---- levels 1 to 4 -------------------------------------------------------------
    def direct(self, c: str, target: str, source: str, start: int, end: int, kind: str = "contradiction", **kw):
        with self.session._lock:
            self._c(c)
            d = self.session.direct(c, target, source, start, end, kind, **kw)
            self._record(1, c, target, f"{kind}: {source}[{start}:{end}]")
            return d

    def _steer(self, level: int, c: str, target: str, behaviour, **kw):
        with self.session._lock:
            self._c(c)
            i = self.session.steer(c, target, behaviour, **kw)
            self._record(level, c, target, f"{i.method} {behaviour} x{i.multiplier} for {i.steps} steps")
            return i

    def nudge(self, c: str, target: str, behaviour: str | None, *, method: str = "add", **kw):
        return self._steer(2, c, target, behaviour, method=method, strength="nudge", **kw)

    def strong(self, c: str, target: str, behaviour: str | None, *, method: str = "add",
               multiplier: float = 2.0, **kw):
        return self._steer(3, c, target, behaviour, method=method, strength="strong", multiplier=multiplier, **kw)

    def override(self, c: str, target: str, behaviour: str, *, multiplier: float, **kw):
        return self._steer(4, c, target, behaviour, method="clamp", strength="override",
                           multiplier=multiplier, **kw)

    # ---- the automatic rule ----------------------------------------------------------
    def automatic(self) -> None:
        """After a step (the session holds its lock)."""
        session = self.session
        signals, steering, st = session.signals, session.steering, session._st
        if signals is None or steering is None:
            return
        self._auto = {k: v for k, v in self._auto.items() if k in signals.open}
        live = session._name_to_hand
        for d in list(signals.open.values()):
            if d.status != "neglected" or d.target not in live:
                continue
            level, given = self._auto.get(d.id, (1, None))
            if level >= 3 or (given is not None and given in steering.active):
                continue
            behaviour = RECOVERY[d.kind]
            if behaviour not in steering.layer:
                continue
            target = live[d.target]
            c = next((n for n, h in live.items() if st.lobes[h] == C and h not in st.unseen
                      and can_inject(st.tasks[h], C, st.tasks[target], st.lobes[target])), None)
            next_level = level + 1
            issuer = c or (d.issuer if next_level == 2 else None)
            if issuer is None or issuer not in live:
                continue
            try:
                i = session.steer(issuer, d.target, behaviour,
                                  strength="nudge" if next_level == 2 else "strong",
                                  multiplier=1.0 if next_level == 2 else 2.0)
            except (SteerRefused, SignalRefused):
                continue
            self._auto[d.id] = (next_level, i.id)
            d.events.append(f"automatic {LEVELS[next_level]} by {issuer}: {behaviour}")
            self._record(next_level, issuer, d.target, f"neglected {d.kind}: {behaviour}", auto=True)
