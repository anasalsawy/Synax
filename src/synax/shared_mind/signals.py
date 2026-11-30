"""Directed attention, persistent signals, acknowledgment and coverage.

Everything here stays in the attention channel: a directive points one hand's
attention at tokens another hand wrote. No text is produced and nothing is added
to the target's states.

  direct()     an authorised hand (sharing_policy.can_direct) marks a span the
               target may already read. The target's scores for those tokens get
               a bias; with a trained peer reader also that kind's learned key.
  retention    the span is copied into a reserved slot when it is marked, so it
               stays readable after its sender finishes or history evicts it,
               until the signal is resolved. No free slot: the directive is
               refused, never dropped silently.
  retry        a target that has not looked after ``retry_after`` of its own
               steps gets a stronger bias; after ``max_attempts`` the signal is
               reported as neglected (C reads that report) and stays active.
  carry-over   a target that finishes first leaves the signal waiting for the
               next hand of the same lobe and lane, also across turns. Only
               when every slot is taken may a signal of a persona with nobody
               live be dropped, and it is recorded as dropped.
  coverage     how much attention each hand has given each sender, and how many
               of that sender's tokens appeared since it last looked.

What the states mean:
  pending       marked, not yet looked at
  attended      the target put at least ``attended_mass`` of its attention on
                the span. This is mechanical -- the bias itself pushes it up --
                and says nothing about understanding.
  neglected     not attended after every retry
  acknowledged  a trained probe or the issuer said the target processed it
  resolved      closed by its issuer or by C
Understanding is never set here; only evaluation measures it.

Attention is measured at ``probe_layers`` (by default four spread through the
model), as the mean over heads of the newest token's probabilities.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import torch

from .peer_reader import KINDS
from .sharing_policy import C, can_attend, can_direct

OPEN = ("pending", "attended", "neglected", "acknowledged")


class Refused(ValueError):
    """A directive the rules or the capacity do not allow."""


@dataclass
class Directive:
    id: int
    persona: object
    issuer: str
    issuer_lobe: str
    target: str | None              # live hand name; None while waiting for the next such hand
    target_lobe: str
    target_task: tuple
    source: str
    source_lobe: str
    source_task: tuple
    source_hand: int | None         # None once the sender is gone: read from the retained copy
    start: int
    end: int
    kind: str
    pin: int
    beta: float
    status: str = "pending"
    attempts: int = 0
    waited: int = 0
    steps: int = 0
    mass: float = 0.0               # largest attention share seen on the span
    events: list = field(default_factory=list)


class Signals:
    def __init__(self, st, *, probe_layers=None, max_marks: int = 8, attended_mass: float = 0.05,
                 retry_after: int = 4, max_attempts: int = 3, beta: float = 1.0, beta_max: float = 4.0,
                 cover_mass: float = 0.02):
        self.st = st
        layers = [a.layer_idx for a in st.layers]
        if probe_layers is None:
            probe_layers = sorted({layers[int(f * (len(layers) - 1))] for f in (0.25, 0.5, 0.75, 1.0)})
        self.probe = {li: i for i, li in enumerate(probe_layers)}
        self.M, self.attended_mass, self.cover_mass = max_marks, attended_mass, cover_mass
        self.retry_after, self.max_attempts = retry_after, max_attempts
        self.beta0, self.beta_max = beta, beta_max
        self.sources = [f"hand{h}" for h in range(st.n)] + [f"pin{i}" for i in range(st.n_pins)]
        self.R = len(self.sources)
        self.open: dict[int, Directive] = {}
        self.closed: list[Directive] = []
        self.free_pins = list(range(st.n_pins))
        self.names: dict[int, str] = {}     # hand -> name
        self.cover: dict = {}               # (target hand, source hand) -> record
        self._ids = itertools.count(1)
        self._bufs: dict = {}
        self.sel = self.obs = None          # this step's selection and result buffers

    # ---- issuing ----------------------------------------------------------------
    def direct(self, issuer: int, target: int, source: int, start: int, end: int, kind: str,
               *, beta: float | None = None) -> Directive:
        """``issuer`` draws ``target``'s attention to tokens [start, end) of ``source``'s region."""
        st = self.st
        for h in (issuer, target, source):
            if h not in self.names:
                raise Refused("not a live hand")
        if kind not in KINDS:
            raise Refused(f"unknown kind {kind!r}")
        it, il = st.tasks[issuer], st.lobes[issuer]
        tt, tl = st.tasks[target], st.lobes[target]
        so_t, so_l = st.tasks[source], st.lobes[source]
        if not can_direct(it, il, tt, tl):
            raise Refused(f"{il} may not direct {tl}")
        if source in st.unseen or target in st.unseen:
            raise Refused("a hidden hand takes no part in directed attention")
        if source == target:
            raise Refused("a hand's own words are already its context")
        if not can_attend(tt, tl, so_t, so_l):
            raise Refused("the target may not read that sender")
        if source != issuer and not can_attend(it, il, so_t, so_l):
            raise Refused("the issuer may not read that sender")
        length = st.length[f"hand{source}"]
        private = st.prompt_len.get(source, 0)
        if not private <= start < end <= length:
            raise Refused(f"only words the sender wrote can be marked: tokens {private} to {length}")
        if end - start > st.pin_cap:
            raise Refused(f"a marked span holds at most {st.pin_cap} tokens")
        if sum(d.target == self.names[target] for d in self.open.values()) >= self.M:
            raise Refused("the target already holds the most signals it can")
        if not self.free_pins:
            # only a signal of a persona with nobody live may make room, and it is recorded
            idle = [d for d in self.open.values() if not self._live(d.persona)]
            if idle:
                self._close(min(idle, key=lambda d: d.id), "dropped", "capacity: its persona has no live hand")
        if not self.free_pins:
            raise Refused("every retention slot holds an unresolved signal")
        pin = self.free_pins.pop(0)
        st.copy_to_pin(source, start, end, pin)
        d = Directive(next(self._ids), st.tasks[target][0], self.names[issuer], il, self.names[target], tl, tt,
                      self.names[source], so_l, so_t, source, start, end, kind, pin,
                      self.beta0 if beta is None else min(float(beta), self.beta_max))
        d.events.append("issued")
        self.open[d.id] = d
        return d

    def resolve(self, directive: int, by: int, reason: str = "resolved") -> Directive:
        """Only the issuer or C closes a signal."""
        d = self.open.get(directive)
        if d is None:
            raise Refused("no such open signal")
        if by not in self.names or self.st.tasks[by][0] != d.persona or (
                self.names[by] != d.issuer and self.st.lobes[by] != C):
            raise Refused("only the issuer or C resolves a signal")
        return self._close(d, "resolved", reason)

    def release(self, directive: int, reason: str) -> Directive:
        """The engine ends a mark it made itself (shared_mind/detectors)."""
        return self._close(self.open[directive], "resolved", reason)

    def acknowledge(self, directive: int, evidence: str) -> None:
        """Record that something other than attention weight says the target processed it."""
        d = self.open[directive]
        d.status = "acknowledged"
        d.events.append(f"acknowledged: {evidence}")

    def _close(self, d: Directive, status: str, reason: str) -> Directive:
        d.status = status
        d.events.append(reason)
        del self.open[d.id]
        self.closed.append(d)
        del self.closed[:-256]
        self.st.length[f"pin{d.pin}"] = 0
        self.free_pins.append(d.pin)
        return d

    # ---- hands coming and going -------------------------------------------------
    def on_claim(self, h: int, name: str) -> None:
        st = self.st
        self.names[h] = name
        for d in self.open.values():
            if d.target is None and d.target_lobe == st.lobes[h] and d.target_task == st.tasks[h] \
                    and can_attend(st.tasks[h], st.lobes[h], d.source_task, d.source_lobe):
                d.target, d.waited = name, 0
                d.events.append(f"carried to the next {d.target_lobe}")

    def on_remove(self, h: int) -> None:
        name = self.names.pop(h, None)
        if name is None:
            return
        persona = self.st.tasks[h][0] if isinstance(self.st.tasks[h], tuple) else None
        for d in self.open.values():
            if d.source_hand == h:
                d.source_hand = None
                d.events.append("sender finished: retained copy")
            if d.target == name and d.persona == persona:
                d.target = None
                d.events.append("target finished unresolved: waiting")
        self.cover = {k: v for k, v in self.cover.items() if h not in k}

    def _live(self, persona) -> bool:
        return any(isinstance(self.st.tasks[h], tuple) and self.st.tasks[h][0] == persona for h in self.names)

    def drop_persona(self, persona) -> None:
        """The persona is gone for good: close its signals and free their slots."""
        for d in [d for d in self.open.values() if d.persona == persona]:
            self._close(d, "dropped", "the persona ended")

    # ---- the planner's questions ------------------------------------------------
    def _targeting(self, h: int) -> list[Directive]:
        name = self.names.get(h)
        persona = self.st.tasks[h][0] if isinstance(self.st.tasks[h], tuple) else None
        return [d for d in self.open.values() if d.target == name and d.persona == persona]

    def pins_for(self, h: int) -> list[str]:
        """Retained copies hand h reads: those whose sender is no longer live."""
        return [f"pin{d.pin}" for d in self._targeting(h) if d.source_hand is None]

    def marks(self, h: int) -> list[tuple]:
        """[(slot, region, first, last, bias, kind index, directive)] for hand h."""
        out = []
        for slot, d in enumerate(self._targeting(h)[:self.M]):
            if d.source_hand is None:
                region, a, b = f"pin{d.pin}", 0, d.end - d.start
            else:
                region, a, b = f"hand{d.source_hand}", d.start, d.end
            out.append((slot, region, a, b, d.beta, KINDS.index(d.kind), d))
        return out

    # ---- measurement ------------------------------------------------------------
    def buffers(self, B: int, L: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Fixed per (batch, width): selection [B, sources + marks, L], result [probes, B, sources + marks]."""
        key = (B, L, str(device))
        if key not in self._bufs:
            if len(self._bufs) > 64:  # keep the fixed widths a captured graph reads
                fixed = (self.st.total, self.st.peer_block[1])
                self._bufs = {k: v for k, v in self._bufs.items() if k[0] == "fused" or k[1] in fixed}
            self._bufs[key] = (torch.zeros(B, self.R + self.M, L, device=device),
                               torch.zeros(len(self.probe), B, self.R + self.M, device=device))
        return self._bufs[key]

    def select(self, hands: list[int], rows: list[dict], L: int, device) -> None:
        """Per row: rows[b] = {region: (first column, first token, tokens)} of what it can read
        in the measured softmax (the whole view, or the peers when a reader reads them)."""
        sel = torch.zeros(len(hands), self.R + self.M, L)
        for b, h in enumerate(hands):
            seen = rows[b]
            for i, name in enumerate(self.sources):
                if name in seen and name != f"hand{h}":  # coverage is of peers, never of oneself
                    col, _, n = seen[name]
                    sel[b, i, col:col + n] = 1
            for slot, region, a, z, *_ in self.marks(h):
                if region in seen:
                    col, first, n = seen[region]
                    lo, hi = max(a, first), min(z, first + n)
                    if lo < hi:
                        sel[b, self.R + slot, col + lo - first:col + hi - first] = 1
        buf, obs = self.buffers(len(hands), L, device)
        buf.copy_(sel, non_blocking=True)
        obs.zero_()
        self.sel, self.obs = buf, obs

    def observe(self, layer: int, p: torch.Tensor) -> None:
        """p: [B, L], the newest token's attention averaged over heads. Fixed-buffer ops only."""
        i = self.probe.get(layer)
        if i is not None and self.sel is not None:
            self.obs[i].copy_(torch.einsum("bsl,bl->bs", self.sel, p.float()))

    def select_fused(self, B: int, device) -> None:
        """This step's result buffer when the segment kernel measures attention itself."""
        key = ("fused", B, str(device))
        if key not in self._bufs:
            self._bufs[key] = (None, torch.zeros(len(self.probe), B, self.R + self.M, device=device))
        self.sel, self.obs = self._bufs[key]
        self.obs.zero_()
        self.sel = self.obs

    def observe_fused(self, layer: int, region: torch.Tensor, span: torch.Tensor, cover: torch.Tensor) -> None:
        """region [B, regions] and span [B, regions, slots]: attention per region and marked span."""
        i = self.probe.get(layer)
        if i is not None and self.obs is not None:
            seen = torch.einsum("br,brs->bs", region.float(), cover)
            self.obs[i].copy_(torch.cat([seen, span.float().sum(1)[:, :self.M]], 1))

    def after_step(self, hands: list[int]) -> None:
        """Turn the step's measurements into coverage and signal states."""
        if self.obs is None:
            return
        seen = self.obs.mean(0).cpu()
        st = self.st
        for b, h in enumerate(hands):
            for source in range(st.n):
                if source == h or source not in self.names or st.tasks[source] is None:
                    continue
                if not can_attend(st.tasks[h], st.lobes[h], st.tasks[source], st.lobes[source]) \
                        or source in st.unseen:
                    continue
                mass = float(seen[b, source])
                c = self.cover.setdefault((h, source), {"steps": 0, "total": 0.0, "last": 0.0,
                                                        "looked_at": st.prompt_len.get(source, 0), "since": 0})
                c["steps"] += 1
                c["total"] += mass
                c["last"] = mass
                if mass >= self.cover_mass:
                    # a sender in this same step wrote one token the receiver could not yet read
                    c["looked_at"], c["since"] = st.length[f"hand{source}"] - (source in hands), 0
                else:
                    c["since"] += 1
            for slot, *_, d in self.marks(h):
                mass = float(seen[b, self.R + slot])
                d.steps += 1
                d.mass = max(d.mass, mass)
                if d.status in ("attended", "acknowledged"):
                    continue
                if mass >= self.attended_mass:
                    d.status = "attended"
                    d.events.append(f"attended ({mass:.3f} of attention)")
                    continue
                d.waited += 1
                if d.waited >= self.retry_after and d.status != "neglected":
                    d.waited = 0
                    if d.attempts < self.max_attempts:
                        d.attempts += 1
                        d.beta = min(d.beta * 2, self.beta_max)
                        d.events.append(f"retry {d.attempts}: bias {d.beta}")
                    else:
                        d.status = "neglected"
                        d.beta = self.beta_max
                        d.events.append("neglected")
        self.obs = None

    # ---- reports ------------------------------------------------------------------
    def unresolved(self, persona) -> list[Directive]:
        return [d for d in self.open.values() if d.persona == persona]

    def neglected(self, persona) -> list[Directive]:
        return [d for d in self.unresolved(persona) if d.status == "neglected"]

    def coverage(self, persona) -> list[dict]:
        """One record per (receiver, sender) of the persona, from measured attention."""
        st, out = self.st, []
        for (h, source), c in self.cover.items():
            if st.tasks[h] is None or st.tasks[h][0] != persona:
                continue
            out.append({"receiver": self.names[h], "sender": self.names[source], "steps": c["steps"],
                        "mean": c["total"] / c["steps"], "last": c["last"],
                        "unread": max(st.length[f"hand{source}"] - c["looked_at"], 0),
                        "steps_since": c["since"]})
        return out
