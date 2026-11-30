"""Activation steering on demand: bounded, sparse, and only along permitted routes.

Methods
  add      Contrastive Activation Addition (Rimsky et al., ACL 2024; reference
           code nrimsky/CAA, MIT): a behaviour's vector is the mean difference of
           the residual stream between answers that show it and answers that do
           not, read at the answer token; vectors are brought to one common norm
           per layer and added, times a multiplier, to a decoder layer's output.
  scale    Activation scaling (Stoehr et al., Findings of EMNLP 2024): a scalar
           strengthens or weakens what the state already holds along a
           direction. The paper learns scalars on whole activation vectors; this
           applies one to the state's component along the behaviour direction.
  clamp    set that component to a value. Used only by authority level 4, which
           refuses it without a recorded validation.
  derived  taken live from a sender: how its recent state differs from its own
           earlier state, read in the behaviour directions (or whole), bounded
           the same way. Needs the sender-to-target activation route.

Bounds, enforced here whatever the caller asks: the multiplier and the change's
size relative to the state's own size are capped per authority level; every
intervention ends after a number of the target's steps, or with its hand.

Who may steer whom is sharing_policy.can_inject, nothing else: C steers L, B, R,
r and V and receives nothing; L steers B; B steers B; R steers R and its own
workers; workers their lane. Strong steering and the override are C's alone (the
graduated authority is C's); other routes carry nudges. Without a request
nothing is added anywhere.

The override level runs only what a validation file records for this model: the
behaviour, layer and multiplier, with the evidence. None ships, so it is refused.

Only decode steps are steered (the words a hand writes), never its prompt.
Vectors are specific to one model: training/extract_steering.py writes them.
"""
from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, field

import torch

from ..brains.model import _hf_layer_modules
from .sharing_policy import C, can_inject

# The behaviours the directions are extracted for.
BEHAVIOURS = ("reconsider", "contradiction", "confidence", "requirement", "objective", "verify", "alternatives")


@dataclass(frozen=True)
class Bound:
    multiplier: float   # largest |multiplier| (add, derived) or |factor - 1| (scale)
    ratio: float        # largest ||change|| / ||state||
    steps: int          # longest duration, in the target's own decode steps


# Starting limits, not measured optima: they cap what a request can do.
BOUNDS = {"nudge": Bound(1.0, 0.05, 16), "strong": Bound(3.0, 0.15, 48), "override": Bound(3.0, 0.15, 16)}


class Refused(ValueError):
    """An intervention the rules or the bounds do not allow."""


@dataclass
class Intervention:
    id: int
    method: str                 # add | scale | clamp | derived
    strength: str               # nudge | strong | override
    issuer_task: tuple
    issuer_lobe: str
    target: str
    behaviour: str | None
    layer: int
    multiplier: float
    steps: int
    sender: str | None = None   # derived: whose state it follows
    mode: str = "basis"         # derived: "basis" (behaviour directions) or "raw"
    every: int = 1              # sparse: act on every k-th step of the target
    used: int = 0
    seen: int = 0
    applied: list = field(default_factory=list)   # ||change|| / ||state|| per step it acted


def load_vectors(source) -> dict:
    """{"vectors": {behaviour: {layer: [H]}}, "layer": {behaviour: layer}, "meta": {...}}"""
    if isinstance(source, (str, os.PathLike)):
        source = torch.load(source, map_location="cpu", weights_only=True)
    vectors = {b: {int(li): v.float() for li, v in layers.items()} for b, layers in source["vectors"].items()}
    layer = {b: int(li) for b, li in source["layer"].items()}
    for b, li in layer.items():
        if li not in vectors.get(b, {}):
            raise ValueError(f"no vector for {b} at its layer {li}")
        if not torch.isfinite(vectors[b][li]).all() or float(vectors[b][li].norm()) == 0:
            raise ValueError(f"the {b} vector is empty or not finite")
    return {"vectors": vectors, "layer": layer, "meta": dict(source.get("meta", {}))}


def load_validated(source, model) -> set:
    """{"model": name, "interventions": [{"behaviour", "layer", "multiplier",
    "evidence"}]} as a set the override level is checked against. A file for
    another model, or an entry without evidence, stops the start."""
    if source is None:
        return set()
    if isinstance(source, (str, os.PathLike)):
        with open(source) as f:
            source = json.load(f)
    if model is None or source.get("model") != model:
        raise ValueError("the validation file is not for the model these vectors came from")
    out = set()
    for e in source.get("interventions", []):
        if not str(e.get("evidence", "")).strip():
            raise ValueError("a validated intervention must name its evidence")
        out.add((e["behaviour"], int(e["layer"]), float(e["multiplier"])))
    return out


class Steering:
    """Hooks on the layers the vectors use, installed before any graph capture.
    Per batch size, fixed buffers: what each row adds, scales or clamps."""

    def __init__(self, session, model, source, *, validated=None, fast: float = 0.5, slow: float = 0.05):
        self.session = session
        loaded = load_vectors(source)
        self.vectors, self.layer, self.meta = loaded["vectors"], loaded["layer"], loaded["meta"]
        modules = _hf_layer_modules(model)
        cfg = getattr(model.config, "text_config", None) or model.config
        self.hidden = int(cfg.hidden_size)
        bad = [b for b, li in self.layer.items()
               if li >= len(modules) or self.vectors[b][li].numel() != self.hidden]
        if bad:
            raise ValueError(f"steering vectors do not fit this model: {bad}")
        self.layers = tuple(sorted(set(self.layer.values())))
        self.device = next(model.parameters()).device
        self.validated = load_validated(validated, self.meta.get("model"))
        self.vectors = {b: {li: v.to(self.device) for li, v in per.items()} for b, per in self.vectors.items()}
        self.fast, self.slow = fast, slow
        self.active: dict[int, Intervention] = {}
        self.log: list[Intervention] = []
        self.trace: dict = {}          # (hand name, layer) -> {"fast", "slow", "n"}: recent and earlier state
        self._bufs: dict[int, dict] = {}
        self.cur: dict | None = None
        self._rows: list = []
        self._ids = itertools.count(1)
        self.handles = [modules[i].register_forward_hook(self._make_hook(i)) for i in self.layers]

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    # ---- requests ---------------------------------------------------------------
    def request(self, issuer_task, issuer_lobe: str, target: str, behaviour: str | None, *,
                method: str = "add", strength: str = "nudge", multiplier: float = 1.0, steps: int | None = None,
                sender: str | None = None, mode: str = "basis", every: int = 1) -> Intervention:
        """One authorised intervention on the live hand ``target``. The caller
        holds the session lock (HogwildSession.steer)."""
        st = self.session._st
        names = self.session._name_to_hand
        if target not in names:
            raise Refused("not a live hand")
        h = names[target]
        task, lobe = st.tasks[h], st.lobes[h]
        if not can_inject(issuer_task, issuer_lobe, task, lobe):
            raise Refused(f"{issuer_lobe} may not steer {lobe}")
        if strength not in BOUNDS or method not in ("add", "scale", "clamp", "derived"):
            raise Refused("unknown method or strength")
        if (method == "clamp") != (strength == "override"):
            raise Refused("clamping is the override level, and the override level only clamps")
        bound = BOUNDS[strength]
        if strength != "nudge" and issuer_lobe != C:
            raise Refused("only C steers above a nudge")
        if method == "derived":
            if sender is None or sender not in names:
                raise Refused("derived steering needs a live sender")
            s = names[sender]
            if sender == target or s in st.unseen or h in st.unseen:
                raise Refused("no route from that sender")
            if not can_inject(st.tasks[s], st.lobes[s], task, lobe):
                raise Refused(f"{st.lobes[s]} may not steer {lobe}")
            if st.lobes[s] != issuer_lobe and issuer_lobe != C:
                raise Refused("only the sender or C asks for a sender-derived signal")
            if mode not in ("basis", "raw"):
                raise Refused("unknown derived mode")
            if behaviour is not None and behaviour not in self.layer:
                raise Refused(f"no vector for {behaviour!r}")
            layer = self.layer[behaviour] if behaviour else self.layers[len(self.layers) // 2]
        else:
            if behaviour not in self.layer:
                raise Refused(f"no vector for {behaviour!r}")
            layer = self.layer[behaviour]
        if method == "clamp" and (behaviour, layer, float(multiplier)) not in self.validated:
            raise Refused("no recorded validation for this override on this model")
        if h in st.unseen:
            raise Refused("a hidden hand is not steered")
        limit = abs(multiplier - 1) if method == "scale" else abs(multiplier)
        if method != "clamp" and limit > bound.multiplier + 1e-9:
            raise Refused(f"{strength} steering is limited to {bound.multiplier}")
        steps = bound.steps if steps is None else int(steps)
        if not 0 < steps <= bound.steps or every < 1:
            raise Refused(f"{strength} steering lasts 1 to {bound.steps} steps")
        i = Intervention(next(self._ids), method, strength, issuer_task, issuer_lobe, target, behaviour, layer,
                         float(multiplier), steps, sender, mode, int(every))
        self.active[i.id] = i
        self.log.append(i)
        del self.log[:-512]
        return i

    def readings(self, name: str) -> dict:
        """How far a hand's recent states moved along each behaviour direction
        (cosine, at the direction's own layer). An observation, not a detector:
        no threshold has been calibrated on any model."""
        out = {}
        for b, li in self.layer.items():
            rec = self.trace.get((name, li))
            if rec is None or rec["n"] < 2:
                continue
            delta = rec["fast"] - rec["slow"]
            if float(delta.norm()) > 0:
                out[b] = float(torch.cosine_similarity(delta, self.vectors[b][li], dim=0))
        return out

    def stop(self, intervention: int) -> None:
        self.active.pop(intervention, None)

    def forget(self, name: str) -> None:
        """The hand is gone: what targeted or followed it ends, and its states are dropped."""
        for i in list(self.active.values()):
            if name in (i.target, i.sender):
                del self.active[i.id]
        for key in [k for k in self.trace if k[0] == name]:
            del self.trace[key]

    # ---- per step ---------------------------------------------------------------
    def buffers(self, B: int) -> dict:
        if B not in self._bufs:
            dev, H = self.device, self.hidden
            self._bufs[B] = {li: {
                "add": torch.zeros(B, H, device=dev), "dir": torch.zeros(B, H, device=dev),
                "factor": torch.zeros(B, device=dev), "value": torch.zeros(B, device=dev),
                "clamp": torch.zeros(B, device=dev), "ratio": torch.zeros(B, device=dev),
                "on": torch.zeros(B, device=dev, dtype=torch.bool),
                "seen": torch.zeros(B, H, device=dev), "did": torch.zeros(B, device=dev),
            } for li in self.layers}
        return self._bufs[B]

    def derived_vector(self, i: Intervention) -> torch.Tensor | None:
        """The sender's change of state at the intervention's layer, as a vector
        to add, before the bounds. None until the sender has written enough."""
        rec = self.trace.get((i.sender, i.layer))
        if rec is None or rec["n"] < 2:
            return None
        delta = rec["fast"] - rec["slow"]
        scale = sum(float(v[i.layer].norm()) for v in self.vectors.values() if i.layer in v) / max(
            sum(i.layer in v for v in self.vectors.values()), 1)
        if float(delta.norm()) == 0:
            return None
        if i.mode == "raw":
            out = delta / delta.norm() * scale
        else:  # each behaviour direction, weighted by how far the sender moved along it
            out = torch.zeros_like(delta)
            names = [i.behaviour] if i.behaviour else [b for b in self.vectors if i.layer in self.vectors[b]]
            for b in names:
                unit = self.vectors[b][i.layer]
                unit = unit / unit.norm()
                out = out + (delta @ unit) / delta.norm() * unit * scale
        return out

    def prepare(self, hands: list[int], names: list[str]) -> None:
        st = self.session._st
        bufs = self.buffers(len(hands))
        rows = []
        ratios: dict = {}
        for li in self.layers:
            for key in ("add", "dir", "factor", "value", "clamp", "ratio"):
                bufs[li][key].zero_()
            bufs[li]["on"].zero_()
        for b, (h, name) in enumerate(zip(hands, names)):
            used_layers: dict = {}
            for i in [i for i in self.active.values() if i.target == name]:
                i.seen += 1
                if (i.seen - 1) % i.every:
                    continue
                # permissions again at the moment of use: lobes, lanes and visibility are those of now
                allowed = h not in st.unseen and can_inject(i.issuer_task, i.issuer_lobe, st.tasks[h], st.lobes[h])
                if allowed and i.method == "derived":
                    s = self.session._name_to_hand.get(i.sender)
                    allowed = s is not None and s not in st.unseen and can_inject(
                        st.tasks[s], st.lobes[s], st.tasks[h], st.lobes[h])
                if not allowed:
                    del self.active[i.id]
                    continue
                buf = bufs[i.layer]
                bound = BOUNDS[i.strength]
                if i.method == "add":
                    buf["add"][b] += i.multiplier * self.vectors[i.behaviour][i.layer]
                elif i.method == "derived":
                    vec = self.derived_vector(i)
                    if vec is None:
                        continue
                    buf["add"][b] += i.multiplier * vec
                else:
                    slot = used_layers.get(i.layer)
                    if slot is not None:
                        continue  # one scaling or clamp per layer and step; the rest wait
                    used_layers[i.layer] = i.id
                    unit = self.vectors[i.behaviour][i.layer]
                    buf["dir"][b] = unit / unit.norm()
                    if i.method == "scale":
                        buf["factor"][b] = i.multiplier - 1
                    else:
                        buf["clamp"][b], buf["value"][b] = 1, i.multiplier * float(unit.norm())
                # several at one layer: the total change is held to the strongest authorised level
                ratios[(b, i.layer)] = max(ratios.get((b, i.layer), 0.0), bound.ratio)
                buf["on"][b] = True
                rows.append((b, i))
        for (b, li), ratio in ratios.items():
            bufs[li]["ratio"][b] = ratio
        self._rows, self.cur = rows, bufs

    def _make_hook(self, li: int):
        def _hook(_module, _inp, output):
            st, bufs = self.session._st, self.cur
            if st is None or bufs is None or st.mode not in ("hands", "static"):
                return None
            h = output[0] if isinstance(output, tuple) else output
            buf = bufs[li]
            if h.dim() != 3 or h.shape[1] != 1 or h.shape[0] != buf["on"].shape[0]:
                return None
            last = h[:, -1, :].float()
            along = (last * buf["dir"]).sum(-1)
            change = (buf["add"] + (buf["factor"] * along)[:, None] * buf["dir"]
                      + (buf["clamp"] * (buf["value"] - along))[:, None] * buf["dir"])
            size = change.norm(dim=-1)
            limit = buf["ratio"] * last.norm(dim=-1)
            shrink = torch.clamp(limit / size.clamp_min(1e-12), max=1.0)
            change = change * shrink[:, None]
            buf["did"].copy_(change.norm(dim=-1) / last.norm(dim=-1).clamp_min(1e-12))
            buf["seen"].copy_(last)  # the state before steering (what a sender-derived signal follows)
            h = h.clone()
            h[:, -1, :] = torch.where(buf["on"][:, None], last + change, last).to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return _hook

    def abort(self) -> None:
        """The step failed: nothing was written, nothing counts."""
        self._rows, self.cur = [], None

    def finish(self, hands: list[int], names: list[str]) -> None:
        """After the step: keep each hand's recent and earlier states; count down interventions."""
        bufs = self.cur
        if bufs is None:
            return
        st = self.session._st
        for li in self.layers:
            seen = bufs[li]["seen"]
            for b, (h, name) in enumerate(zip(hands, names)):
                if h in st.unseen:
                    continue
                x = seen[b].detach().clone()
                rec = self.trace.get((name, li))
                if rec is None:
                    self.trace[(name, li)] = {"fast": x, "slow": x.clone(), "n": 1}
                else:
                    rec["fast"] = rec["fast"] + self.fast * (x - rec["fast"])
                    rec["slow"] = rec["slow"] + self.slow * (x - rec["slow"])
                    rec["n"] += 1
        for b, i in self._rows:
            i.applied.append(round(float(bufs[i.layer]["did"][b]), 6))
            i.used += 1
        for i in list(self.active.values()):
            # done, or its window of the target's steps is over (a sender that gave nothing to follow)
            if i.used >= i.steps or i.seen >= i.steps * i.every:
                del self.active[i.id]
        self._rows, self.cur = [], None
