"""Per-turn learning from C's scores, behind a gate (docs/architecture/source/04-piar-proposal.md).

After each turn C's score of a big R's spreading of work becomes a training example (the big R's own words
as the completion, reward from the score). A few small LoRA steps are taken on a SHADOW copy of the model;
the update goes live only if the gate passes: the turn's own lesson moved the right way, the rewarded
behaviour is not less likely than the punished one on earlier held-out examples, and ordinary language is
not worse. Live, each persona's role has its own adapter in the serving attention's fixed banks (updated in place, so captured
CUDA graphs stay valid, under one lock); rolling back reinstalls the previous version or clears the slot.
Adapters are versioned per persona and per role; a rejected version is kept for audit and the serving weights do not move.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("q_proj", "v_proj")
GENERAL_TEXT = ["The river bends twice before it reaches the sea, and the town sits on the second bend.",
                "To boil an egg, lower it into hot water and wait about nine minutes."]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features, dtype=base.weight.dtype) / rank ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)


def attach(model, rank=4, alpha=8.0):
    params = []
    for layer in model.model.layers:
        for name in TARGETS:
            cur = getattr(layer.self_attn, name)
            if not isinstance(cur, LoRALinear):
                cur = LoRALinear(cur, rank, alpha)
                setattr(layer.self_attn, name, cur)
            params += [cur.A, cur.B]
    return params


def loras(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def detach(model):
    for layer in model.model.layers:
        for name in TARGETS:
            cur = getattr(layer.self_attn, name)
            if isinstance(cur, LoRALinear):
                setattr(layer.self_attn, name, cur.base)


def state(model):
    return {str(i): (m.A.detach().clone(), m.B.detach().clone()) for i, m in enumerate(loras(model))}


def load_state(model, st, rank, alpha):
    attach(model, rank, alpha)
    for i, m in enumerate(loras(model)):
        m.A.data.copy_(st[str(i)][0])
        m.B.data.copy_(st[str(i)][1])


def _logp(model, tok, prompt, completion):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(completion, add_special_tokens=False)["input_ids"]
    logits = model(input_ids=torch.tensor([p + c])).logits[0, len(p) - 1:-1]
    return F.log_softmax(logits.float(), -1).gather(1, torch.tensor(c)[:, None]).mean()


def train(model, tok, examples, *, steps=2, lr=3e-4, rank=4, alpha=8.0, baseline=0.0, opt_state=None):
    """Policy-learning update of the LoRA parameters only: loss = -advantage x log p(decision), the advantage being
    the reward minus ``baseline`` (the role's recent average). ``opt_state`` resumes the last accepted optimizer."""
    params = attach(model, rank, alpha)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    top = max(abs(e["reward"] - baseline) for e in examples) or 1.0
    first_grad = None
    with torch.enable_grad():
        for _ in range(steps):
            for e in examples:
                w = (e["reward"] - baseline) / top  # the advantage
                lp = _logp(model, tok, e["prompt"], e["completion"])
                loss = -w * lp if w > 0 else (-w) * torch.clamp(lp, min=-6.0)
                (loss / len(examples)).backward()
            if first_grad is None:
                first_grad = [float(p.grad.norm()) if p.grad is not None else 0.0 for p in params]
            opt.step()
            opt.zero_grad()
    for p in params:
        p.requires_grad_(False)
    st = opt.state_dict()["state"]
    return {"rank": rank, "alpha": alpha, "opt_state": opt.state_dict(), "grad_norms": first_grad,
            "step": int(next(iter(st.values()))["step"]) if st else 0}


@torch.no_grad()
def evaluate(model, tok, good, bad, general):
    m = lambda xs: float(torch.stack([_logp(model, tok, e["prompt"], e["completion"]) for e in xs]).mean()) if xs else 0.0
    g = float(torch.stack([_logp(model, tok, "Text:\n", t) for t in general]).mean()) if general else 0.0
    return {"good": m(good), "bad": m(bad), "general": g}


class Examples:
    """A persona's training examples, one JSON line each, on the same private storage as its memory."""

    def __init__(self, root: str, persona: str) -> None:
        if not persona:
            raise ValueError("examples belong to a persona")
        self.dir = os.path.join(root, persona)
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "examples.jsonl")
        self._lock = threading.Lock()

    def add(self, prompt: str, completion: str, reward: float, source: str = "", role: str = "R") -> str:
        row = {"id": uuid.uuid4().hex[:10], "role": role, "prompt": prompt, "completion": completion,
               "reward": reward, "source": source, "used_in": None, "ts": time.time()}
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row["id"]

    def all(self, role: str | None = None):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        for r in rows:
            r.setdefault("role", "R")
        return [r for r in rows if role is None or r["role"] == role]

    def mark_used(self, ids, version):
        rows = self.all()
        for r in rows:
            if r["id"] in ids:
                r["used_in"] = version
        with self._lock:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            os.replace(tmp, self.path)


class Registry:
    """Versioned adapters of one persona's one role (a lesson for R never touches L's or B's weights)."""

    def __init__(self, root: str, persona: str, role: str | None = None) -> None:
        if not persona:
            raise ValueError("an adapter belongs to a persona")
        self.dir = os.path.join(root, persona, role) if role else os.path.join(root, persona)
        os.makedirs(self.dir, exist_ok=True)

    def _read(self, name):
        p = os.path.join(self.dir, name)
        return json.load(open(p)) if os.path.exists(p) else None

    def _put(self, name, data):
        tmp = os.path.join(self.dir, name + ".tmp")
        json.dump(data, open(tmp, "w"))
        os.replace(tmp, os.path.join(self.dir, name))

    @property
    def current(self):
        return (self._read("current.json") or {}).get("version")

    @staticmethod
    def _sha(path):
        import hashlib
        return hashlib.sha256(open(path, "rb").read()).hexdigest()

    def save(self, model, meta, status, opt_state=None):
        """A durable checkpoint: adapter, optimizer state, training step, integrity hash."""
        v = f"v{len([d for d in os.listdir(self.dir) if d.startswith('v') and os.path.isdir(os.path.join(self.dir, d))]) + 1:04d}"
        os.makedirs(os.path.join(self.dir, v))
        ap = os.path.join(self.dir, v, "adapter.pt")
        torch.save(state(model), ap)
        if opt_state is not None:
            torch.save(opt_state, os.path.join(self.dir, v, "optimizer.pt"))
        json.dump({**meta, "status": status, "ts": time.time(), "sha256": self._sha(ap),
                   "has_optimizer": opt_state is not None}, open(os.path.join(self.dir, v, "meta.json"), "w"))
        return v

    def meta(self, v):
        return json.load(open(os.path.join(self.dir, v, "meta.json")))

    def load_optimizer(self):
        p = os.path.join(self.dir, self.current, "optimizer.pt") if self.current else None
        return torch.load(p, weights_only=True) if p and os.path.exists(p) else None

    def promote(self, v):
        hist = self._read("history.json") or []
        if self.current:
            hist.append(self.current)
        self._put("history.json", hist)
        self._put("current.json", {"version": v})

    def rollback(self):
        hist = self._read("history.json") or []
        prev = hist.pop() if hist else None
        self._put("history.json", hist)
        self._put("current.json", {"version": prev})
        return prev

    def load(self):
        v = self.current
        if not v:
            return None
        meta = json.load(open(os.path.join(self.dir, v, "meta.json")))
        ap = os.path.join(self.dir, v, "adapter.pt")
        if meta.get("sha256") and self._sha(ap) != meta["sha256"]:
            raise RuntimeError(f"checkpoint {v} failed its integrity check")
        return torch.load(ap, weights_only=True), meta

    def apply_to_shadow(self, model):
        detach(model)
        got = self.load()
        if got:
            load_state(model, got[0], got[1]["rank"], got[1]["alpha"])
        return self.current


class Learner:
    """Per-turn learning for every lobe (L, B, R), one adapter lineage per (persona, role), behind the gate.

    ``install(persona, role, state, meta)`` puts a promoted adapter live for that persona's role only (the
    serving attention's per-row adapter banks, in-place and under the session lock); with ``state`` None it clears.
    Training runs on a shadow model that shares the frozen base tensors.
    """
    ROLES = ("L", "B", "R")

    def __init__(self, shadow_model, tok, root, *, install=None, steps=2, lr=3e-4, tolerance=0.05, probes=6) -> None:
        self.shadow, self.tok, self.root, self.install = shadow_model, tok, root, install
        self.steps, self.lr, self.tol, self.nprobes = steps, lr, tolerance, probes
        self.log = []

    def add_example(self, persona, prompt, completion, reward, source="", role="R"):
        return Examples(self.root, persona).add(prompt, completion, reward, source, role)

    def restore(self, persona):
        """Reinstall each role's last accepted adapter for this persona (restart, scale-to-zero)."""
        out = []
        for role in self.ROLES:
            got = Registry(self.root, persona, role).load()
            if got:
                self.install(persona, role, got[0], got[1])
                out.append(role)
        return out

    def after_turn(self, persona):
        ex = Examples(self.root, persona)
        roles = [r for r in self.ROLES if any(e["used_in"] is None and e["reward"] != 0 for e in ex.all(r))]
        if not roles:
            return None
        return {"persona": persona, "roles": {r: self._learn_role(persona, r) for r in roles}}

    def _learn_role(self, persona, role):
        ex = Examples(self.root, persona)
        rows = ex.all(role)
        new = [e for e in rows if e["used_in"] is None and e["reward"] != 0]
        old = [e for e in rows if e["used_in"] and e["reward"] != 0][-self.nprobes:]
        baseline = sum(e["reward"] for e in old) / len(old) if old else 0.0
        good, bad = [e for e in old if e["reward"] > 0], [e for e in old if e["reward"] < 0]
        reg, m, tok = Registry(self.root, persona, role), self.shadow, self.tok
        reg.apply_to_shadow(m)
        before = evaluate(m, tok, good, bad, GENERAL_TEXT)
        with torch.no_grad():
            own0 = {e["id"]: float(_logp(m, tok, e["prompt"], e["completion"])) for e in new}
        prev = reg.current
        step0 = reg.meta(prev).get("step", 0) if prev else 0
        info = train(m, tok, new, steps=self.steps, lr=self.lr, baseline=baseline, opt_state=reg.load_optimizer())
        after = evaluate(m, tok, good, bad, GENERAL_TEXT)
        sign = lambda e: 1 if e["reward"] - baseline > 0 else -1
        with torch.no_grad():
            own_ok = all((float(_logp(m, tok, e["prompt"], e["completion"])) - own0[e["id"]]) * sign(e) > 0 for e in new)
        gap_ok = not (good and bad) or (after["good"] - after["bad"]) >= (before["good"] - before["bad"]) - 0.05
        gen_ok = after["general"] >= before["general"] - self.tol * abs(before["general"])
        promoted = own_ok and gap_ok and gen_ok
        v = reg.save(m, {"role": role, "rank": info["rank"], "alpha": info["alpha"], "before": before, "after": after,
                         "own_ok": own_ok, "gap_ok": gap_ok, "general_ok": gen_ok, "examples": len(new),
                         "baseline": baseline, "step": step0 + info["step"], "grad_norms": info["grad_norms"]},
                     "promoted" if promoted else "rejected", opt_state=info["opt_state"])
        if promoted:
            reg.promote(v)
        ex.mark_used([e["id"] for e in new], v)
        reg.apply_to_shadow(m)
        if promoted:
            got = reg.load()
            self.install(persona, role, got[0], got[1])
        out = {"persona": persona, "role": role, "version": v, "promoted": promoted, "own_ok": own_ok,
               "gap_ok": gap_ok, "general_ok": gen_ok, "step": step0 + info["step"]}
        self.log.append(out)
        return out

    def rollback(self, persona, role):
        reg = Registry(self.root, persona, role)
        reg.rollback()
        got = reg.load()
        self.install(persona, role, got[0] if got else None, got[1] if got else None)
        reg.apply_to_shadow(self.shadow)
        return reg.current
