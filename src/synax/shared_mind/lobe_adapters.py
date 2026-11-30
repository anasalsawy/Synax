"""Trained per-lobe attention adapters, in the live engine and in training.

One low-rank adapter per lobe on selected linear layers. The base weights are
frozen and never written; without an adapter file nothing is installed.

Live engine: HogwildSession(adapters=path), or PERSONA_ADAPTERS=path. Each row
of a decode step runs its own lobe's adapter, picked from the hand's name
(sharing_policy.lobe_of) through a fixed [batch, lobes] buffer, so a captured
CUDA graph reads it. A shared prompt prefix, which several lobes read, runs on
the base model. Lobes the file has no adapter for run on the base model.

PERSONA_ADAPTER_LOBES=B,r limits the file to those lobes.

training/train.py (run 1) trained these on the receiving hand only, with the
senders on the base model and activations mixed at layers 3, 5 and 7. The engine
now mixes at every layer, so a run-1 file loads and computes exactly what it
did on the attention channel, but its trained accuracy does not carry over
without measuring it.
"""
from __future__ import annotations

import os

import torch
from torch import nn

from ..brains.model import _hf_layer_modules

TARGETS = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, in_f: int, out_f: int, rank: int, lobes: tuple[str, ...], state: dict):
        super().__init__()
        self.base, self.state = base, state
        self.in_features, self.out_features = in_f, out_f
        g = torch.Generator().manual_seed(in_f * 31 + out_f)
        self.A = nn.ParameterDict({x: nn.Parameter(torch.randn(in_f, rank, generator=g) / in_f ** 0.5)
                                   for x in lobes})
        self.B = nn.ParameterDict({x: nn.Parameter(torch.zeros(rank, out_f)) for x in lobes})

    @property
    def weight(self):  # modules that read their projection's dtype or device
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        rows = self.state.get("rows")
        if rows is not None:  # live engine: one row per hand, [B, lobes] of 0/1 (fixed buffer, graph safe)
            for i, lobe in enumerate(self.state["lobes"]):  # the buffer's column order (ParameterDict sorts keys)
                delta = (x.float() @ self.A[lobe].float()) @ self.B[lobe].float()
                y = y + (delta * rows[:, i, None, None]).to(y.dtype)
            return y
        for lobe, gate in self.state.get("gates", {}).items():  # training: [1, tokens, 1] per lobe
            delta = (x.float() @ self.A[lobe].float()) @ self.B[lobe].float()
            y = y + (delta * gate).to(y.dtype)
        return y


class Adapters:
    """Wraps layers ``first`` and up. Run 1 used 3."""

    def __init__(self, model, lobes: tuple[str, ...], *, rank: int = 8, first: int = 3):
        for p in model.parameters():
            p.requires_grad_(False)
        self.lobes = tuple(lobes)
        self.state: dict = {"rows": None, "gates": {}, "lobes": self.lobes}
        self.wrapped: list[tuple[nn.Module, str, nn.Module, str]] = []
        for i, layer in enumerate(_hf_layer_modules(model)):
            if i < first:
                continue
            for path in TARGETS:
                parent_name, leaf = path.split(".")
                parent = getattr(layer, parent_name)
                base = getattr(parent, leaf)
                wrapper = LoRALinear(base, base.in_features, base.out_features, rank, lobes, self.state)
                wrapper.A.to(base.weight.device), wrapper.B.to(base.weight.device)
                setattr(parent, leaf, wrapper)
                self.wrapped.append((parent, leaf, base, f"{i}.{path}"))

    def select(self, lobe: str | None, tokens: list[int] | None = None, n: int = 0) -> None:
        """Apply ``lobe``'s adapter to ``tokens`` (of ``n``); None = base model."""
        self.select_map({} if lobe is None else {lobe: tokens}, n)

    def select_map(self, tokens_of: dict, n: int) -> None:
        """Training: {lobe: its token positions} of ``n`` tokens, each token running its own lobe's adapter.
        Lobes without an adapter (and tokens listed nowhere) run on the base model."""
        gates = {}
        for lobe, tokens in tokens_of.items():
            if lobe not in self.lobes or not tokens:
                continue
            gate = torch.zeros(1, n, 1, device=self.wrapped[0][2].weight.device)
            gate[0, list(tokens)] = 1.0
            gates[lobe] = gate
        self.state.update(rows=None, gates=gates)

    def parameters(self) -> list[nn.Parameter]:
        return [p for parent, leaf, _, _ in self.wrapped
                for d in (getattr(parent, leaf).A, getattr(parent, leaf).B) for p in d.values()]

    def state_dict(self) -> dict:
        out = {}
        for parent, leaf, _, key in self.wrapped:
            w = getattr(parent, leaf)
            for lobe in w.A:
                out[f"{key}.A.{lobe}"] = w.A[lobe].detach().to("cpu", torch.bfloat16)
                out[f"{key}.B.{lobe}"] = w.B[lobe].detach().to("cpu", torch.bfloat16)
        return out

    def load_state_dict(self, state: dict) -> None:
        with torch.no_grad():
            for parent, leaf, _, key in self.wrapped:
                w = getattr(parent, leaf)
                for lobe in w.A:
                    w.A[lobe].copy_(state[f"{key}.A.{lobe}"])
                    w.B[lobe].copy_(state[f"{key}.B.{lobe}"])

    def remove(self) -> None:
        for parent, leaf, base, _ in self.wrapped:
            setattr(parent, leaf, base)


def describe(state: dict) -> dict:
    """What an adapter state holds: lobes, rank, wrapped layers. Raises unless
    it covers every target of every layer it starts from, for every lobe."""
    parts = {}
    for key, tensor in state.items():
        pieces = key.split(".")
        if len(pieces) != 5 or pieces[3] not in ("A", "B"):
            raise ValueError(f"not an adapter key: {key}")
        layer, module, leaf, side, lobe = pieces
        parts[(int(layer), f"{module}.{leaf}", side, lobe)] = tensor
    if not parts:
        raise ValueError("the adapter file holds no adapters")
    layers = sorted({k[0] for k in parts})
    lobes = tuple(sorted({k[3] for k in parts}))
    ranks = {t.shape[1] if side == "A" else t.shape[0] for (_, _, side, _), t in parts.items()}
    if len(ranks) != 1:
        raise ValueError(f"mixed adapter ranks: {sorted(ranks)}")
    expected = {(i, path, side, lobe) for i in range(layers[0], layers[-1] + 1)
                for path in TARGETS for side in ("A", "B") for lobe in lobes}
    if expected != set(parts):
        raise ValueError(f"incomplete adapter file: {len(expected - set(parts))} tensors missing, "
                         f"{len(set(parts) - expected)} unexpected")
    return {"lobes": lobes, "rank": ranks.pop(), "first": layers[0], "last": layers[-1]}


class LiveAdapters:
    """A trained adapter file installed on a loaded model for the live engine."""

    def __init__(self, model, source, *, only=None):
        """``source``: a file written by training/, or its state dict.
        ``only``: lobes to load (None = every lobe in the file)."""
        if isinstance(source, (str, os.PathLike)):
            source = torch.load(source, map_location="cpu", weights_only=True)
        state = source.get("adapters", source)
        self.info = describe(state)
        layers = len(_hf_layer_modules(model))
        if self.info["last"] != layers - 1:
            raise ValueError(f"adapter file ends at layer {self.info['last']}, the model has {layers} layers")
        lobes = self.info["lobes"]
        if only is not None:
            unknown = set(only) - set(lobes)
            if unknown:
                raise ValueError(f"the adapter file has no lobe {sorted(unknown)}")
            lobes = tuple(x for x in lobes if x in set(only))
        for key, tensor in state.items():  # check shapes before touching the model
            layer, module, leaf, side, _ = key.split(".")
            base = getattr(getattr(_hf_layer_modules(model)[int(layer)], module), leaf)
            want = base.in_features if side == "A" else base.out_features
            have = tensor.shape[0] if side == "A" else tensor.shape[1]
            if want != have:
                raise ValueError(f"{key} has size {have}, the model needs {want}")
        self.adapters = Adapters(model, lobes, rank=self.info["rank"], first=self.info["first"])
        self.adapters.load_state_dict(state)
        self.lobes = lobes
        self.device = self.adapters.wrapped[0][2].weight.device
        self._bufs: dict[int, torch.Tensor] = {}

    def prepare(self, lobes: list) -> None:
        """Before a forward: one entry per batch row, the row's lobe (or None for the base model)."""
        B = len(lobes)
        if B not in self._bufs:
            self._bufs[B] = torch.zeros(B, len(self.lobes), device=self.device)
        rows = torch.zeros(B, len(self.lobes))
        for b, lobe in enumerate(lobes):
            if lobe in self.lobes:
                rows[b, self.lobes.index(lobe)] = 1.0
        self._bufs[B].copy_(rows)
        self.adapters.state.update(rows=self._bufs[B], gates={})

    def clear(self) -> None:
        """Everything outside a prepared step runs on the base model."""
        self.adapters.state.update(rows=None, gates={})

    def remove(self) -> None:
        self.clear()
        self.adapters.remove()
