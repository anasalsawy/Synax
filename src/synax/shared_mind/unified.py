"""The learned parts of continuous sharing: one file, loaded into the engine.

Attention gate (every layer). A hand attends over its own context and its
permitted peers in one softmax, as before; the peers together may take at most
a share of it, and the rest stays on the hand's own context in its own
proportions. The share is a function of the receiving lobe and of the state it
is attending from:

    share limit = ceiling * sigmoid(w_layer . state + b_layer[lobe])

It starts at ``initial`` everywhere (w = 0). A hand that holds an open directed
signal has its own learned limit, which starts at the ceiling and can grow to
twice it, so a correction or an assignment can be given more room than ordinary
sharing. Starting values come from measurements on
Qwen3-0.6B (training/sharefilter.py): unlimited sharing destroyed the
receiver's output, 0.30 passed facts between hands, 0.40 and above broke it.

Activation bridge (every layer). Instead of averaging states, each permitted
sender exports a low-rank message through its lobe's projection; the receiver
weighs the senders with its own query, decides through a gate how much to take,
and writes the result into its own state through its lobe's projection:

    message_s = export[sender lobe] . state_s          (computed once, read by all)
    mixed     = sum over permitted senders of weight(receiver, message_s) * message_s
    change    = gate(receiver state, mixed) * (receive[receiver lobe] . mixed) * |receiver state|

The change is never longer than ``limit`` times the receiver's state. Every
``receive`` matrix starts at zero, so an untrained bridge changes nothing.
Who may send to whom is the caller's mask (sharing_policy.can_inject).
Only written words are shared this way, never a prompt.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .peer_reader import LOBES

N_LOBES = len(LOBES) + 1  # one extra slot: unknown
INITIAL, CEILING = 0.30, 0.35
BRIDGE_LIMIT, RANK = 0.05, 16


def gated_softmax(logits: torch.Tensor, theirs: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """Softmax over the last axis in which the columns marked ``theirs``
    together get at most ``limit`` (broadcastable, last axis 1). Fixed-shape
    tensor ops only, with finite gradients. A row with no readable peer column
    is the plain softmax.

    One exponential pass: own and peers' columns are each scaled by their own
    largest score, so neither side can underflow to nothing."""
    top_mine = logits.masked_fill(theirs, float("-inf")).amax(-1, keepdim=True)
    top_peers = logits.masked_fill(~theirs, float("-inf")).amax(-1, keepdim=True)
    some = top_peers > float("-inf")
    top_peers = torch.where(some, top_peers, torch.zeros_like(top_peers))
    e = torch.exp(logits - torch.where(theirs, top_peers, top_mine))
    sum_peers = (e * theirs).sum(-1, keepdim=True)
    sum_mine = (e * ~theirs).sum(-1, keepdim=True)
    safe = sum_peers.clamp_min(1e-30)  # a row without peers: share 0, no nan
    natural = torch.sigmoid(top_peers - top_mine + torch.log(safe) - torch.log(sum_mine))
    share = torch.where(some, torch.minimum(natural, limit), torch.zeros_like(natural))
    return e * torch.where(theirs, share / safe, (1 - share) / sum_mine)


class Gate(nn.Module):
    def __init__(self, n_layers: int, hidden: int, *, initial: float = INITIAL, ceiling: float = CEILING):
        super().__init__()
        if not 0 <= initial <= ceiling <= 1 or ceiling == 0:
            raise ValueError("the gate needs 0 <= initial <= ceiling <= 1 and a ceiling above 0")
        self.ceiling, self.initial = float(ceiling), float(initial)
        x = min(max(initial / ceiling, 1e-4), 1 - 1e-4)
        self.w = nn.Parameter(torch.zeros(n_layers, hidden))
        self.b = nn.Parameter(torch.full((n_layers, N_LOBES), math.log(x / (1 - x))))
        self.marked_ceiling = min(1.0, 2 * self.ceiling)
        y = min(max(self.ceiling / self.marked_ceiling, 1e-4), 1 - 1e-4)
        self.m = nn.Parameter(torch.full((n_layers,), math.log(y / (1 - y))))
        # receiving lobes with no limit (a deploy choice, not learned): see open_for
        self.register_buffer("free", torch.zeros(N_LOBES, dtype=torch.bool), persistent=False)

    def open_for(self, lobes) -> None:
        """Put no limit on what these receiving lobes (indices) take from their peers."""
        self.free[list(lobes)] = True

    def limit(self, layer: int, state: torch.Tensor, lobe: torch.Tensor, marked: torch.Tensor) -> torch.Tensor:
        """state [..., hidden], lobe [...] long, marked [...] bool -> share limit [...]."""
        s = state.float()
        x = (s * self.w[layer]).sum(-1) / math.sqrt(s.shape[-1]) + self.b[layer][lobe]
        held = self.marked_ceiling * torch.sigmoid(self.m[layer])
        out = torch.where(marked, held.expand_as(x), self.ceiling * torch.sigmoid(x))
        return torch.where(self.free[lobe].expand_as(x), torch.ones_like(out), out)


class _BridgeLayer(nn.Module):
    def __init__(self, hidden: int, rank: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def random():
            return nn.Parameter(torch.randn(N_LOBES, hidden, rank, generator=g) / math.sqrt(hidden))

        self.export = random()
        self.query = random()
        self.receive = nn.Parameter(torch.zeros(N_LOBES, rank, hidden))
        self.gate_state = nn.Parameter(torch.zeros(hidden))
        self.gate_message = nn.Parameter(torch.zeros(rank))
        self.gate_bias = nn.Parameter(torch.zeros(()))


class Bridge(nn.Module):
    def __init__(self, n_layers: int, hidden: int, *, rank: int = RANK, limit: float = BRIDGE_LIMIT):
        super().__init__()
        self.rank, self.hidden, self.limit = rank, hidden, float(limit)
        self.layers = nn.ModuleList([_BridgeLayer(hidden, rank, 1000 + i) for i in range(n_layers)])

    def export(self, layer: int, states: torch.Tensor, lobes: torch.Tensor) -> torch.Tensor:
        """What each sender offers at this layer: [S, hidden] -> [S, rank].
        Computed once per sender and layer, then read by every receiver."""
        m = self.layers[layer]
        sn = F.normalize(states.float(), dim=-1) * math.sqrt(self.hidden)
        return torch.einsum("sd,sdr->sr", sn, m.export.index_select(0, lobes))

    def integrate(self, layer: int, receivers: torch.Tensor, messages: torch.Tensor, allowed: torch.Tensor,
                  receiver_lobe: torch.Tensor) -> torch.Tensor:
        """receivers [B, D], messages [S, rank], allowed [B, S] bool, lobes [B].
        Returns the receivers' new states [B, D]."""
        m = self.layers[layer]
        r = receivers.float()
        unit = math.sqrt(self.hidden)
        rn = F.normalize(r, dim=-1) * unit
        query = torch.einsum("bd,bdr->br", rn, m.query.index_select(0, receiver_lobe))
        scores = (query @ messages.T) / math.sqrt(self.rank)
        weight = torch.nan_to_num(torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1))
        mixed = weight @ messages                                                  # [B, r]
        gate = torch.sigmoid(rn @ m.gate_state / unit + mixed @ m.gate_message + m.gate_bias)
        out = torch.einsum("br,brd->bd", mixed, m.receive.index_select(0, receiver_lobe))
        size = r.norm(dim=-1, keepdim=True)
        change = gate[:, None] * out * (size / unit)
        shrink = torch.clamp(self.limit * size / change.norm(dim=-1, keepdim=True).clamp_min(1e-12), max=1.0)
        change = change * shrink * allowed.any(-1, keepdim=True)
        return (r + change).to(receivers.dtype)

    def forward(self, layer: int, receivers: torch.Tensor, senders: torch.Tensor, allowed: torch.Tensor,
                receiver_lobe: torch.Tensor, sender_lobe: torch.Tensor) -> torch.Tensor:
        """senders [S, D]: export and integrate in one call (the training forward)."""
        return self.integrate(layer, receivers, self.export(layer, senders, sender_lobe), allowed, receiver_lobe)

    def speaks(self, layer: int) -> bool:
        """Can this layer change anything? Its receive matrices start at zero."""
        return bool(self.layers[layer].receive.detach().abs().max() > 0)


class Unified(nn.Module):
    """Gate and bridge for one model, with optional detectors and steering
    vectors measured on the same model."""

    def __init__(self, n_layers: int, hidden: int, *, rank: int = RANK, initial: float = INITIAL,
                 ceiling: float = CEILING, limit: float = BRIDGE_LIMIT, meta: dict | None = None,
                 detectors: dict | None = None, steering: dict | None = None):
        super().__init__()
        self.shape = {"n_layers": n_layers, "hidden": hidden, "rank": rank, "initial": initial,
                      "ceiling": ceiling, "limit": limit}
        self.gate = Gate(n_layers, hidden, initial=initial, ceiling=ceiling)
        self.bridge = Bridge(n_layers, hidden, rank=rank, limit=limit)
        self.meta = dict(meta or {})
        self.detectors, self.steering = detectors, steering

    @staticmethod
    def sizes(model) -> tuple[int, int]:
        cfg = getattr(model.config, "text_config", None) or model.config
        return int(cfg.num_hidden_layers), int(cfg.hidden_size)

    @classmethod
    def for_model(cls, model, **kw) -> "Unified":
        return cls(*cls.sizes(model), **kw)

    def save(self, path) -> None:
        torch.save({"shape": self.shape, "state": {k: v.cpu() for k, v in self.state_dict().items()},
                    "meta": self.meta, "detectors": self.detectors, "steering": self.steering}, path)

    @classmethod
    def load(cls, source, model) -> "Unified":
        """``source``: "init" (untrained: the gate at its starting value, a
        silent bridge), a Unified, or a saved file. A file for another model's
        shape is refused."""
        if isinstance(source, Unified):
            out = source
        elif source == "init":
            out = cls.for_model(model)
        else:
            blob = torch.load(source, map_location="cpu", weights_only=True)
            out = cls(**blob["shape"], meta=blob["meta"], detectors=blob.get("detectors"),
                      steering=blob.get("steering"))
            out.load_state_dict(blob["state"])
        want = cls.sizes(model)
        if (out.shape["n_layers"], out.shape["hidden"]) != want:
            raise ValueError(f"these weights are for a model of {out.shape['n_layers']} layers and width "
                             f"{out.shape['hidden']}, this one has {want[0]} and {want[1]}")
        return out
