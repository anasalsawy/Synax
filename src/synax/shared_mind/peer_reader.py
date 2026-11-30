"""Receiver-aware reading of peers' attention memory, beside local attention.

Without this module a hand's softmax runs over its own context and every peer's
raw keys and values together. With it:

  local   the hand attends over its own context only (history, shared prefix,
          its own words), exactly as it would with no peers.
  peers   a second attention reads the permitted live peers. Each peer token is
          translated once, when it is written, by a small network conditioned on
          the sender's lobe; the receiver's query is adjusted and gated by a
          small network conditioned on the receiver's lobe.

      output = local + alpha * gate(receiver state) * peers

Provenance. This is Synax's own adaptation for live, same-backbone lobes, not a
reproduction of a published system:
  * translated keys and values, a learned gate, an untouched base model: after
    Cache-to-Cache (arXiv:2510.03215, thu-nics/C2C, Apache-2.0). C2C adds the
    translation at matching token positions of a shared prompt; lobes read
    different contexts, so here the translation is attended over instead.
  * a shared low-rank channel and receiver-position queries for sharers with
    different contexts: ideas described in arXiv:2605.22863 (no released code;
    the paper says a patent is pending) and arXiv:2608.20617 (no released
    code). Neither paper's pooling into summary slots is used: every peer token
    stays readable, because a relayed fact has to survive the reading.
  * alpha starts at zero (ReZero), so an untrained reader changes nothing and
    the hand decodes exactly as it would alone.

Positions: a peer token is placed by how long ago its sender wrote it (the
newest at distance one), because two lobes' positions do not line up.

It reads nothing sharing_policy.can_attend refuses: SharedAttention decides the
peers and builds the mask; this module only computes.

Opt-in: HogwildSession(peer_reader=...) or PERSONA_PEER_READER=<file>. It needs
trained weights; without a file the engine is unchanged.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn

LOBES = ("L", "B", "R", "r", "C", "V")
# What an authorized lobe can mark a span as (directed attention).
KINDS = ("assign", "contradiction", "requirement", "discovery")


def lobe_index(lobe) -> int:
    return LOBES.index(lobe) if lobe in LOBES else len(LOBES)  # one extra slot: unknown


class _Layer(nn.Module):
    def __init__(self, hidden: int, kv_heads: int, q_heads: int, head_dim: int, rank: int, q_rank: int, seed: int):
        super().__init__()
        n = len(LOBES) + 1
        g = torch.Generator().manual_seed(seed)

        def init(*shape):
            return nn.Parameter(torch.randn(*shape, generator=g) / shape[-1] ** 0.5)

        flat = kv_heads * head_dim
        self.down = init(2 * flat, rank)            # shared by keys and values
        self.sender = init(n, rank)
        self.up_k = nn.Parameter(torch.zeros(rank, flat))
        self.up_v = nn.Parameter(torch.zeros(rank, flat))
        self.q_down = init(head_dim, q_rank)
        self.receiver = init(n, q_rank)
        self.q_up = nn.Parameter(torch.zeros(q_rank, head_dim))
        self.gate = nn.Parameter(torch.zeros(hidden, q_heads))
        self.gate_bias = nn.Parameter(torch.zeros(n, q_heads))
        self.alpha = nn.Parameter(torch.zeros(q_heads))   # ReZero: untrained = receiver alone
        self.sink = nn.Parameter(torch.zeros(q_heads))    # the choice to read nothing
        self.signal = nn.Parameter(torch.zeros(len(KINDS), head_dim))  # learned "look here" keys


class PeerReader(nn.Module):
    def __init__(self, *, hidden: int, kv_heads: int, q_heads: int, head_dim: int, layers: list[int],
                 rank: int = 32, q_rank: int = 8, seed: int = 0):
        super().__init__()
        self.config = {"hidden": hidden, "kv_heads": kv_heads, "q_heads": q_heads, "head_dim": head_dim,
                       "layers": list(layers), "rank": rank, "q_rank": q_rank}
        self.blocks = nn.ModuleDict({str(i): _Layer(hidden, kv_heads, q_heads, head_dim, rank, q_rank,
                                                    seed * 1000 + i) for i in layers})

    @classmethod
    def for_model(cls, model, *, rank: int = 32, q_rank: int = 8, seed: int = 0) -> "PeerReader":
        """A fresh reader on every full-attention layer of ``model``."""
        lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
        attns = [layer.self_attn for layer in lm.layers
                 if getattr(layer, "block_type", "full_attention") == "full_attention"]
        a = attns[0]
        cfg = a.config
        reader = cls(hidden=cfg.hidden_size, kv_heads=cfg.num_key_value_heads, q_heads=cfg.num_attention_heads,
                     head_dim=a.head_dim, layers=[x.layer_idx for x in attns], rank=rank, q_rank=q_rank, seed=seed)
        return reader.to(next(model.parameters()).device)

    @classmethod
    def load(cls, model, source) -> "PeerReader":
        """``source``: a file written by save(), or that dict. Refused unless it fits the model."""
        if isinstance(source, cls):
            return source
        if isinstance(source, (str, os.PathLike)):
            source = torch.load(source, map_location="cpu", weights_only=True)
        cfg = source["config"]
        reader = cls.for_model(model, rank=cfg["rank"], q_rank=cfg["q_rank"])
        if reader.config != cfg:
            raise ValueError(f"peer reader was trained for {cfg}, the model needs {reader.config}")
        reader.load_state_dict(source["peer_reader"])
        return reader.eval()

    def save(self, path, **extra) -> None:
        torch.save({"config": self.config, "peer_reader": {k: v.cpu() for k, v in self.state_dict().items()},
                    **extra}, path)

    def has(self, layer: int) -> bool:
        return str(layer) in self.blocks

    def translate(self, layer: int, k: torch.Tensor, v: torch.Tensor, senders: torch.Tensor):
        """Publish tokens. k, v: [Hkv, N, D] unrotated; senders: [N] lobe index.
        Returns the translated k, v in the same shape and dtype."""
        m = self.blocks[str(layer)]
        Hkv, N, D = k.shape
        x = torch.cat([k.float().transpose(0, 1).reshape(N, -1), v.float().transpose(0, 1).reshape(N, -1)], -1)
        z = F.gelu(x @ m.down + m.sender[senders])
        dk = (z @ m.up_k).reshape(N, Hkv, D).transpose(0, 1)
        dv = (z @ m.up_v).reshape(N, Hkv, D).transpose(0, 1)
        return (k.float() + dk).to(k.dtype), (v.float() + dv).to(v.dtype)

    def query(self, layer: int, q: torch.Tensor, receivers: torch.Tensor) -> torch.Tensor:
        """q: [B, Hq, T, D]; receivers: [B, T] lobe index."""
        m = self.blocks[str(layer)]
        z = F.gelu(q.float() @ m.q_down + m.receiver[receivers][:, None])
        return q.float() + z @ m.q_up

    def combine(self, layer: int, q: torch.Tensor, scores: torch.Tensor, v: list, hidden: torch.Tensor,
                receivers: torch.Tensor, signals: torch.Tensor | None = None):
        """q: query() output [B, Hq, T, D]. scores: [B, Hkv, G, T, P] scaled, masked
        (-inf = not readable; a directed bias is already in it). v: list of
        [Hkv, p_i, D] slices that concatenate to P. hidden: [B, T, H].
        signals: [B, kinds, P] 1 where a token carries a mark.
        Returns (addition [B, T, Hq*D], probabilities [B, Hq, T, P])."""
        m = self.blocks[str(layer)]
        B, Hkv, G, T, P = scores.shape
        Hq, D = Hkv * G, q.shape[-1]
        scores = scores.float().reshape(B, Hq, T, P)
        if signals is not None:
            bias = torch.einsum("bhtd,kd->bhtk", q, m.signal)
            scores = scores + torch.einsum("bhtk,bkp->bhtp", bias, signals)
        sink = m.sink[None, :, None, None].expand(B, Hq, T, 1)
        p = torch.softmax(torch.cat([sink, scores], -1), -1)[..., 1:]
        out, o = 0, 0
        per_kv = p.reshape(B, Hkv, G, T, P)
        for part in v:
            n = part.shape[1]
            out = out + torch.einsum("bkgtl,kld->bkgtd", per_kv[..., o:o + n], part.float())
            o += n
        gate = torch.sigmoid(hidden.float() @ m.gate + m.gate_bias[receivers])  # [B, T, Hq]
        scale = (gate * m.alpha).transpose(1, 2)[..., None]                    # [B, Hq, T, 1]
        out = out.reshape(B, Hq, T, D) * scale
        return out.transpose(1, 2).reshape(B, T, -1), p
