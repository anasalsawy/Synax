"""Activation sharing in the live Hogwild engine, beyond shared attention.

Two existing mechanisms, joined to HogwildSession's decode step:

1. In-batch layer fusion (_cross_mix): at every
   decoder layer, each row's last-token hidden
   state moves part of the way toward a softmax-weighted mix of the rows
   allowed to steer it in the same forward step (an additive mask built from
   sharing_policy.can_inject): only listed lobe-to-lobe routes carry anything,
   C receives from no one, V from C only, and a persona never touches
   another's. This channel is separate from attention.
2. Crossing (secondary) -- for permitted senders that are NOT in this
   step: each row's fused hidden states are published to Crossing after the
   step, and the next step pulls in the mean of those outside hands'
   latest signals at a small scale
   (INJECT_SCALE * 0.05).

All per-step inputs live in fixed buffers per batch size, so the hooks are
CUDA-graph safe: the planner refills the buffers, the captured graph reads
them. PERSONA_FUSION=0 turns both off (no hooks installed).
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from ..brains.crossing import Crossing
from ..brains.model import INJECT_SCALE, _hf_layer_modules
from .sharing_policy import can_inject

def _cross_mix(last_hidden: torch.Tensor, *, scale: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Softmax mix across the batch: ``last_hidden`` is [N, H], one row per
    hand in this step (its last-token hidden state); each row moves part of the
    way toward a weighted average of itself and the rows the mask lets in.
    """
    n = last_hidden.shape[0]
    if n < 2 and mask is None:
        return last_hidden
    h = last_hidden.float()
    scores = (h @ h.T) / (h.shape[-1] ** 0.5)
    eye = torch.eye(n, device=h.device)
    scores = scores - 0.25 * eye  # peers matter, but keep weight on self
    if mask is not None:
        # [N, N] additive mask (0 = may mix, -inf = never, e.g. another
        # persona's row); the diagonal must stay 0 so every row keeps itself.
        scores = scores + mask
    weights = F.softmax(scores, dim=-1)
    mixed = weights @ h
    blended = h + scale * (mixed - h)
    return blended.to(last_hidden.dtype)


class LiveFusion:
    def __init__(self, session: Any, model: Any) -> None:
        self.session = session
        modules = _hf_layer_modules(model)
        self.layers = tuple(range(len(modules)))  # activations are shared at every layer
        self.scale = float(os.environ.get("PERSONA_FUSE_SCALE", "0.35"))
        self.cross_scale = INJECT_SCALE * 0.05
        self._cross_mix = _cross_mix
        self.crossing = Crossing(keep_history=False)
        cfg = getattr(model.config, "text_config", None) or model.config
        self.hidden = int(cfg.hidden_size)
        self.device = next(model.parameters()).device
        self._bufs: dict[int, dict[str, torch.Tensor]] = {}
        self.cur: dict[str, torch.Tensor] | None = None
        self.handles = [modules[i].register_forward_hook(self._make_hook(i)) for i in self.layers]

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    # ---- fixed per-batch-size buffers (graph-safe) -------------------------------
    def buffers(self, B: int) -> dict[str, torch.Tensor]:
        if B not in self._bufs:
            L, H, dev = len(self.layers), self.hidden, self.device
            self._bufs[B] = {
                "mask": torch.zeros(B, B, device=dev),
                "ext": torch.zeros(L, B, H, device=dev),
                "on": torch.zeros(B, 1, device=dev),
                "receive": torch.zeros(B, 1, device=dev, dtype=torch.bool),
                "pub": torch.zeros(L, B, H, device=dev),
            }
        return self._bufs[B]

    def _make_hook(self, li: int):
        def _hook(_module, _inp, output):
            st = self.session._st
            bufs = self.cur
            if st is None or bufs is None or st.mode not in ("hands", "static"):
                return None
            h = output[0] if isinstance(output, tuple) else output
            if h.dim() != 3 or h.shape[1] != 1 or h.shape[0] != bufs["mask"].shape[0]:
                return None  # prompt reading (one hand, many tokens): nothing to fuse
            last = h[:, -1, :]
            mixed = self._cross_mix(last, scale=self.scale, mask=bufs["mask"]).float()
            mixed = mixed + self.cross_scale * bufs["ext"][li] * bufs["on"]
            mixed = torch.where(bufs["receive"], mixed, last.float())
            bufs["pub"][li].copy_(mixed)
            h = h.clone()
            h[:, -1, :] = mixed.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return _hook

    # ---- per step --------------------------------------------------------------------
    @staticmethod
    def _persona(task):
        return task[0] if isinstance(task, tuple) else None

    def prepare(self, hands: list[int], names: list[str]) -> None:
        """Fill this step's buffers: whose activations may reach each row, from
        this step (sharing_policy.can_inject, never an unseen observer) and,
        through Crossing, from the permitted hands outside it."""
        st = self.session._st
        B = len(hands)
        bufs = self.buffers(B)
        personas = [self._persona(st.tasks[h]) for h in hands]

        def may(sender: int, receiver: int) -> bool:
            return (sender not in st.unseen and receiver not in st.unseen
                    and can_inject(st.tasks[sender], st.lobes[sender], st.tasks[receiver], st.lobes[receiver]))

        mask = torch.full((B, B), float("-inf"))
        for a in range(B):
            mask[a, a] = 0.0
            for b in range(B):
                if b != a and may(hands[b], hands[a]):
                    mask[a, b] = 0.0
        ext = bufs["ext"].zero_()  # filled on the model's device: one state per layer is large
        on = torch.zeros(B, 1)
        in_step = set(names)
        live = self.session._name_to_hand
        for a in range(B):
            vecs = []
            for other, oh in list(live.items()):
                if other in in_step or not may(oh, hands[a]):
                    continue
                sig = self.crossing.latest_ready(self._source(personas[a], other))
                if sig is not None and isinstance(sig.payload, torch.Tensor):
                    vecs.append(sig.payload.float().to(ext.device))
            if vecs:
                ext[:, a] = torch.stack(vecs).mean(0)
                on[a] = 1.0
        # a row nothing may steer keeps exactly its own state
        receive = ((mask == 0).sum(1, keepdim=True) > 1) | (on > 0)
        bufs["receive"].copy_(receive, non_blocking=True)
        bufs["mask"].copy_(mask, non_blocking=True)
        bufs["on"].copy_(on, non_blocking=True)
        self.cur = bufs

    def publish(self, hands: list[int], names: list[str]) -> None:
        st = self.session._st
        bufs = self.cur
        if bufs is None:
            return
        pub = bufs["pub"]
        for b, (h, name) in enumerate(zip(hands, names)):
            if h in st.unseen:
                continue
            self.crossing.publish(self._source(self._persona(st.tasks[h]), name), pass_id=0, step=0,
                                  layer=self.layers[-1], kind="hidden", payload=pub[:, b].detach().clone())

    def forget(self, persona, name: str) -> None:
        self.crossing.forget(self._source(persona, name))

    @staticmethod
    def _source(persona, name: str) -> str:
        return f"{persona}|{name}"
