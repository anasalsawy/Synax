"""The activation bridge on the live decode step (shared_mind/unified.Bridge).

Takes the place of fusion.LiveFusion and keeps its interface, so the session
calls prepare / publish / forget the same way. At every layer, each row of a
step takes a bounded change computed from what the senders it may receive from
(sharing_policy.can_inject) offer: rows of the same step, and the latest offers
of live hands outside it. Nobody waits for anybody: a sender outside the step is
read as it last published, whatever it is doing now.

What a sender offers is one short vector per layer (Bridge.export), computed
once from its state before any change, so what one hand receives is never
relayed as its own, and every receiver reads the same vector. Only those vectors
are published and kept on the model's device, in buffers made once per batch
size.

Layers whose bridge cannot change anything (receive matrices still zero) are not
hooked at all; the one layer the detectors watch is hooked to keep its states.
In the eager step a layer also skips the integration when no row of the step has
a sender. A captured graph keeps one fixed path, so nothing there depends on
this step's data and the hooks stay CUDA-graph safe.
"""
from __future__ import annotations

from typing import Any

import torch

from ..brains.model import _hf_layer_modules
from .peer_reader import lobe_index
from .sharing_policy import can_inject


class LiveBridge:
    def __init__(self, session: Any, model: Any, bridge, *, watch: int | None = None) -> None:
        self.session = session
        modules = _hf_layer_modules(model)
        param = next(model.parameters())
        self.device = param.device
        self.bridge = bridge.to(self.device).eval().requires_grad_(False)
        self.hidden, self.rank = bridge.hidden, bridge.rank
        self.outside = session.max_hands
        if watch is not None and not 0 <= watch < len(modules):
            raise ValueError(f"no layer {watch} to watch in a model of {len(modules)}")
        self.watch = watch
        self.layers = tuple(i for i in range(len(modules)) if bridge.speaks(i))  # layers that can carry anything
        self.slot = {li: k for k, li in enumerate(self.layers)}
        self.published: dict[str, torch.Tensor] = {}  # hand name -> [speaking layers, rank]
        self._bufs: dict[int, dict] = {}
        self.cur: dict | None = None
        hooked = sorted(set(self.layers) | ({watch} if watch is not None else set()))
        self.handles = [modules[i].register_forward_hook(self._make_hook(i)) for i in hooked]

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def buffers(self, B: int) -> dict:
        if B not in self._bufs:
            n, H, R, K, dev = len(self.layers), self.hidden, self.rank, self.outside, self.device
            self._bufs[B] = {
                "allowed": torch.zeros(B, B + K, dtype=torch.bool, device=dev),
                "receiver": torch.zeros(B, dtype=torch.long, device=dev),
                "ext": torch.zeros(n, K, R, device=dev),
                "pub": torch.zeros(n, B, R, device=dev),
                "watch": torch.zeros(B, H, device=dev),
                "receive": torch.zeros(B, 1, dtype=torch.bool, device=dev),
                "any": False,
            }
        return self._bufs[B]

    def _make_hook(self, li: int):
        def _hook(_module, _inp, output):
            st = self.session._st
            bufs = self.cur
            if st is None or bufs is None or st.mode not in ("hands", "static"):
                return None
            h = output[0] if isinstance(output, tuple) else output
            if h.dim() != 3 or h.shape[1] != 1 or h.shape[0] != bufs["receiver"].shape[0]:
                return None  # prompt reading
            states = h[:, -1, :].float()
            if li == self.watch:
                bufs["watch"].copy_(states)
            k = self.slot.get(li)
            if k is None:
                return None
            offers = self.bridge.export(li, states, bufs["receiver"])
            bufs["pub"][k].copy_(offers)
            if st.mode == "hands" and not bufs["any"]:
                return None  # nobody here has a sender this step
            new = self.bridge.integrate(li, states, torch.cat([offers, bufs["ext"][k]], 0), bufs["allowed"],
                                        bufs["receiver"])
            new = torch.where(bufs["receive"], new, states)
            h = h.clone()
            h[:, -1, :] = new.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return _hook

    def prepare(self, hands: list[int], names: list[str]) -> None:
        st = self.session._st
        B = len(hands)
        bufs = self.buffers(B)
        live = self.session._name_to_hand
        in_step = set(names)
        outside = [(n, h) for n, h in live.items()
                   if n not in in_step and n in self.published and h not in st.unseen][:self.outside]

        def may(s: int, r: int) -> bool:
            return (s != r and s not in st.unseen and r not in st.unseen
                    and can_inject(st.tasks[s], st.lobes[s], st.tasks[r], st.lobes[r]))

        allowed = torch.zeros(B, B + self.outside, dtype=torch.bool)
        for a, r in enumerate(hands):
            for b, s in enumerate(hands):
                allowed[a, b] = may(s, r)
            for k, (_, s) in enumerate(outside):
                allowed[a, B + k] = may(s, r)
        ext = bufs["ext"].zero_()
        for k, (n, _) in enumerate(outside):
            if allowed[:, B + k].any():
                ext[:, k] = self.published[n]
        bufs["allowed"].copy_(allowed, non_blocking=True)
        bufs["receiver"].copy_(torch.tensor([lobe_index(st.lobes[h]) for h in hands]), non_blocking=True)
        # a row nothing may send to keeps exactly its own state
        bufs["receive"].copy_(allowed.any(-1, keepdim=True), non_blocking=True)
        bufs["any"] = bool(allowed.any())
        self.cur = bufs

    def publish(self, hands: list[int], names: list[str]) -> None:
        st = self.session._st
        bufs = self.cur
        if bufs is None or not self.layers:
            return
        for b, (h, name) in enumerate(zip(hands, names)):
            if h not in st.unseen:
                self.published[name] = bufs["pub"][:, b].detach().clone()

    def forget(self, persona, name: str) -> None:
        self.published.pop(name, None)
