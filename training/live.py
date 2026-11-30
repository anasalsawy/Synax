"""The trained adapters inside the live engine.

The engine is HogwildSession with SharedAttention and LiveFusion, as served (on
a GPU, with its CUDA graph path). This harness changes only what the experiment
needs, from outside, and restores it on ``close()``:

  adapters    every row of a step runs its own lobe's adapter, through a fixed
              [rows, lobes] buffer per batch size (graph safe)
  layers      the engine's mixing hooks stay only on the configuration's layers
  mix         the configuration's blend (four.MIXES) and per-layer scale
  channels    attention and activation can be closed separately (the routes
              are otherwise the engine's own, sharing_policy)
  hidden      in activation-only items no hand attends to the one sender

The deployed server is not changed and does not load adapters.
"""
from __future__ import annotations

import time

import torch

import synax.shared_mind.attention as attention_module
import synax.shared_mind.fusion as fusion_module
from synax.brains.hogwild_session import HogwildSession
from synax.shared_mind.sharing_policy import lobe_of

import four

REAL_CAN_ATTEND = attention_module.can_attend
REAL_CAN_INJECT = fusion_module.can_inject


class LiveEngine:
    def __init__(self, bundle, config: str, *, adapters=None, mix: str = "push", strength: float | None = None,
                 per_layer: bool = False, personas: int = 4, hand_cap: int = 512, graph: bool = False):
        n_layers = len(fusion_module._hf_layer_modules(bundle.shared))
        strength = four.STRENGTH[mix] if strength is None else strength
        self.bundle, self.tok, self.adapters = bundle, bundle.tokenizer, adapters
        self.layers = four.layers_of(config, n_layers)
        self.scale = four.scale_of(config, n_layers, strength, per_layer)
        self.personas = personas
        self.s = HogwildSession(bundle, max_hands=4 * personas, hand_cap=hand_cap, common_cap=8,
                                n_personas=personas, persona_common_cap=8, use_cuda_graph=graph,
                                graph_max_batch=4 * personas, graph_cache=8)
        st = self.st = self.s._ensure_started()
        fusion = self.s._fusion
        if fusion is None:
            raise RuntimeError("the engine's activation channel is off (PERSONA_FUSION=0)")
        keep = []
        for layer, handle in zip(fusion.layers, fusion.handles):
            if layer in self.layers:
                keep.append(handle)
            else:
                handle.remove()
        fusion.handles = keep
        fusion.scale, fusion._cross_mix = self.scale, four.MIXES[mix]
        self.hidden: set[int] = set()
        layout = st.layout

        def visible(h, T=1):
            return [x for x in layout(h, T)
                    if not (x[0].startswith("hand") and int(x[0][4:]) in self.hidden and int(x[0][4:]) != h)]

        st.layout = visible
        self.rows: dict[int, torch.Tensor] = {}
        ends = [getattr(self.tok, "eos_token_id", None)]
        for word in ("<|im_end|>", "<|endoftext|>"):
            found = self.tok(word, add_special_tokens=False)["input_ids"]
            if len(found) == 1:
                ends.append(found[0])
        self.ends = sorted({x for x in ends if x is not None and 0 <= x})
        self.channels(True, True)

    def close(self) -> None:
        attention_module.can_attend, fusion_module.can_inject = REAL_CAN_ATTEND, REAL_CAN_INJECT
        handles = self.s._fusion.handles if self.s._fusion else []
        self.s.shutdown()
        for h in handles:
            h.remove()
        self._adapter_rows(None)

    def channels(self, attention: bool, activation: bool) -> None:
        """Both are read every step (not baked into a captured graph)."""
        attention_module.can_attend = REAL_CAN_ATTEND if attention else (lambda *a: False)
        fusion_module.can_inject = REAL_CAN_INJECT if activation else (lambda *a: False)

    # ---- one lobe adapter per row -----------------------------------------------------
    def _adapter_rows(self, names) -> None:
        if self.adapters is None:
            return
        if names is None:
            self.adapters.state.update(rows=None, gates={})
            return
        B, lobes = len(names), self.adapters.lobes
        if B not in self.rows:
            self.rows[B] = torch.zeros(B, len(lobes), device=self.bundle.device)
        value = torch.tensor([[float(lobe_of(n) == x) for x in lobes] for n in names])
        self.rows[B].copy_(value)
        self.adapters.state.update(rows=self.rows[B], gates={})

    def prefill(self, name: str, ids: list[int]) -> torch.Tensor:
        self._adapter_rows([name])
        try:
            return self.s.prefill(name, torch.tensor([ids], device=self.bundle.device))[0]
        finally:
            self._adapter_rows(None)

    def step(self, names: list[str], tokens: list[int]) -> torch.Tensor:
        self._adapter_rows(names)
        try:
            return self.s.step(names, torch.tensor([[t] for t in tokens], device=self.bundle.device))
        finally:
            self._adapter_rows(None)

    # ---- groups of hands --------------------------------------------------------------
    def claim(self, groups: list[tuple[list[tuple[str, str]], bool]]) -> list[list[str]]:
        """``groups``: per persona, ([(hand name, lane), ...], sender is hidden). The receiver comes last.
        Returns the engine names."""
        with self.s._lock:  # a hand's place in its peers' view follows its slot number: the training order
            self.s._free_hands.sort()
        out = []
        for p, (hands, hidden) in enumerate(groups, 1):
            names = [f"p{p}.{name}" for name, _ in hands]
            for full, (_, lane) in zip(names, hands):
                self.s.claim_hands([full], (p, lane))
            if hidden:
                self.hidden |= {self.s._name_to_hand[n] for n in names[:-1]}
            out.append(names)
        return out

    def release(self, groups: list[list[str]]) -> None:
        for names in groups:
            for name in names:
                h = self.s._name_to_hand.get(name)
                if h is not None:
                    self.st.length[f"hand{h}"] = 0  # nothing of this item enters any history
                    self.s.remove_hand(name)
        self.hidden = set()

    def forced(self, episode) -> torch.Tensor:
        """Teacher forced: the receiver's next-word scores for an Episode (channel_forward), live."""
        senders, receiver = episode.live[:-1], episode.live[-1]
        names = self.claim([([(r.name, r.lane) for r in episode.live], getattr(episode, "hidden", False))])
        mine = names[0]
        try:
            for name, r in zip(mine, episode.live):
                self.s.set_prompt_len(name, len(r.prompt))
            for name, r in zip(mine, senders):
                self.prefill(name, r.prompt)
            k = 0
            for _ in range(episode.lead):
                self.step(mine[:-1], [r.output[k] for r in senders])
                k += 1
            got = [self.prefill(mine[-1], receiver.prompt)]
            for j in range(len(receiver.output) - 1):
                words = [r.output[k] for r in senders] + [receiver.output[j]]
                got.append(self.step(mine, words)[-1])
                k += 1
            return torch.stack(got).float()
        finally:
            self.release(names)

    def generate(self, items: list[dict], *, lead: int, new: int = 64) -> tuple[list[dict], dict]:
        """Live items, one persona each: every hand writes its own words. ``items`` hold token ids:
        {"hands": [(name, lane, prompt ids)], "hidden": bool}; the last hand is the receiver."""
        if len(items) > self.personas:
            raise ValueError("more items than personas")
        groups = self.claim([([(n, l) for n, l, _ in x["hands"]], x["hidden"]) for x in items])
        try:
            senders, words = [], []
            for names, x in zip(groups, items):
                for name, (_, _, ids) in zip(names, x["hands"]):
                    self.s.set_prompt_len(name, len(ids))
                for name, (_, _, ids) in zip(names[:-1], x["hands"][:-1]):
                    senders.append(name)
                    words.append(self._keep_working(self.prefill(name, ids)[None])[0])
            written = {n: [w] for n, w in zip(senders, words)}

            def advance(mine=(), theirs=()):
                nonlocal words
                names = senders + list(mine)
                if not names:
                    return None
                out = self.step(names, words + list(theirs))
                if senders:
                    words = self._keep_working(out[:len(senders)])
                    for n, w in zip(senders, words):
                        written[n].append(w)
                return out[len(senders):]

            for _ in range(lead):
                advance()
            receivers = [names[-1] for names in groups]
            current = [int(self.prefill(n, x["hands"][-1][2]).argmax()) for n, x in zip(receivers, items)]
            replies = [[w] for w in current]
            done = [w in self.ends for w in current]
            times: list[float] = []
            while len(times) < new - 1 and not all(done):
                t0 = time.perf_counter()
                out = advance(receivers, current)
                current = out.argmax(-1).tolist()  # reading the words back waits for the GPU
                times.append(time.perf_counter() - t0)
                for i, w in enumerate(current):
                    if not done[i]:
                        replies[i].append(w)
                        done[i] = w in self.ends
            results = []
            for names, ids in zip(groups, replies):
                results.append({"reply_ids": [w for w in ids if w not in self.ends],
                                "sender_ids": [written[n] for n in names[:-1]]})
            batch = len(senders) + len(receivers)
            return results, {"times": times, "rows": batch}
        finally:
            self.release(groups)

    def _keep_working(self, logits: torch.Tensor) -> list[int]:
        logits = logits.clone()
        if self.ends:
            logits[:, self.ends] = float("-inf")
        return logits.argmax(-1).tolist()


def parity(bundle, episodes, config: str, channel_model, *, adapters=None, mix="push", strength=None,
           per_layer=False, graph=False) -> dict:
    """Does the training forward give the live engine's next words and scores for these episodes?
    ``channel_model`` builds the ChannelModel (only one of the two may patch the model at a time)."""
    live = LiveEngine(bundle, config, adapters=adapters, mix=mix, strength=strength, per_layer=per_layer,
                      personas=1, graph=graph)
    try:
        theirs = [live.forced(ep).cpu() for ep in episodes]
    finally:
        live.close()
    channel = channel_model()
    same = total = 0
    gap = []
    try:
        for ep, want in zip(episodes, theirs):
            plan = channel.plan_for(ep, activation=bool(channel.layers),
                                    hidden=frozenset(range(len(ep.live) - 1)) if ep.hidden else frozenset())
            if adapters is not None:
                by_lobe: dict = {}
                for token, name in plan.names.items():
                    by_lobe.setdefault(lobe_of(name), []).append(token)
                adapters.select_map(by_lobe, plan.ids.shape[1])
            with torch.no_grad():
                mine = channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:]).float().cpu()
            same += int((mine.argmax(-1) == want.argmax(-1)).sum())
            total += len(want)
            gap.append(float((mine.log_softmax(-1) - want.log_softmax(-1)).abs().max(-1).values.median()))
    finally:
        channel.close()
        if adapters is not None:
            adapters.select(None)
    return {"episodes": len(episodes), "next_words": total, "next_word_agreement": round(same / total, 4),
            "median_logprob_gap": round(sum(gap) / len(gap), 4)}
