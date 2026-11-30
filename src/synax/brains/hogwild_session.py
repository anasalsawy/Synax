"""The persistent shared-attention session: ONE SharedAttention instance kept
alive across every concurrent turn and lane on the box.

Every hand (the mind's L/B/C/V and B lanes, each R lane's big R and workers)
joins this one instance with its task and name, and sharing_policy decides what
it may attend to and whose activations may reach it. The lock is held per decode step, not per turn, so
independent callers' step loops interleave.

The number of hands is fixed at construction (the attention buffers are
preallocated per hand index). A free-slot pool reuses an index once its hand is
removed, so adding and removing hands is elastic on top of fixed capacity.
"""
from __future__ import annotations

import asyncio
from typing import Any

import torch

from ..shared_mind.attention import SharedAttention, GraphDecoder
from ..shared_mind.sharing_policy import is_verifier_hand, lobe_of


def _last_logits_only() -> dict:
    """Score only the last position when reading a prompt. Reading a prompt
    still runs every position through every layer and writes its attention
    memory; what's skipped is turning each earlier position into a 152k-word
    probability list that nothing uses. PERSONA_FULL_PREFILL_LOGITS=1 restores
    the old behaviour (for A/B verification only)."""
    import os
    return {} if os.environ.get("PERSONA_FULL_PREFILL_LOGITS") == "1" else {"logits_to_keep": 1}


def _chunks(input_ids: torch.Tensor):
    """Read a long prompt in pieces. Exact: every piece writes its attention
    memory before the next piece reads it, and each position still attends to
    exactly the same earlier tokens -- only the peak working memory drops (the
    all-positions x all-positions score grid was ~3 GB at 3.4k tokens).
    PERSONA_PREFILL_CHUNK=0 reads the whole prompt at once (A/B only)."""
    import os
    size = int(os.environ.get("PERSONA_PREFILL_CHUNK", "512"))
    T = input_ids.shape[-1]
    if size <= 0 or T <= size:
        yield input_ids
        return
    for a in range(0, T, size):
        yield input_ids[:, a:a + size]


class HogwildSession:
    """One per HFBundle (one per model). Call add_hand() when a role/hand
    starts generating, prefill() once with its own prompt, step() each
    decode iteration for whatever set of hands is currently live, and
    remove_hand() the moment that hand finishes -- safe to call from
    multiple concurrent asyncio tasks (each via asyncio.to_thread), the
    lock here serializes only the brief moments that touch the GPU/shared
    buffers, not whole generations.
    """

    def __init__(self, hf: Any, *, max_hands: int = 8, common_cap: int = 4096, hand_cap: int = 2048,
                 use_cuda_graph: bool = False, graph_max_batch: int = 6, graph_cache: int = 4,
                 n_personas: int = 0, persona_common_cap: int = 1024,
                 n_ctx: int = 0, ctx_cap: int = 0, n_lanes: int = 0, lane_cap: int = 0,
                 adapters: Any = None, peer_reader: Any = None, signals: Any = None,
                 n_pins: int = 8, pin_cap: int = 64, steering: Any = None,
                 validated_overrides: Any = None, auto_steer: bool | None = None):
        # Sizing note: SharedAttention preallocates, PER LAYER, a KV buffer
        # of shape (num_kv_heads, common_cap + 2*256 + hand_cap*max_hands,
        # head_dim) -- this is on top of the model's own ~64GB of bf16
        # weights on the same GPU. max_hands=16/common_cap=16384/
        # hand_cap=8192 (an earlier default here) added ~20GB and OOM'd a
        # single 80GB GPU already holding the loaded model. Keep max_hands
        # at the real expected ceiling (not a round "to be safe" number)
        # and raise hand_cap only as high as the longest expected
        # generation actually needs.
        self.hf = hf
        self.max_hands = max_hands
        self.common_cap = common_cap
        self.hand_cap = hand_cap
        self.use_cuda_graph = use_cuda_graph
        # R lanes share this SAME session (only one SharedAttention can
        # patch the model's attention at a time -- a second instance would
        # silently steal every layer's attn._shared from the first), so a
        # tick where several lanes' hands coalesce with L/B/C/V can reach
        # any batch size up to max_hands, not just L/B/C/V's own small
        # range. Capturing a graph for every B ever seen is what OOM'd
        # (see GraphDecoder's own cap+LRU, which is the other half of this
        # fix) -- this threshold additionally keeps the graph path for the
        # small, common, latency-critical sizes (L/B/C/V's own range) and
        # routes anything bigger (several lanes converging in one tick) to
        # the eager path, which has no persistent-memory growth at all.
        self.graph_max_batch = graph_max_batch
        self.graph_cache = graph_cache
        self.n_personas = n_personas
        self.persona_common_cap = persona_common_cap
        self._lock = hf.forward_lock
        self._st: SharedAttention | None = None
        self._graph: GraphDecoder | None = None
        self._orig_forwards: dict[int, Any] = {}
        self._name_to_hand: dict[str, int] = {}
        self._free_hands: list[int] = list(range(max_hands))
        self._fusion = None  # shared_mind.fusion.LiveFusion, set in _ensure_started
        # Shared-prefix regions (see SharedAttention.ctx_of): one per live
        # group whose hands share a prompt prefix, reference-counted by hand.
        self.n_ctx = n_ctx
        self.ctx_cap = ctx_cap
        self.n_lanes = n_lanes
        self.lane_cap = lane_cap
        self._free_ctx: list[str] = [f"ctx{i}" for i in range(n_ctx)] if (n_ctx and ctx_cap) else []
        self._ctx_refs: dict[str, int] = {}
        import os
        # Trained per-lobe adapters (shared_mind/lobe_adapters). Off unless a file is named.
        self.adapters_source = adapters if adapters is not None else os.environ.get("PERSONA_ADAPTERS") or None
        self._adapters = None
        # Receiver-aware peer reading (shared_mind/peer_reader): off unless trained weights are named.
        self.reader_source = peer_reader if peer_reader is not None else os.environ.get("PERSONA_PEER_READER") or None
        # Directed attention, retention and coverage (shared_mind/signals): True, or Signals options.
        if signals is None:
            signals = os.environ.get("PERSONA_SIGNALS") == "1"
        self.signal_options = ({} if signals is True else dict(signals)) if signals not in (False, None) else None
        self.n_pins, self.pin_cap = n_pins, pin_cap
        self.signals = None
        # Activation steering on demand (shared_mind/steering): off unless a vector file is named.
        self.steering_source = steering if steering is not None else os.environ.get("PERSONA_STEERING") or None
        self.steering = None
        self.validated_overrides = (validated_overrides if validated_overrides is not None
                                    else os.environ.get("PERSONA_STEERING_VALIDATED") or None)
        # shared_mind/authority.automatic: a neglected signal earns a recovery nudge. Off unless asked.
        self.auto_steer = os.environ.get("PERSONA_AUTO_STEER") == "1" if auto_steer is None else bool(auto_steer)
        self.authority = None

    def _ensure_started(self) -> SharedAttention:
        if self._st is not None:
            return self._st
        model = self.hf.shared
        lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
        if self.adapters_source is not None and self._adapters is None:
            # Before attention is patched and before any graph capture. A bad file stops the start.
            import os
            from ..shared_mind.lobe_adapters import LiveAdapters
            only = os.environ.get("PERSONA_ADAPTER_LOBES")
            self._adapters = LiveAdapters(model, self.adapters_source,
                                          only=[x.strip() for x in only.split(",")] if only else None)
        layer_modules = [
            layer.self_attn for layer in lm.layers
            if getattr(layer, "block_type", "full_attention") == "full_attention"
        ]
        self._orig_forwards = {attn.layer_idx: attn.forward for attn in layer_modules}
        self._st = SharedAttention(
            model, n_hands=self.max_hands, tasks=[None] * self.max_hands,
            n_personas=self.n_personas, persona_common_cap=self.persona_common_cap,
            common_cap=self.common_cap, hand_cap=self.hand_cap,
            n_ctx=self.n_ctx, ctx_cap=self.ctx_cap,
            n_lanes=self.n_lanes, lane_cap=self.lane_cap,
            n_pins=self.n_pins if self.signal_options is not None else 0, pin_cap=self.pin_cap,
        )
        self._st.mode = "hands"
        if self.reader_source is not None:
            from ..shared_mind.peer_reader import PeerReader
            self._st.reader = PeerReader.load(model, self.reader_source)
        if self.signal_options is not None:
            from ..shared_mind.signals import Signals
            self.signals = self._st.comm = Signals(self._st, **self.signal_options)
        if self.use_cuda_graph:
            # Preallocates buffers in the fixed static layout GraphDecoder
            # needs (same kv() buffers "hands"-mode prompt-fill writes into
            # -- one source of truth, eager prefill and graph-replayed step
            # both read/write the same tensors). Graphs are captured lazily
            # per batch size on first use in step(), not here.
            like = next(self.hf.shared.parameters())
            self._st.enable_static(like.device, like.dtype)
            self._graph = GraphDecoder(self.hf.shared, self._st, max_cached_graphs=self.graph_cache)
        # Activation sharing beyond attention: in-batch layer fusion between
        # all of a persona's rows in a step, and Crossing for its hands outside
        # the step (shared_mind/fusion.py). Installed BEFORE any graph capture
        # so captured graphs include it.
        import os as _os
        if self._fusion is None and _os.environ.get("PERSONA_FUSION", "1") != "0":
            from ..shared_mind.fusion import LiveFusion
            self._fusion = LiveFusion(self, self.hf.shared)
        if self.steering_source is not None and self.steering is None:
            # After fusion's hooks, so a requested change is applied to the state the layer ends with.
            from ..shared_mind.steering import Steering
            self.steering = Steering(self, self.hf.shared, self.steering_source,
                                     validated=self.validated_overrides)
        from ..shared_mind.authority import Authority
        self.authority = Authority(self)
        return self._st

    def shutdown(self) -> None:
        """Restore stock attention. Only call when NO hand is live anywhere
        -- there is no reference-count here, this is an explicit full stop
        (e.g. session teardown), not something a single caller finishing
        its own hands should call."""
        with self._lock:
            if self._st is None:
                return
            model = self.hf.shared
            lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
            for layer in lm.layers:
                attn = getattr(layer, "self_attn", None)
                if attn is not None and attn.layer_idx in self._orig_forwards:
                    attn.forward = self._orig_forwards[attn.layer_idx]
                    attn.__dict__.pop("_shared", None)  # the layer must not keep the buffers alive
            self._st.comm = None  # signals and the buffers refer to each other
            if self._adapters is not None:
                self._adapters.remove()
                self._adapters = None
            if self.steering is not None:
                self.steering.close()
                self.steering = None
            self._st = None
            self._graph = None
            self.signals = None
            self.authority = None
            self._name_to_hand.clear()
            self._free_hands = list(range(self.max_hands))
            self._free_ctx = [f"ctx{i}" for i in range(self.n_ctx)] if (self.n_ctx and self.ctx_cap) else []
            self._ctx_refs.clear()

    def add_hand(self, name: str, task: int | str | tuple = "*") -> int:
        """Claims a free physical hand-slot for ``name``.

        ``task`` controls who this hand's attention spans (SharedAttention
        .layout(): a hand with task="*" sees every other live hand; two
        hands with the same non-"*" task id see only each other; a hand
        with task="*" is itself visible to everyone else too). Giving
        EVERY hand "*" (the original default) means per-hand attended
        context grows with the TOTAL number of concurrently live hands
        system-wide, not just its own group -- confirmed live: this is
        what made 2 concurrent R lanes alongside a full L/B/C/V turn OOM
        an 80GB GPU even after fixing the CUDA-graph cache leak, since
        every hand had to attend over all 10 hands' regions, every step.

        Use task="*" for the L/B/C/V group (they genuinely need to see
        each other -- that's the whole point of B->L/C->L/V->L memory,
        verification, and vision). Give each R lane its OWN distinct task
        id (e.g. the lane's index) so r1/r2/r3 within one lane see each
        other but a lane never pays for how many OTHER lanes happen to be
        live -- exactly matching "R remains independently scheduled,"
        i.e. R lanes don't need, and shouldn't default to, a mesh with
        every other lane or with L/B/C/V.

        Multi-tenant: pass task as a 2-tuple ``(persona_id, subtask)``
        instead of a bare scalar to additionally scope this hand to one
        persona (SharedAttention.layout() then also requires persona
        equality before any peer match, and finished content lands in
        that persona's own common slot -- see attention.py). This claims
        that persona's common-region slot too (claim_persona, reference-
        counted: a second hand of the SAME persona just bumps the count,
        same slot) -- done under this SAME lock as the hand-slot claim so
        the two can never race against a concurrent add_hand/remove_hand
        for a different name (req #7)."""
        with self._lock:
            st = self._ensure_started()
            if name in self._name_to_hand:
                raise RuntimeError(f"hand '{name}' is already live")
            if not self._free_hands:
                raise RuntimeError(f"HogwildSession out of hand slots (max_hands={self.max_hands})")
            persona_id = task[0] if isinstance(task, tuple) else None
            if persona_id is not None:
                st.claim_persona(persona_id)  # raises before any hand-slot is touched, if the pool is full
                try:
                    st.claim_lane(task)
                except Exception:
                    st.release_persona(persona_id)
                    raise
            h = self._free_hands.pop(0)
            st.length[f"hand{h}"] = 0  # reclaim: previous occupant's content is gone
            st.tasks[h] = task
            st.lobes[h] = lobe_of(name)
            st.unseen.discard(h)
            self._name_to_hand[name] = h
            if self.signals is not None:
                self.signals.on_claim(h, name)
            return h

    def set_unseen(self, name: str, unseen: bool = True) -> None:
        """Make this hand a one-way observer: it attends to its peers but
        no peer attends to it, and its content is dropped (not promoted to
        shared history) when it finishes."""
        with self._lock:
            h = self._name_to_hand[name]
            if is_verifier_hand(name):
                self._st.unseen.discard(h)
                return
            (self._st.unseen.add if unseen else self._st.unseen.discard)(h)

    def claim_hands(self, names: list[str], task: int | str | tuple = "*") -> list[int]:
        """Atomically claims len(names) hand slots for ONE GROUP (one R
        lane's r1/r2/r3, or the L/B/C/V group) under a SINGLE lock
        acquisition -- either every name in the group gets a hand, or
        none do, and no other concurrent add_hand/remove_hand/
        claim_hands call can interleave between this group's capacity
        check and its actual claim.

        This replaces calling add_hand once per name in a loop, which
        had a real race even though each individual add_hand call was
        itself lock-protected: claiming hand 1, then hand 2, then hand 3
        as three SEPARATE lock acquisitions left a window between them
        where a different concurrent caller could take the slot this
        same group's hand 2 or 3 was about to need -- so hand 1 would
        already be claimed by the time hand 3 failed with "out of hand
        slots," leaking hand 1 until something explicitly rolled it
        back. Checking capacity and claiming every hand in the group
        inside one lock acquisition makes the whole group's admission
        genuinely indivisible, matching the "allocation ... cannot race
        under concurrent requests" requirement for groups, not just
        single hands."""
        with self._lock:
            st = self._ensure_started()
            for name in names:
                if name in self._name_to_hand:
                    raise RuntimeError(f"hand '{name}' is already live")
            n = len(names)
            if len(self._free_hands) < n:
                raise RuntimeError(
                    f"HogwildSession out of hand slots (need {n}, have {len(self._free_hands)}, "
                    f"max_hands={self.max_hands})"
                )
            persona_id = task[0] if isinstance(task, tuple) else None
            if persona_id is not None:
                # Reference-counted per hand (matches remove_hand releasing
                # once per hand too) -- claim once per name in the group,
                # rolling back any already-claimed refs if a later one
                # fails (only possible if persona_id does NOT already hold
                # a slot and the persona pool runs out mid-loop).
                claimed = 0
                try:
                    for _ in range(n):
                        st.claim_persona(persona_id)
                        claimed += 1
                except Exception:
                    for _ in range(claimed):
                        st.release_persona(persona_id)
                    raise
                held = 0
                try:
                    for _ in range(n):
                        st.claim_lane(task)
                        held += 1
                except Exception:
                    for _ in range(held):
                        st.release_lane(task)
                    for _ in range(n):
                        st.release_persona(persona_id)
                    raise
            hands: list[int] = []
            for name in names:
                h = self._free_hands.pop(0)
                st.length[f"hand{h}"] = 0  # reclaim: previous occupant's content is gone
                st.tasks[h] = task
                st.lobes[h] = lobe_of(name)
                st.unseen.discard(h)
                self._name_to_hand[name] = h
                hands.append(h)
                if self.signals is not None:
                    self.signals.on_claim(h, name)
            return hands

    def remove_hand(self, name: str) -> None:
        """Moves the hand's remaining live content into the shared common
        region (SharedAttention.finish_step -- its real "becomes visible
        to everyone" design) and frees the physical slot for reuse. If
        this hand was persona-scoped, also releases this hand's reference
        on that persona's common slot (claim_persona/release_persona are
        reference-counted, so the slot itself is only freed once every
        hand of that persona is gone) -- same lock as add_hand, for the
        same race-safety reason."""
        with self._lock:
            if name not in self._name_to_hand:
                return
            h = self._name_to_hand.pop(name)
            st = self._st
            if st is not None:
                task = st.tasks[h]
                persona_id = task[0] if isinstance(task, tuple) else None
                if self.signals is not None:
                    self.signals.on_remove(h)  # before the hand's words move
                if h in st.unseen:
                    st.length[f"hand{h}"] = 0
                    st.unseen.discard(h)
                elif st.length[f"hand{h}"] > 0:
                    st.finish_step(h)
                st.prompt_len.pop(h, None)
                if self.steering is not None:
                    self.steering.forget(name)
                if self._fusion is not None:
                    self._fusion.forget(persona_id, name)
                st.tasks[h] = None
                st.lobes[h] = None
                self._release_ctx_ref(st, h)
                if persona_id is not None:
                    st.release_lane(task)  # before the persona slot: its history moves there
                    st.release_persona(persona_id)
            self._free_hands.append(h)

    def hold_lane(self, task: tuple) -> None:
        """Keep a lane's history alive while it has no live hand (between its
        rounds, before its conclusion). Pair with release_lane."""
        with self._lock:
            st = self._ensure_started()
            st.claim_persona(task[0])
            try:
                st.claim_lane(task)
            except Exception:
                st.release_persona(task[0])
                raise

    def release_lane(self, task: tuple) -> None:
        with self._lock:
            if self._st is None:
                return
            self._st.release_lane(task)
            self._st.release_persona(task[0])

    # ---- shared prompt prefix (one copy per group, not one per hand) --------------
    def _release_ctx_ref(self, st: SharedAttention, h: int) -> None:
        ctx = st.ctx_of.pop(h, None)
        if ctx is None:
            return
        self._ctx_refs[ctx] -= 1
        if self._ctx_refs[ctx] <= 0:
            del self._ctx_refs[ctx]
            st.length[ctx] = 0  # its one history copy was made by the group's first finished hand
            st._ctx_promoted.discard(ctx)
            self._free_ctx.append(ctx)

    def share_prefix(self, names: list[str], input_ids: torch.Tensor) -> str | None:
        """Write ``input_ids`` ([1, T], the prompt prefix every hand in
        ``names`` has in common) ONCE into a free ctx region and make it part
        of each of those hands' attention, right after their persona's
        history. Each hand then prefills only its own remainder. Returns the
        region name, or None when no region is free or the prefix does not
        fit (the caller then prefills full prompts, exactly as before).

        Must run after the hands are claimed and before any of them is
        prefilled. The region is freed when the last of these hands is
        removed."""
        T = int(input_ids.shape[-1])
        with self._lock:
            st = self._ensure_started()
            if not self._free_ctx or T > self.ctx_cap:
                return None
            ctx = self._free_ctx.pop(0)
            hands = [self._name_to_hand[n] for n in names]
            st.length[ctx] = 0
            mode, target = st.mode, st.target
            try:
                st.mode, st.target = "prompt", ctx
                with torch.no_grad():
                    # Nothing reads this region's next-word scores: score one
                    # position instead of all T (~1 GB at 3.4k tokens).
                    for chunk in _chunks(input_ids):
                        self.hf.shared(input_ids=chunk, use_cache=False, **_last_logits_only())
            except Exception:
                st.length[ctx] = 0
                self._free_ctx.append(ctx)
                raise
            finally:
                st.mode, st.target = mode, target
            for h in hands:
                st.ctx_of[h] = ctx
            self._ctx_refs[ctx] = len(hands)
            return ctx

    def hand_room(self, name: str) -> int:
        """Tokens still free in this hand's own region."""
        with self._lock:
            st = self._st
            h = self._name_to_hand[name]
            return st.region[f"hand{h}"][1] - st.length[f"hand{h}"]

    def set_prompt_len(self, name: str, n: int) -> None:
        """The first ``n`` tokens of this hand's own region are prompt: they
        are not promoted to shared history when the hand finishes."""
        with self._lock:
            self._st.prompt_len[self._name_to_hand[name]] = int(n)

    def can_admit(self, n_hands_needed: int, *, persona_id: Any = None) -> bool:
        """True if n_hands_needed physical hand slots are free AND, when
        persona_id is given and isn't already claimed, a persona slot is
        also free. Check this BEFORE calling add_hand in a loop so a
        caller needing several hands (e.g. 3 for an R lane) either gets
        all of them or none -- never a partial registration that then has
        to be unwound. Not atomic with a subsequent add_hand on its own;
        callers that need true atomicity take self._lock around both (see
        inference_interface.py's lane admission)."""
        if len(self._free_hands) < n_hands_needed:
            return False
        if persona_id is None:
            return True
        st = self._st
        if st is None:  # not started yet -- nothing claimed, so just need n_personas > 0
            return self.n_personas > 0
        if persona_id in st._persona_slot:
            return True  # already holds a slot, just bumping refcount
        return bool(st._free_persona_slots)

    def lane_room(self, n_hands_needed: int) -> bool:
        """Free hand slots and a free lane history region, right now."""
        st = self._st
        if len(self._free_hands) < n_hands_needed:
            return False
        return st is None or not st._lane_slot or bool(st._free_lane_slots)

    def prefill(self, name: str, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: [1, T] for this hand's own prompt. Returns logits
        for the last position, [1, V] -- caller argmaxes/samples it."""
        with self._lock:
            st = self._st
            h = self._name_to_hand[name]
            st.active = [h]
            if self._adapters is not None:
                self._adapters.prepare([st.lobes[h]])
            try:
                with torch.no_grad():
                    # Only the last position's next-word scores are used; the
                    # attention memory for every position is written either way.
                    out = None
                    for chunk in _chunks(input_ids):
                        out = self.hf.shared(input_ids=chunk, use_cache=False, **_last_logits_only())
            finally:
                if self._adapters is not None:
                    self._adapters.clear()
            return out.logits[:, -1, :]

    def step(self, names: list[str], cur_ids: torch.Tensor) -> torch.Tensor:
        """One real batched forward call covering exactly ``names`` (in
        that row order). ``cur_ids`` is [len(names), 1]. Returns logits
        [len(names), V]. A caller with only ONE hand still gets a real
        (if small) forward call -- this is not restricted to groups.

        When use_cuda_graph=True, this replays a captured graph instead of
        an eager forward -- same SharedAttention math, same kernels, just
        launched once per step as a single graph replay instead of one
        Python-dispatched kernel per region per layer. A new batch size
        pays a one-time capture cost on first use (GraphDecoder caches by
        B), then every later step at that B is a fast replay."""
        with self._lock:
            st = self._st
            hands = [self._name_to_hand[n] for n in names]
            if self._fusion is not None:
                self._fusion.prepare(hands, names)
            if self._adapters is not None:
                self._adapters.prepare([st.lobes[h] for h in hands])
            if self.steering is not None:
                self.steering.prepare(hands, names)
            done = False
            try:
                if self._graph is not None and len(hands) <= self.graph_max_batch:
                    tokens = cur_ids.reshape(-1).tolist()
                    logits = self._graph.step(hands, tokens)  # already clones internally
                else:
                    st.active = hands
                    with torch.no_grad():
                        logits = self.hf.shared(input_ids=cur_ids, use_cache=False).logits[:, -1, :]
                if self.signals is not None:
                    self.signals.after_step(hands)
                    if self.auto_steer:
                        self.authority.automatic()
                done = True
                return logits
            finally:
                if self.steering is not None:
                    self.steering.finish(hands, names) if done else self.steering.abort()
                if self._fusion is not None:
                    self._fusion.publish(hands, names)
                    self._fusion.cur = None
                if self._adapters is not None:
                    self._adapters.clear()

    # ---- directed attention (shared_mind/signals) ----------------------------------
    def direct(self, issuer: str, target: str, source: str, start: int, end: int, kind: str, **kw):
        """``issuer`` draws ``target``'s attention to tokens [start, end) of ``source``'s own words."""
        from ..shared_mind.signals import Refused
        with self._lock:
            if self.signals is None:
                raise Refused("directed attention is not enabled")
            hands = self._name_to_hand
            if not all(n in hands for n in (issuer, target, source)):
                raise Refused("not a live hand")
            return self.signals.direct(hands[issuer], hands[target], hands[source], start, end, kind, **kw)

    def resolve(self, directive: int, by: str, reason: str = "resolved"):
        with self._lock:
            return self.signals.resolve(directive, self._name_to_hand[by], reason)

    # ---- activation steering (shared_mind/steering) --------------------------------
    def steer(self, issuer: str, target: str, behaviour: str | None = None, **kw):
        """``issuer`` asks for a bounded change to ``target``'s states (sharing_policy.can_inject)."""
        from ..shared_mind.steering import Refused
        with self._lock:
            if self.steering is None:
                raise Refused("activation steering is not enabled")
            if issuer not in self._name_to_hand:
                raise Refused("not a live hand")
            h = self._name_to_hand[issuer]
            if h in self._st.unseen:
                raise Refused("a hidden hand steers nobody")
            return self.steering.request(self._st.tasks[h], self._st.lobes[h], target, behaviour, **kw)

    def written(self, name: str) -> int | None:
        """How many tokens are in this hand's own region. Read without the lock:
        only the hand's own steps change it, and its owner asks between them."""
        h = self._name_to_hand.get(name)
        st = self._st
        return None if h is None or st is None else st.length[f"hand{h}"]

    def live_of(self, persona: Any, lobe: str) -> list[str]:
        """The live hands of one lobe of one persona."""
        st = self._st
        if st is None:
            return []
        return [n for n, h in list(self._name_to_hand.items())
                if isinstance(st.tasks[h], tuple) and st.tasks[h][0] == persona and st.lobes[h] == lobe]

    def live_hands(self) -> tuple[str, ...]:
        return tuple(self._name_to_hand.keys())


class HogwildScheduler:
    """Coalesces step() requests from however many concurrent callers
    (different turns, different lanes) into ONE batched forward call per
    tick, instead of each caller's own run_group_on_session loop calling
    session.step() independently. That independent-call pattern is real
    concurrency (verified: no caller blocks another's whole duration) but
    NOT solo-latency -- every group still pays for its own full forward
    pass through all layers, so N concurrently-stepping groups each see
    roughly Nx their solo per-step cost, taking turns for the lock rather
    than sharing one GPU pass. This merges whichever hands are actually
    ready at a given instant into one real batched call, the same
    batching benefit that made the original L/B/C/V group cheap per-row,
    now spanning hands from however many groups/lanes happen to be live.

    One scheduler per HogwildSession. Call start() once, hand every
    caller's prefill/step through request_prefill/request_step instead of
    touching the session directly, call stop() on shutdown.

    priority_names (e.g. {"L"}): a request from one of these names fires
    the batch IMMEDIATELY, skipping debounce_s entirely -- it merges with
    whoever else already happens to be pending at that exact instant, but
    never waits for anyone to catch up. A tick with no priority request
    still debounces normally, so purely-background hands (B/C/V, R lanes)
    keep getting real batching benefit among themselves. This is what
    keeps L's latency off the B/C/V schedule instead of hostage to it.
    """

    def __init__(self, session: HogwildSession, *, debounce_s: float = 0.008,
                 priority_names: set[str] | frozenset[str] | None = None):
        self.session = session
        self.debounce_s = debounce_s
        self.priority_names = frozenset(priority_names or ())
        self._priority_pending = False
        self._pending: dict[str, tuple[torch.Tensor, bool]] = {}  # name -> (ids, is_prefill)
        self._futures: dict[str, asyncio.Future] = {}
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task | None = None
        self._stopped = False

    def start(self) -> None:
        self._wake = asyncio.Event()
        self._stopped = False
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stopped = True
        if self._wake is not None:
            self._wake.set()
        if self._task is not None:
            await self._task

    async def _request(self, hand_name: str, ids: torch.Tensor, *, is_prefill: bool) -> int:
        loop = asyncio.get_event_loop()
        fut = loop.create_future()
        self._futures[hand_name] = fut
        self._pending[hand_name] = (ids, is_prefill)
        # Physical hand names carry a group prefix ("68.T3.L"): match the
        # role, not the full name -- the exact-name check never fired, so
        # L waited out the debounce on every single token.
        if hand_name in self.priority_names or hand_name.rsplit(".", 1)[-1] in self.priority_names:
            self._priority_pending = True
        self._wake.set()
        return await fut

    async def request_prefill(self, hand_name: str, ids: torch.Tensor) -> int:
        """ids: [1, T] prompt tokens. Returns the first generated token id."""
        return await self._request(hand_name, ids, is_prefill=True)

    async def request_step(self, hand_name: str, cur_id: torch.Tensor) -> int:
        """cur_id: [1, 1] current token. Returns the next generated token id."""
        return await self._request(hand_name, cur_id, is_prefill=False)

    async def _loop(self) -> None:
        while not self._stopped:
            await self._wake.wait()
            self._wake.clear()
            if self.debounce_s > 0 and not self._priority_pending:
                await asyncio.sleep(self.debounce_s)
            self._priority_pending = False
            batch = dict(self._pending)
            self._pending.clear()
            if not batch:
                continue
            # A caller's task can be cancelled (e.g. the Persona inference
            # interface's cancellation) AFTER its request was submitted
            # but BEFORE this tick processes it -- asyncio cancels the
            # awaited future itself when that happens, so it's already
            # done()/cancelled() here even though nothing told the
            # scheduler to drop it. Filter those out before doing any
            # real GPU work (no point stepping a hand nobody is waiting
            # on anymore) instead of discovering it only when set_result
            # raises InvalidStateError and corrupts this whole batch,
            # including OTHER callers' hands that happen to share this
            # tick.
            batch = {n: v for n, v in batch.items() if not self._futures[n].done()}
            if not batch:
                continue
            prefill_names = [n for n, (_, is_pf) in batch.items() if is_pf]
            step_names = [n for n, (_, is_pf) in batch.items() if not is_pf]
            # Order inside a tick: the speaker's prefill first (L talks the
            # moment its prompt is in), then every pending step (L's next token
            # doesn't wait behind another hand's prompt), then the other
            # hands' prefills -- still this tick, so nothing starves.
            def _prio(n):
                return n in self.priority_names or n.rsplit(".", 1)[-1] in self.priority_names
            later = [n for n in prefill_names if not _prio(n)]
            prefill_names = [n for n in prefill_names if _prio(n)]
            try:
                # Prefills are different-length [1,T] calls -- can't be
                # merged with each other or with the step batch, run each
                # its own (still real work, just not coalescable: they
                # haven't joined the shared per-token cadence yet).
                for n in prefill_names:
                    ids, _ = batch[n]
                    try:
                        logits = await asyncio.to_thread(self.session.prefill, n, ids)
                        tok_id = int(torch.argmax(logits, dim=-1).item())
                    except Exception as exc:  # noqa: BLE001
                        # One hand's failed prefill (e.g. its prompt does not
                        # fit) is that hand's error only -- it used to fail
                        # every other request that happened to share the tick.
                        fut = self._futures.pop(n, None)
                        if fut is not None and not fut.done():
                            fut.set_exception(exc)
                        batch.pop(n, None)
                        continue
                    fut = self._futures.pop(n, None)
                    if fut is not None and not fut.done():
                        fut.set_result(tok_id)
                if step_names:
                    cur = torch.cat([batch[n][0] for n in step_names], dim=0)
                    logits = await asyncio.to_thread(self.session.step, step_names, cur)
                    picked = torch.argmax(logits, dim=-1)
                    for i, n in enumerate(step_names):
                        fut = self._futures.pop(n, None)
                        if fut is not None and not fut.done():
                            fut.set_result(int(picked[i].item()))
                for n in later:
                    ids, _ = batch[n]
                    try:
                        logits = await asyncio.to_thread(self.session.prefill, n, ids)
                        tok_id = int(torch.argmax(logits, dim=-1).item())
                    except Exception as exc:  # noqa: BLE001
                        # One hand's failed prefill (e.g. its prompt does not
                        # fit) is that hand's error only -- it used to fail
                        # every other request that happened to share the tick.
                        fut = self._futures.pop(n, None)
                        if fut is not None and not fut.done():
                            fut.set_exception(exc)
                        batch.pop(n, None)
                        continue
                    fut = self._futures.pop(n, None)
                    if fut is not None and not fut.done():
                        fut.set_result(tok_id)
            except Exception as exc:  # surface to every waiter in this tick, not just one
                for n in list(batch.keys()):
                    fut = self._futures.pop(n, None)
                    if fut is not None and not fut.done():
                        fut.set_exception(exc)
