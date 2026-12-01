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
import warnings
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


LABEL_CAP, FRAME_CAP = 32, 256  # room for a peer's label, and for the note around peers' pieces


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
                 validated_overrides: Any = None, auto_steer: bool | None = None, unified: Any = None,
                 framing: Any = None):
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
        self.authority = None
        # Continuous sharing as one design (shared_mind/unified): the attention gate and the
        # activation bridge at every layer, with directed attention, and the detectors and
        # steering vectors the same file carries. "init" = untrained weights, or a saved file.
        # None: the earlier fixed mix (PERSONA_FUSION).
        self.unified_source = unified if unified is not None else os.environ.get("PERSONA_UNIFIED_WEIGHTS") or None
        self.unified = None
        if auto_steer is None:  # with unified weights, on unless turned off (it needs steering vectors)
            auto_steer = os.environ.get("PERSONA_AUTO_STEER", "1" if self.unified_source is not None else "0") == "1"
        self.auto_steer = bool(auto_steer)
        if self.unified_source is not None:
            if self.reader_source is not None:
                raise ValueError("a peer reader and the unified gate both decide what peers get; name one")
            if self.signal_options is None:
                self.signal_options = {}
        self.detectors = None  # shared_mind.detectors.Detectors, when the unified file carries them
        # Peers read as finished, labelled pieces (shared_mind/framing): True, or Framing options.
        if framing is None:
            framing = os.environ.get("PERSONA_PEER_FRAMING") == "1"
        self.framing_options = ({} if framing is True else dict(framing)) if framing not in (False, None) else None
        if self.framing_options is not None and self.reader_source is not None:
            raise ValueError("a peer reader reads live peers; it cannot be combined with framing")
        self.framing = None
        self._labels: dict = {}  # label text -> each layer's encoded words
        self._label_text: dict[str, str] = {}  # hand name -> what it is called, when the caller says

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
        if self.unified_source is not None and self.unified is None:
            from ..shared_mind.unified import Unified
            self.unified = Unified.load(self.unified_source, model)  # refused before anything is patched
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
            label_cap=LABEL_CAP if self.framing_options is not None else 0,
            **({} if self.framing_options is None else {"static_cap": FRAME_CAP}),
        )
        self._st.mode = "hands"
        if self.framing_options is not None:
            from ..shared_mind.framing import Framing
            tokenizer = getattr(self.hf, "tokenizer", None)
            if tokenizer is None:
                raise ValueError("framing needs the model's tokenizer")
            self.framing = self._st.framing = Framing(tokenizer, **self.framing_options)
            self._labels = {}
        if self.reader_source is not None:
            from ..shared_mind.peer_reader import PeerReader
            self._st.reader = PeerReader.load(model, self.reader_source)
        if self.signal_options is not None:
            from ..shared_mind.signals import Signals
            self.signals = self._st.comm = Signals(self._st, **self.signal_options)
        if self.unified is not None:
            # before static buffers are laid out and any graph is captured
            self._st.gate = self.unified.gate.to(next(model.parameters()).device).eval().requires_grad_(False)
            if self.framing is not None and self.unified_source == "init":
                # The untrained limit protects live reading. Finished, labelled pieces answered
                # better without it, so lobes that read those have none.
                from ..shared_mind.peer_reader import LOBES, lobe_index
                self._st.gate.open_for([lobe_index(x) for x in LOBES if x not in self.framing.live])
        if self.use_cuda_graph:
            # Preallocates buffers in the fixed static layout GraphDecoder
            # needs (same kv() buffers "hands"-mode prompt-fill writes into
            # -- one source of truth, eager prefill and graph-replayed step
            # both read/write the same tensors). Graphs are captured lazily
            # per batch size on first use in step(), not here.
            like = next(self.hf.shared.parameters())
            self._st.enable_static(like.device, like.dtype)
            if self._st.segattn or self._st.reader is not None:
                self._graph = GraphDecoder(self.hf.shared, self._st, max_cached_graphs=self.graph_cache)
            else:
                # A captured graph without the segment kernel scores every reserved slot on every
                # step. Step by step instead, which reads only the words that exist.
                warnings.warn(f"no segment kernel: decoding without the CUDA graph, so that a step "
                              f"does not score all {self._st.total} reserved slots", RuntimeWarning)
        # Activation sharing beyond attention: in-batch layer fusion between
        # all of a persona's rows in a step, and Crossing for its hands outside
        # the step (shared_mind/fusion.py). Installed BEFORE any graph capture
        # so captured graphs include it.
        import os as _os
        if self.unified is not None:
            from ..shared_mind.bridge_live import LiveBridge
            found = self.unified.detectors
            self._fusion = LiveBridge(self, self.hf.shared, self.unified.bridge,
                                      watch=None if found is None or self.signals is None else int(found["layer"]))
        elif self._fusion is None and _os.environ.get("PERSONA_FUSION", "1") != "0":
            from ..shared_mind.fusion import LiveFusion
            self._fusion = LiveFusion(self, self.hf.shared)
        steering = self.steering_source
        if steering is None and self.unified is not None:
            steering = self.unified.steering  # vectors measured on this model, carried by the file
        if steering is not None and self.steering is None:
            # After the sharing hooks, so a requested change is applied to the state the layer ends with.
            from ..shared_mind.steering import Steering
            self.steering = Steering(self, self.hf.shared, steering,
                                     validated=self.validated_overrides)
        if self.unified is not None and self.unified.detectors is not None and self.signals is not None:
            from ..shared_mind.detectors import Detectors
            self.detectors = Detectors(self, self.unified.detectors)
        from ..shared_mind.authority import Authority
        self.authority = Authority(self)
        if self.framing is not None:
            from ..shared_mind.framing import END, NOTE
            self._encode("step_header", self.framing.ids(NOTE))
            self._encode("sep", self.framing.ids(END))
        return self._st

    def _encode(self, region: str, ids: list[int]) -> None:
        """Have the model read ``ids`` alone into ``region`` (framing text, nobody's words).
        Call where the session lock is already held; it is not taken again."""
        st = self._st
        if len(ids) > st.region[region][1]:
            raise RuntimeError(f"{region} is too small for its text ({len(ids)} words)")
        device = next(self.hf.shared.parameters()).device
        mode, target = st.mode, st.target
        try:
            st.mode, st.target, st.length[region] = "prompt", region, 0
            with torch.no_grad():
                self.hf.shared(input_ids=torch.tensor([ids], device=device), use_cache=False,
                               **_last_logits_only())
        finally:
            st.mode, st.target = mode, target

    def _label_hand(self, h: int) -> None:
        """Put the hand's label in its label region (call under the lock, as the hand is claimed)."""
        st = self._st
        st.finished[h] = 0
        if self.framing is None:
            return
        hand = next(n for n, i in self._name_to_hand.items() if i == h)
        name = f"label{h}"
        who = self._label_text.get(hand) or self.framing.label(st.lobes[h], hand)
        start = st.region[name][0]
        made = self._labels.get(who)
        if made is None:
            self._encode(name, self.framing.label_ids(who, LABEL_CAP))
            n = st.length[name]
            if len(self._labels) >= 64:
                del self._labels[next(iter(self._labels))]
            self._labels[who] = (n, {li: (k[:, start:start + n].clone(), v[:, start:start + n].clone())
                                     for li, (k, v) in st.buf.items()})
            return
        n, layers = made
        for li, (k, v) in layers.items():
            st.buf[li][0][:, start:start + n] = k
            st.buf[li][1][:, start:start + n] = v
        st.length[name] = n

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
            if self._fusion is not None:
                self._fusion.close()
                self._fusion = None
            if self._adapters is not None:
                self._adapters.remove()
                self._adapters = None
            if self.steering is not None:
                self.steering.close()
                self.steering = None
            self._st = None
            self._graph = None
            self.signals = None
            self.detectors = None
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
            self._label_hand(h)
            if self.signals is not None:
                self.signals.on_claim(h, name)
            return h

    def label_as(self, name: str, who: str) -> None:
        """What peers are told ``name`` is (a lane: what it works on). Call before it is claimed."""
        if self.framing_options is not None:
            self._label_text[name] = who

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
                self._label_hand(h)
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
                st.finished.pop(h, None)
                self._label_text.pop(name, None)
                if self.framing is not None:
                    st.length[f"label{h}"] = 0
                if self.steering is not None:
                    self.steering.forget(name)
                if self.detectors is not None:
                    self.detectors.forget(name)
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
        try:
            # piece by piece, releasing the model between pieces: no hand reads
            # the region until it is handed out below
            for chunk in _chunks(input_ids):
                with self._lock:
                    mode, target = st.mode, st.target
                    try:
                        st.mode, st.target = "prompt", ctx
                        with torch.no_grad():
                            # Nothing reads this region's next-word scores: score one
                            # position instead of all T (~1 GB at 3.4k tokens).
                            self.hf.shared(input_ids=chunk, use_cache=False, **_last_logits_only())
                    finally:
                        st.mode, st.target = mode, target
        except Exception:
            with self._lock:
                st.length[ctx] = 0
                self._free_ctx.append(ctx)
            raise
        with self._lock:
            # a caller may have given up and removed its hands in the meantime
            hands = [h for n, h in zip(names, hands) if self._name_to_hand.get(n) == h]
            if not hands:
                st.length[ctx] = 0
                self._free_ctx.append(ctx)
                return None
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
        for the last position, [1, V] -- caller argmaxes/samples it.

        Read piece by piece, releasing the model between pieces, so a long
        prompt never stops the hands that are already writing."""
        for piece in self.prompt_pieces(input_ids):
            logits = self.prefill_piece(name, piece)
        return logits

    def prompt_pieces(self, input_ids: torch.Tensor) -> list:
        return list(_chunks(input_ids))

    def prefill_piece(self, name: str, input_ids: torch.Tensor) -> torch.Tensor:
        """Read the next piece of a hand's prompt (see prompt_pieces), in order."""
        with self._lock:
            st = self._st
            h = self._name_to_hand[name]
            st.active = [h]
            at = st.length[f"hand{h}"]
            if self._adapters is not None:
                self._adapters.prepare([st.lobes[h]])
            try:
                with torch.no_grad():
                    # Only the last position's next-word scores are used; the
                    # attention memory for every position is written either way.
                    out = self.hf.shared(input_ids=input_ids, use_cache=False, **_last_logits_only())
            finally:
                if self._adapters is not None:
                    self._adapters.clear()
            self._publish(h, at, input_ids)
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
            before = [st.length[st.write_region(h)] for h in hands] if self.framing is not None else []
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
                    if self.detectors is not None:  # the bridge keeps this step's own states there
                        self.detectors.after_step(hands, names, self._fusion.cur["watch"])
                    if self.auto_steer:
                        self.authority.automatic()
                if self.framing is not None:
                    for h, at, row in zip(hands, before, cur_ids.reshape(len(hands), -1)):
                        self._publish(h, at, row)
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

    def _publish(self, h: int, at: int, ids: torch.Tensor) -> None:
        """Words just written at ``at``: let peers read up to the last finished piece. The
        hand's own prompt is never part of one."""
        st = self._st
        if self.framing is None or st.write_region(h) != f"hand{h}":
            return
        prompt = st.prompt_len.get(h, 0)
        words = ids.reshape(-1).tolist()
        skip = max(prompt - at, 0)
        if skip >= len(words):
            return
        st.finished[h] = self.framing.finished(max(st.finished.get(h, 0), prompt), at + skip, words[skip:])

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
            made = self.signals.direct(hands[issuer], hands[target], hands[source], start, end, kind, **kw)
            if self.framing is not None:  # words someone points at are readable at once
                h = hands[source]
                self._st.finished[h] = max(self._st.finished.get(h, 0), end)
            return made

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


class _Prompt:
    """A prompt being read piece by piece."""

    def __init__(self, name: str, ids, future) -> None:
        self.name, self.ids, self.future = name, ids, future
        self.pieces: list | None = None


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

    Nothing waits longer than it must (the performance requirement "never wait
    unnecessarily"):

    * A prompt is read one piece at a time (HogwildSession.prompt_pieces), and
      the hands already writing step between the pieces. Each round reads one
      piece of the speaker's prompt, makes one batched step, then reads one piece
      of one other waiting prompt, taking those in turn.
    * Before a step the scheduler waits only for the hands that stepped in the
      last round to ask again, and at most debounce_s; once they all have, it
      goes at once.

    priority_names (e.g. {"L"}): a request from one of these names is stepped
    immediately with whoever happens to be pending, and its prompt is read first.
    """

    def __init__(self, session: HogwildSession, *, debounce_s: float = 0.008,
                 priority_names: set[str] | frozenset[str] | None = None):
        self.session = session
        self.debounce_s = debounce_s
        self.priority_names = frozenset(priority_names or ())
        self._priority_pending = False
        self._pending: dict[str, tuple[torch.Tensor, bool]] = {}  # name -> (ids, is_prefill)
        self._futures: dict[str, asyncio.Future] = {}
        self._reading: list[_Prompt] = []     # prompts being read, in turn order
        self._expected: set[str] = set()      # stepped last round and likely to ask again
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

    def _first(self, name: str) -> bool:
        # Physical hand names carry a group prefix ("68.T3.L"): match the
        # role, not the full name.
        return name in self.priority_names or name.rsplit(".", 1)[-1] in self.priority_names

    async def _request(self, hand_name: str, ids: torch.Tensor, *, is_prefill: bool) -> int:
        loop = asyncio.get_event_loop()
        fut = loop.create_future()
        self._futures[hand_name] = fut
        self._pending[hand_name] = (ids, is_prefill)
        if self._first(hand_name):
            self._priority_pending = True
        self._wake.set()
        return await fut

    async def request_prefill(self, hand_name: str, ids: torch.Tensor) -> int:
        """ids: [1, T] prompt tokens. Returns the first generated token id."""
        return await self._request(hand_name, ids, is_prefill=True)

    async def request_step(self, hand_name: str, cur_id: torch.Tensor) -> int:
        """cur_id: [1, 1] current token. Returns the next generated token id."""
        return await self._request(hand_name, cur_id, is_prefill=False)

    async def _gather(self) -> None:
        """Give the hands that just stepped a moment to ask again, and no longer."""
        if self.debounce_s <= 0 or self._priority_pending:
            return
        if not self._expected:  # nothing to go by: let arrivals of this instant join
            if not self._reading:
                await asyncio.sleep(self.debounce_s)
            return
        loop = asyncio.get_event_loop()
        deadline = loop.time() + self.debounce_s
        while not self._expected <= self._pending.keys():
            left = deadline - loop.time()
            if left <= 0 or self._priority_pending or self._stopped:
                return
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), left)
            except asyncio.TimeoutError:
                return

    def _take_prompts(self) -> None:
        for name in [n for n, (_, is_prompt) in self._pending.items() if is_prompt]:
            ids, _ = self._pending.pop(name)
            fut = self._futures.pop(name, None)
            if fut is not None and not fut.done():
                self._reading.append(_Prompt(name, ids, fut))

    async def _read(self, job: "_Prompt") -> None:
        """One piece of one prompt; its first word goes out with the last piece."""
        if job.future.done():  # the caller gave up
            self._reading.remove(job)
            return
        try:
            if job.pieces is None:
                cut = getattr(self.session, "prompt_pieces", None)
                job.pieces = list(cut(job.ids)) if cut is not None else [job.ids]
            read = getattr(self.session, "prefill_piece", None) or self.session.prefill
            logits = await asyncio.to_thread(read, job.name, job.pieces.pop(0))
            word = None if job.pieces else int(torch.argmax(logits, dim=-1).item())
        except Exception as exc:  # noqa: BLE001
            # One hand's failed prompt (e.g. it does not fit) is that hand's
            # error only, never its neighbours'.
            self._reading.remove(job)
            if not job.future.done():
                job.future.set_exception(exc)
            return
        self._reading.remove(job)
        if job.pieces:
            self._reading.append(job)  # to the back: prompts take turns
        elif not job.future.done():
            job.future.set_result(word)
            self._expected.add(job.name)

    async def _step(self) -> None:
        batch = {n: ids for n, (ids, is_prompt) in self._pending.items() if not is_prompt}
        waiting = {}
        for name in batch:
            del self._pending[name]
            waiting[name] = self._futures.pop(name, None)
        # A caller's task can be cancelled after its request was submitted:
        # its future is already done, and stepping its hand would be wasted work.
        names = [n for n in batch if waiting[n] is not None and not waiting[n].done()]
        if not names:
            return
        try:
            logits = await asyncio.to_thread(self.session.step, names, torch.cat([batch[n] for n in names], dim=0))
            picked = torch.argmax(logits, dim=-1)
            for i, n in enumerate(names):
                if not waiting[n].done():
                    waiting[n].set_result(int(picked[i].item()))
                    self._expected.add(n)
        except Exception as exc:  # surface to every waiter in this step, not just one
            for n in names:
                if not waiting[n].done():
                    waiting[n].set_exception(exc)

    async def _loop(self) -> None:
        while not self._stopped:
            if self._reading:
                await asyncio.sleep(0)  # callers just answered ask again first
            else:
                if not self._pending:
                    await self._wake.wait()
                self._wake.clear()
                await self._gather()
            if self._stopped:
                break
            self._priority_pending = False
            self._expected = set()  # refilled by this round's answers
            self._take_prompts()
            first = next((j for j in self._reading if self._first(j.name)), None)
            if first is not None:
                await self._read(first)
                self._take_prompts()
            await self._step()
            self._take_prompts()
            other = next((j for j in self._reading if not self._first(j.name)), None)
            if other is not None:
                await self._read(other)
        for job in self._reading:
            job.future.cancel()
        self._reading = []
        for fut in self._futures.values():
            fut.cancel()
        self._futures, self._pending = {}, {}
