"""Hogwild!-style shared attention for Qwen3 / Qwen3.5 / Qwen3.8 models.

Port of the concurrent attention cache from eqimp/hogwild_llm (arXiv:2504.06261).

Every patched attention layer keeps one preallocated K/V buffer split into regions:
``common`` (shared prompt + finished steps), ``step_header``, ``sep`` and one region per
hand. Keys are stored rotated by their index inside their region, so a region can sit at a
different position for each hand without copying: the query is rotated by
(query position - region start) instead (RoPE is relative). Hand h attends over
[finished history, step_header, the live hands it may attend to, sep, its own step].
Who may attend to whom is shared_mind/sharing_policy.can_attend.

Linear-attention layers (Qwen3.5/3.8) are left alone: each hand keeps its own recurrent
state as one batch row of the model's normal cache.
"""
from __future__ import annotations

import types
import warnings

import torch
import torch.nn.functional as F

from .peer_reader import KINDS, lobe_index
from .sharing_policy import can_attend, is_lane_task
from .unified import gated_softmax


def _rope(x, cos, sin):
    from transformers.models.qwen3.modeling_qwen3 import rotate_half
    dim = cos.shape[-1]
    rot, keep = x[..., :dim], x[..., dim:]
    return torch.cat([rot * cos + rotate_half(rot) * sin, keep], dim=-1)


class SharedAttention:
    """``tasks[h]`` is either a scalar (legacy: ``int | str``, matching by
    plain equality / ``"*"`` as always, sharing the one global ``common``
    region -- every existing direct caller of this class keeps working
    unchanged with ``n_personas=0``) or a 2-tuple ``(persona_id, subtask)``
    (multi-tenant: peer-matching ALSO requires the same ``persona_id``, and
    finished content lands in that persona's OWN ``common{slot}`` region,
    never the shared legacy one and never another persona's). A legacy
    scalar hand and a tuple-scoped hand never peer with each other (their
    persona identities, ``None`` vs a real id, never compare equal), so
    both styles can coexist in one instance safely.

    Persona slots are a second, independently-sized free-list of
    preallocated ``common{p}`` regions (``n_personas`` of them, each
    ``persona_common_cap`` tokens) -- NOT one region per persona ever seen,
    which would grow memory forever; a fixed, reusable pool, same pattern
    HogwildSession already uses for physical hand slots. claim_persona/
    release_persona are reference-counted (one claim per live hand of that
    persona) so a persona's slot is held for exactly as long as it has any
    live hand, then freed for immediate reuse by a different persona --
    this is what keeps GPU memory bounded by the *pool size*, not by how
    many distinct personas have ever connected, while still never
    preallocating a slot per possible/inactive user.

    NOT thread-safe on its own: claim_persona/release_persona mutate plain
    dicts/lists with no lock here, by design matching this class's
    existing pattern (add_hand/remove_hand have never locked here either --
    HogwildSession's self._lock is what makes the whole sequence atomic).
    A caller claiming/releasing personas outside that lock can race.
    """

    # Off unless set before use: a receiver-aware peer reader, directed attention, retained spans.
    reader = comm = peer = gate = None
    n_pins = pin_cap = 0

    framing = None  # set per session (shared_mind/framing)

    def __init__(self, model, n_hands: int, tasks: list | None = None,
                 n_personas: int = 0, persona_common_cap: int = 1024,
                 common_cap: int = 12288, static_cap: int = 256, hand_cap: int = 2048, view_cap: int = 0,
                 n_ctx: int = 0, ctx_cap: int = 0, n_lanes: int = 0, lane_cap: int = 0,
                 n_pins: int = 0, pin_cap: int = 0, label_cap: int = 0):
        lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
        self.rotary = lm.rotary_emb
        self.n = n_hands
        self.n_personas = n_personas
        self.tasks = list(tasks) if tasks is not None else [0] * n_hands
        self.lobes: list = [None] * n_hands  # sharing_policy.lobe_of each live hand
        # Hands whose live region other hands cannot attend to (one-way
        # observers, e.g. a verifier): they still see everyone, nobody sees
        # them, and their content is never promoted to shared history.
        self.unseen: set[int] = set()
        # When True, every live hand of the SAME persona is a mutual peer, whatever lane
        # (task) it belongs to -- all lanes influence one another through attention.
        self.cross_lane = True  # compatibility flag; scoped sharing is unconditional
        self.mode = "prompt"          # "prompt": write to region `target`; "hands": one row per hand
        self.target = "common"
        self.active: list[int] | None = None  # batch row -> hand, when some hands sit out a step
        self.views = view_cap > 0      # per-hand private region for the latest tool result
        self.segattn = False           # set by enable_static
        self.targets: dict[int, str] = {}  # hand -> region its new tokens go to (default: its step)
        # All optional, all off unless set before enable_static / the first step:
        self.gate = None              # unified.Gate: the share of one softmax that peers may take, per layer
        self.framing = None           # framing.Framing: peers read as finished, labelled pieces
        self.finished: dict[int, int] = {}  # hand -> tokens of its region finished-piece readers may see
        self.reader = None            # peer_reader.PeerReader: read live peers beside local attention
        self.comm = None              # signals.Signals: directed attention and coverage
        self.n_pins, self.pin_cap = n_pins, pin_cap if n_pins else 0
        self.pub: dict = {}           # layer -> the reader's translated K/V of the peer block
        self.hidden_in: dict = {}     # layer -> this forward's attention input (static reader path)
        self.peer = None              # this step's peer plan (eager reader path)
        self._persona_slot: dict = {}        # persona_id -> claimed common{p} slot index
        self._persona_refcount: dict = {}    # persona_id -> live-hand count holding that slot
        self._free_persona_slots: list[int] = list(range(n_personas))
        # Shared turn context: the prompt prefix a whole group of hands has in
        # common (the conversation every lobe of one turn reads, the goal
        # every hand of one lane reads) is written ONCE into a ctx{i} region
        # that each of those hands attends to, instead of once per hand.
        # Never promoted to history: the caller re-sends the conversation.
        self.ctx_of: dict[int, str] = {}    # hand -> its group's ctx region
        # Leading tokens of each hand's own region that are prompt, not
        # output: finish_step promotes only what the hand generated.
        self.prompt_len: dict[int, int] = {}
        self._ctx_promoted: set[str] = set()  # ctx regions already copied into history
        # Execution-lane history: finished content of one lane's hands, readable
        # by every hand of the persona while the lane lives. A fixed
        # reference-counted pool, like the persona slots. When the last holder
        # releases a lane its history moves into the persona's own history.
        self._lane_slot: dict = {}       # (persona_id, lane_key) -> slot
        self._lane_refcount: dict = {}
        self._free_lane_slots: list[int] = list(range(n_lanes if lane_cap else 0))
        names = ["common", "step_header", "sep"]
        caps = [common_cap, static_cap, static_cap]
        if n_personas:
            names += [f"common{p}" for p in range(n_personas)]
            caps += [persona_common_cap] * n_personas
        if n_ctx and ctx_cap:
            names += [f"ctx{i}" for i in range(n_ctx)]
            caps += [ctx_cap] * n_ctx
        if n_lanes and lane_cap:
            names += [f"lane{i}" for i in range(n_lanes)]
            caps += [lane_cap] * n_lanes
        names += [f"hand{h}" for h in range(n_hands)]
        caps += [hand_cap] * n_hands
        # retained copies of signalled spans, directly after the hands: together they are the peer block
        names += [f"pin{i}" for i in range(n_pins)]
        caps += [pin_cap] * n_pins
        if self.views:
            names += [f"view{h}" for h in range(n_hands)]
            caps += [view_cap] * n_hands
        if label_cap:  # one label per hand, in front of its words when they are read as a piece
            names += [f"label{h}" for h in range(n_hands)]
            caps += [label_cap] * n_hands
        self.region, start = {}, 0
        for name, cap in zip(names, caps):
            self.region[name] = (start, cap)
            start += cap
        self.total = start
        first = self.region["hand0"][0]
        self.peer_block = (first, n_hands * hand_cap + n_pins * self.pin_cap)  # (start, size)
        self.peer_names = [f"hand{h}" for h in range(n_hands)] + [f"pin{i}" for i in range(n_pins)]
        self.length = {name: 0 for name in names}
        self._cos = self._sin = None
        self.layers, self.buf = [], {}
        for layer in lm.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and getattr(layer, "block_type", "full_attention") == "full_attention":
                cfg = attn.config
                attn._gated = attn.q_proj.out_features == 2 * cfg.num_attention_heads * attn.head_dim
                attn._shared = self
                attn.forward = types.MethodType(_shared_forward, attn)
                self.layers.append(attn)
        self.first, self.last = self.layers[0].layer_idx, self.layers[-1].layer_idx

    # ---- static decode (fixed shapes, CUDA-graph capturable) ----------------------
    def enable_static(self, device, dtype):
        """Allocate every buffer up front so a T=1 decode step has fixed shapes and addresses."""
        cfg = self.layers[0].config
        hd = self.layers[0].head_dim
        for attn in self.layers:
            shape = (cfg.num_key_value_heads, self.total, hd)
            self.buf[attn.layer_idx] = (torch.zeros(shape, device=device, dtype=dtype),
                                        torch.zeros(shape, device=device, dtype=dtype))
        like = self.buf[self.layers[0].layer_idx][0]
        self.cos_sin(self.total, like)
        self.names = list(self.region)
        self.static = {}
        # Fix #2: read only the tokens in use (segattn.py) instead of scoring
        # the whole preallocated buffer. PERSONA_SEGATTN=0 = the dense path.
        import os as _os
        from .segattn import HAVE_TRITON
        # The kernel does the gate, directed attention and coverage itself. With either
        # of those in use it is first checked against the dense computation on this
        # device; if that fails the dense path is used. A peer reader needs the dense path.
        mode = _os.environ.get("PERSONA_SEGATTN", "1")
        self.segattn = (HAVE_TRITON and (device.type == "cuda" or mode == "force") and self.reader is None
                        and mode != "0")
        if self.segattn and (self.gate is not None or self.comm is not None):
            from .segattn import J_MAX, self_check
            try:
                if self.comm is not None and self.comm.M > J_MAX:
                    raise RuntimeError(f"the kernel marks at most {J_MAX} spans per target")
                self_check(device)
            except Exception as exc:  # noqa: BLE001 -- a slower correct step beats a wrong one
                warnings.warn(f"segment attention is off, using the dense path: {exc}", RuntimeWarning)
                self.segattn = False
        self.seg_start = torch.tensor([self.region[nm][0] for nm in self.names], dtype=torch.int32, device=device)

    def static_rows(self, B):
        if B not in self.static:
            dev = self.buf[self.layers[0].layer_idx][0].device
            self.static[B] = dict(
                write=torch.zeros(B, dtype=torch.long, device=dev),
                kpos=torch.zeros(B, dtype=torch.long, device=dev),
                rot=torch.zeros(B, len(self.names), dtype=torch.long, device=dev),
                seglen=torch.zeros(B, len(self.names), dtype=torch.int32, device=dev),
                segstart=torch.zeros(B, len(self.names), dtype=torch.int32, device=dev),
                mask=torch.full((B, 1, 1, self.total), float("-inf"), device=dev))
            if self.gate is not None:
                self.static[B].update(
                    lobe=torch.zeros(B, dtype=torch.long, device=dev),
                    marked=torch.zeros(B, dtype=torch.bool, device=dev))
                if self.segattn:
                    self.static[B]["peer_regions"] = torch.zeros(B, len(self.names), dtype=torch.bool, device=dev)
                else:
                    self.static[B]["theirs"] = torch.zeros(B, 1, 1, self.total, dtype=torch.bool, device=dev)
            if self.comm is not None and self.segattn:
                from .segattn import J_MAX
                shape = (B, len(self.names), J_MAX)
                self.static[B].update(
                    lo=torch.zeros(shape, dtype=torch.int32, device=dev),
                    hi=torch.zeros(shape, dtype=torch.int32, device=dev),
                    beta=torch.zeros(shape, device=dev),
                    cover=torch.zeros(B, len(self.names), len(self.comm.sources), device=dev))
            if self.reader is not None:
                P = self.peer_block[1]
                self.static[B].update(
                    prot=torch.zeros(B, len(self.peer_names), dtype=torch.long, device=dev),
                    pmask=torch.full((B, P), float("-inf"), device=dev),
                    psig=torch.zeros(B, len(KINDS), P, device=dev),
                    send=torch.zeros(B, dtype=torch.long, device=dev),
                    recv=torch.zeros(B, 1, dtype=torch.long, device=dev),
                    pwrite=torch.zeros(B, dtype=torch.long, device=dev))
        return self.static[B]

    def static_plan(self, hands):
        """Fill the static index/mask tensors for this step (call before replaying the graph)."""
        B = len(hands)
        bufs = self.static_rows(B)
        write = torch.zeros(B, dtype=torch.long)
        kpos = torch.zeros(B, dtype=torch.long)
        rot = torch.zeros(B, len(self.names), dtype=torch.long)
        seglen = torch.zeros(B, len(self.names), dtype=torch.int32)
        segstart = torch.zeros(B, len(self.names), dtype=torch.int32)
        mask = None if self.segattn else torch.full((B, self.total), float("-inf"))
        for b, h in enumerate(hands):
            start, cap = self.region[f"hand{h}"]
            j = self.length[f"hand{h}"]
            if j + 1 > cap:
                raise RuntimeError("hand step is too long; raise hand_cap")
            write[b], kpos[b] = start + j, j
            pos, seen = 0, []
            for nm, n, skip in self.layout(h, 1):
                seen.append((nm, pos, n, skip))
                pos += n
            q_pos = pos - 1
            for nm, off, n, skip in seen:
                i = self.names.index(nm)
                # keys are rotated by their index in the region; the visible
                # part starts at index `skip`, placed at view offset `off`
                rot[b, i] = q_pos - (off - skip)
                seglen[b, i] = n
                s0 = self.region[nm][0]
                segstart[b, i] = s0 + skip
                if mask is not None:
                    mask[b, s0 + skip:s0 + skip + n] = 0
        if self.comm is not None and self.segattn:
            self._fused_marks(hands, bufs)
        elif self.comm is not None:
            rows = []
            for b, h in enumerate(hands):
                local = {nm: (self.region[nm][0] + skip, skip, n) for nm, n, skip in self.layout(h, 1)}
                if mask is not None:
                    self._bias(mask[b:b + 1], h, local)
                rows.append(local)
        if self.gate is not None:
            if self.segattn:
                regions = torch.tensor([[self.is_peers(h, nm) for nm in self.names] for h in hands])
                bufs["peer_regions"].copy_(regions, non_blocking=True)
            else:
                theirs = torch.zeros(B, self.total, dtype=torch.bool)
                for b, h in enumerate(hands):
                    for nm, n, skip in self.layout(h, 1):
                        if self.is_peers(h, nm):
                            a = self.region[nm][0] + skip
                            theirs[b, a:a + n] = True
                bufs["theirs"].copy_(theirs[:, None, None], non_blocking=True)
            bufs["lobe"].copy_(torch.tensor([lobe_index(self.lobes[h]) for h in hands]), non_blocking=True)
            bufs["marked"].copy_(torch.tensor([self.marked(h) for h in hands]), non_blocking=True)
        if self.reader is not None:
            peer = self._peer_plan(hands, 1)
            P, off = self.peer_block
            pmask = torch.full((B, off), float("-inf"))
            psig = torch.zeros(B, len(KINDS), off)
            prot = torch.zeros(B, len(self.peer_names), dtype=torch.long)
            for b, h in enumerate(hands):
                for i, nm in enumerate(self.peer_names):
                    if nm not in peer["rows"][b]:
                        continue
                    col, skip, n = peer["rows"][b][nm]
                    a = self.region[nm][0] - P + skip
                    prot[b, i] = self.length[nm]
                    pmask[b, a:a + n] = peer["mask"][b, col:col + n]
                    psig[b, :, a:a + n] = peer["signals"][b, :, col:col + n]
                    if self.comm is not None:
                        rows[b][nm] = (a, skip, n)
            if self.comm is not None:  # coverage is measured in the peer softmax
                rows = [{nm: r[nm] for nm in self.peer_names if nm in r and nm in peer["rows"][b]}
                        for b, r in enumerate(rows)]
            bufs["prot"].copy_(prot, non_blocking=True)
            bufs["pmask"].copy_(pmask, non_blocking=True)
            bufs["psig"].copy_(psig, non_blocking=True)
            bufs["send"].copy_(torch.tensor([lobe_index(self.lobes[h]) for h in hands]), non_blocking=True)
            bufs["recv"].copy_(torch.tensor([[lobe_index(self.lobes[h])] for h in hands]), non_blocking=True)
            bufs["pwrite"].copy_(write - P, non_blocking=True)
        if self.comm is not None and not self.segattn:
            width = self.peer_block[1] if self.reader is not None else self.total
            self.comm.select(hands, rows, width, bufs["write"].device)
        bufs["write"].copy_(write, non_blocking=True)
        bufs["kpos"].copy_(kpos, non_blocking=True)
        bufs["rot"].copy_(rot, non_blocking=True)
        bufs["seglen"].copy_(seglen, non_blocking=True)
        bufs["segstart"].copy_(segstart, non_blocking=True)
        if mask is not None:
            bufs["mask"].copy_(mask[:, None, None], non_blocking=True)
        return bufs

    def _fused_marks(self, hands, bufs) -> None:
        """For the segment kernel: each row's marked spans, by the region and the
        token range inside its visible part, and which regions count as which
        sender for coverage."""
        from .segattn import J_MAX
        shape = (len(hands), len(self.names), J_MAX)
        lo, hi = torch.zeros(shape, dtype=torch.int32), torch.zeros(shape, dtype=torch.int32)
        beta = torch.zeros(shape)
        cover = torch.zeros(len(hands), len(self.names), len(self.comm.sources))
        for b, h in enumerate(hands):
            view = {nm: (n, skip) for nm, n, skip in self.layout(h, 1)}
            for nm, (n, _) in view.items():
                if n and nm in self.comm.sources and nm != f"hand{h}":
                    cover[b, self.names.index(nm), self.comm.sources.index(nm)] = 1
            for slot, region, a, z, bias, *_ in self.comm.marks(h):
                if region in view:
                    n, skip = view[region]
                    first, last = max(a - skip, 0), min(z - skip, n)
                    if first < last:
                        i = self.names.index(region)
                        lo[b, i, slot], hi[b, i, slot], beta[b, i, slot] = first, last, bias
        bufs["lo"].copy_(lo, non_blocking=True)
        bufs["hi"].copy_(hi, non_blocking=True)
        bufs["beta"].copy_(beta, non_blocking=True)
        bufs["cover"].copy_(cover, non_blocking=True)
        self.comm.select_fused(len(hands), bufs["cover"].device)

    def kv(self, attn, like):
        li = attn.layer_idx
        if li not in self.buf:
            shape = (attn.config.num_key_value_heads, self.total, attn.head_dim)
            self.buf[li] = (like.new_zeros(shape), like.new_zeros(shape))
        return self.buf[li]

    def cos_sin(self, n, like):
        if self._cos is None or self._cos.shape[1] < n:
            size = max(n, 2 * (0 if self._cos is None else self._cos.shape[1]), 4096)
            pos = torch.arange(size, device=like.device)[None]
            self._cos, self._sin = self.rotary(like, pos)
        return self._cos[0], self._sin[0]

    def claim_lane(self, task) -> None:
        """One reference on a lane's history region (first holder claims a slot).
        A no-op for non-lane tasks, and when this instance has no lane pool."""
        if not is_lane_task(task) or not (self._lane_slot or self._free_lane_slots):
            return
        if task in self._lane_slot:
            self._lane_refcount[task] += 1
            return
        if not self._free_lane_slots:
            raise RuntimeError("SharedAttention out of lane history slots (raise n_lanes)")
        slot = self._free_lane_slots.pop(0)
        self.length[f"lane{slot}"] = 0
        self._lane_slot[task] = slot
        self._lane_refcount[task] = 1

    def release_lane(self, task) -> None:
        """Drop one reference. The last one moves the lane's history into the
        persona's own history (the mind keeps it) and frees the slot."""
        if task not in self._lane_refcount:
            return
        self._lane_refcount[task] -= 1
        if self._lane_refcount[task] > 0:
            return
        del self._lane_refcount[task]
        slot = self._lane_slot.pop(task)
        name = f"lane{slot}"
        if self.length[name] and task[0] in self._persona_slot:
            self._promote(name, 0, self.length[name], self.common_region_for(task[0]))
        self.length[name] = 0
        self._free_lane_slots.append(slot)

    def history_region_for(self, task):
        """Where a finished hand's content goes: its lane's history, else its
        persona's history, else the legacy common region."""
        persona, _ = self._split_task(task)
        if persona is None:
            return "common"
        if task in self._lane_slot:
            return f"lane{self._lane_slot[task]}"
        return self.common_region_for(persona)

    def history_regions_visible(self, task, lobe) -> list[str]:
        persona, _ = self._split_task(task)
        if persona is None:
            return ["common"]
        if lobe is None:  # an unrecognised hand has no route
            return []
        lanes = [f"lane{i}" for i in sorted(slot for t, slot in self._lane_slot.items() if t[0] == persona)]
        return [self.common_region_for(persona)] + lanes

    def write_region(self, h):
        return self.targets.get(h, f"hand{h}")

    def hand(self, row):
        return self.active[row] if self.active is not None else row

    @staticmethod
    def _split_task(task):
        """Normalizes a tasks[] entry to (persona_id, subtask). A plain
        scalar (legacy, no persona scoping) becomes (None, scalar) -- two
        legacy hands with the same scalar still peer with each other
        exactly as before (None == None), but NEVER with a real
        persona_id, since None never equals a real id."""
        if isinstance(task, tuple):
            return task
        return None, task

    def claim_persona(self, persona_id) -> int:
        """First hand of a persona claims a free common{p} slot; later
        hands of the SAME persona just bump the refcount and reuse it.
        Raises if the persona-slot pool (not the hand-slot pool -- a
        different, independently sized ceiling) is full."""
        if persona_id in self._persona_slot:
            self._persona_refcount[persona_id] += 1
            return self._persona_slot[persona_id]
        if not self._free_persona_slots:
            raise RuntimeError(
                f"SharedAttention out of persona slots (n_personas={self.n_personas})"
            )
        slot = self._free_persona_slots.pop(0)
        self.length[f"common{slot}"] = 0  # reclaim: previous occupant's content is gone
        self._persona_slot[persona_id] = slot
        self._persona_refcount[persona_id] = 1
        return slot

    def release_persona(self, persona_id) -> None:
        """Drops one hand's reference; the slot only returns to the free
        pool once every hand belonging to this persona has released it."""
        if persona_id not in self._persona_refcount:
            return
        self._persona_refcount[persona_id] -= 1
        if self._persona_refcount[persona_id] > 0:
            return
        slot = self._persona_slot.pop(persona_id)
        del self._persona_refcount[persona_id]
        self._free_persona_slots.append(slot)

    def common_region_for(self, persona_id) -> str:
        if persona_id not in self._persona_slot:
            raise RuntimeError(f"persona {persona_id!r} has no claimed common slot")
        return f"common{self._persona_slot[persona_id]}"

    def peers_of(self, h) -> list[int]:
        """The other live hands h may attend to."""
        task_h, lobe_h = self.tasks[h], self.lobes[h]
        return [p for p in range(self.n) if p != h and self.tasks[p] is not None and p not in self.unseen
                and can_attend(task_h, lobe_h, self.tasks[p], self.lobes[p])]

    def _bias(self, mask, h, view) -> None:
        """Add hand h's directed-attention bias to the readable columns of ``mask`` (1, ..., L).
        view: {region: (first column, first token, tokens)}."""
        for _, region, a, z, beta, *_ in self.comm.marks(h):
            if region in view:
                col, first, n = view[region]
                lo, hi = max(a, first), min(z, first + n)
                if lo < hi:
                    mask[..., col + lo - first:col + hi - first] += beta

    def is_peers(self, h: int, region: str) -> bool:
        """Is this region another hand's live words (what the gate limits)? A
        hand's own context, shared history and screens are not."""
        return region.startswith("pin") or (region.startswith("hand") and region != f"hand{h}")

    def marked(self, h: int) -> bool:
        """Does hand h hold an open directed signal?"""
        return self.comm is not None and bool(self.comm.marks(h))

    def _peer_plan(self, hands, T) -> dict:
        """With a reader: what each row reads in the peer softmax.
        regions: [(region, buffer start, width)], rot: per region the sender's length (a peer
        token's position is how long ago it was written), mask [B, P] 0/-inf plus directed bias,
        signals [B, kinds, P], rows[b] = {region: (column, first token, tokens)}."""
        views = []
        for h in hands:
            seen = {}
            for p in self.peers_of(h):
                name = f"hand{p}"
                skip = min(self.prompt_len.get(p, 0), self.length[name])
                if self.length[name] - skip > 0:
                    seen[name] = (skip, self.length[name] - skip)
            for name in (self.comm.pins_for(h) if self.comm is not None else []):
                seen[name] = (0, self.length[name])
            views.append(seen)
        regions, cols, col = [], {}, 0
        for name in self.peer_names:
            width = max((sum(v[name]) for v in views if name in v), default=0)
            if width:
                regions.append((name, self.region[name][0], width))
                cols[name] = col
                col += width
        B = len(hands)
        mask = torch.full((B, col), float("-inf"))
        signals = torch.zeros(B, len(KINDS), col)
        rows = []
        for b, h in enumerate(hands):
            mine = {name: (cols[name] + skip, skip, n) for name, (skip, n) in views[b].items()}
            for c, _, n in mine.values():
                mask[b, c:c + n] = 0
            if self.comm is not None:
                self._bias(mask[b:b + 1], h, mine)
                for _, region, a, z, _, kind, _ in self.comm.marks(h):
                    if region in mine:
                        c, first, n = mine[region]
                        lo, hi = max(a, first), min(z, first + n)
                        if lo < hi:
                            signals[b, kind, c + lo - first:c + hi - first] = 1
            rows.append(mine)
        return {"regions": regions, "rot": [self.length[name] for name, _, _ in regions],
                "mask": mask, "signals": signals, "rows": rows}

    def copy_to_pin(self, h: int, a: int, b: int, pin: int) -> None:
        """Retain hand h's tokens [a, b) in pin{pin} (keys re-rotated to start at index 0)."""
        src, _ = self.region[f"hand{h}"]
        name = f"pin{pin}"
        dst, _ = self.region[name]
        n = b - a
        for li, (k_buf, v_buf) in self.buf.items():
            cos, sin = self.cos_sin(a + 1, k_buf)
            k_buf[:, dst:dst + n] = _rope(k_buf[:, src + a:src + b].clone(), cos[a], -sin[a])
            v_buf[:, dst:dst + n] = v_buf[:, src + a:src + b].clone()
            if li in self.pub:  # the translated copy, under the sender's lobe
                P = self.peer_block[0]
                pk, pv = self.pub[li]
                pk[:, dst - P:dst - P + n] = _rope(pk[:, src - P + a:src - P + b].clone(), cos[a], -sin[a])
                pv[:, dst - P:dst - P + n] = pv[:, src - P + a:src - P + b].clone()
        self.length[name] = n

    def published(self, li: int, like) -> tuple:
        if li not in self.pub:
            shape = (like.shape[0], self.peer_block[1], like.shape[-1])
            self.pub[li] = (like.new_zeros(shape), like.new_zeros(shape))
        return self.pub[li]

    def layout(self, h, T=1):
        """The regions hand h attends over, queried with its own activations.

        Visibility is sharing_policy.can_attend: a hand reads the whole persona.
        Role prompts stay local; private observers and other personas are
        excluded.
        """
        task_h, lobe_h = self.tasks[h], self.lobes[h]
        peers = self.peers_of(h)
        # V: each peer's latest screen sits right before that peer's live step, so L and
        # same-task hands hold the visual state of every tab they can see.
        names = self.history_regions_visible(task_h, lobe_h)
        if h in self.ctx_of:
            names.append(self.ctx_of[h])  # this hand's group's shared prompt prefix, written once
        own = f"hand{h}"
        pieces = self.framing is not None and self.reader is None and lobe_h not in self.framing.live
        seen = {}  # peer region -> tokens this hand may read of it
        if pieces:
            for p in peers:
                seen[f"hand{p}"] = min(self.finished.get(p, 0), self.length[f"hand{p}"])
        framed = {p for p in peers if pieces and seen[f"hand{p}"] > self.prompt_len.get(p, 0)}
        if framed or not pieces:
            names.append("step_header")
        if self.reader is None:  # with a reader, peers are read beside this softmax, not inside it
            for p in peers:
                names += [f"view{p}"] if self.views else []
                if p in framed:
                    names.append(f"label{p}")
                names.append(f"hand{p}")
            names += self.comm.pins_for(h) if self.comm is not None else []
        if framed or not pieces:
            names += ["sep"]
        names += ([f"view{h}"] if self.views else []) + [f"hand{h}"]
        w = self.write_region(h)
        out = []
        for nm in names:
            n = seen[nm] if nm in seen else self.length[nm] + T * (nm == w)  # + own new tokens
            skip = 0
            if nm.startswith("hand") and nm != own:
                # A peer's role instructions are private to that peer: every
                # token it GENERATES stays visible, live, to this hand; the
                # instruction text it was given does not (L read B's and V's
                # instructions as addressed to itself).
                skip = min(self.prompt_len.get(int(nm[4:]), 0), n)
            out.append((nm, n - skip, skip))
        return out

    def decode_plan(self, hands, device, T=1):
        """Per-step plan shared by all layers: regions to read, per-row query rotations, mask."""
        views = []
        for h in hands:
            pos, seen = 0, {}
            for nm, n, skip in self.layout(h, T):
                seen[nm] = (pos, n, skip)
                pos += n
            views.append((pos - 1, seen))
        names = [nm for nm in self.region if any(seen.get(nm, (0, 0, 0))[1] for _, seen in views)]
        regions = [(self.region[nm][0], max(sum(seen.get(nm, (0, 0, 0))[1:]) for _, seen in views)) for nm in names]
        rot = torch.zeros(len(hands), T, len(names), dtype=torch.long)
        mask = torch.full((len(hands), T, sum(n for _, n in regions)), float("-inf"))
        for b, (m, seen) in enumerate(views):
            col = 0
            for i, (nm, (_, width)) in enumerate(zip(names, regions)):
                off, n, skip = seen.get(nm, (0, 0, 0))
                for t in range(T):  # query t sits at m - (T-1-t); own new tokens are causal
                    q_pos = m - (T - 1 - t)
                    if n:
                        rot[b, t, i] = q_pos - (off - skip)
                    vis = n - (T - 1 - t) if nm == self.write_region(hands[b]) else n
                    mask[b, t, col + skip:col + skip + vis] = 0
                col += width
        rows = [{} for _ in hands]
        if self.comm is not None:
            for b, h in enumerate(hands):
                col = 0
                for nm, (_, width) in zip(names, regions):
                    _, n, skip = views[b][1].get(nm, (0, 0, 0))
                    if n:
                        vis = n - (T - 1) if nm == self.write_region(h) else n
                        rows[b][nm] = (col + skip, skip, vis)
                    col += width
                self._bias(mask[b:b + 1], h, rows[b])
        if self.gate is not None and self.reader is None:
            theirs = torch.zeros(len(hands), mask.shape[-1], dtype=torch.bool)
            for b, h in enumerate(hands):
                col = 0
                for nm, (_, width) in zip(names, regions):
                    if self.is_peers(h, nm):
                        theirs[b, col:col + width] = True
                    col += width
            self.gate_plan = (
                theirs.to(device)[:, None, None, None],
                torch.tensor([[lobe_index(self.lobes[h])] for h in hands], device=device),
                torch.tensor([[self.marked(h)] for h in hands], device=device))
        self.peer = self._peer_plan(hands, T) if self.reader is not None else None
        if self.comm is not None:
            if self.peer is not None:  # coverage is measured in the peer softmax
                self.comm.select(hands, self.peer["rows"], self.peer["mask"].shape[1], device)
            else:
                self.comm.select(hands, rows, mask.shape[-1], device)
        if self.peer is not None:
            self.peer = dict(self.peer, mask=self.peer["mask"].to(device), signals=self.peer["signals"].to(device),
                             recv=torch.tensor([lobe_index(self.lobes[h]) for h in hands], device=device))
        return regions, rot.to(device), mask.to(device)[:, None, None]

    def drop_common(self, common_name: str, a: int, b: int):
        """Remove common_name[a:b]; later tokens shift left by b-a (keys
        re-rotated by -(b-a)). common_name is the legacy global "common"
        for a scalar-task hand, or a persona's own "common{slot}" for a
        tuple-scoped hand -- always the SAME region finish_step just wrote
        into, so eviction only ever ages out that one persona's (or the
        legacy pool's) own content, never another persona's."""
        start, _ = self.region[common_name]
        n, d = self.length[common_name], b - a
        if d <= 0:
            return
        for k_buf, v_buf in self.buf.values():
            cos, sin = self.cos_sin(d + 1, k_buf)
            k_buf[:, start + a:start + n - d] = _rope(k_buf[:, start + b:start + n].clone(), cos[d], -sin[d])
            v_buf[:, start + a:start + n - d] = v_buf[:, start + b:start + n].clone()
        self.length[common_name] = n - d

    def finish_step(self, h: int):
        """Move hand h's finished step into ITS OWN shared history (re-
        rotated to its new offset) -- the legacy global "common" for a
        scalar-task hand, or that hand's persona's own "common{slot}" for
        a tuple-scoped hand (common_region_for) -- never any other
        persona's region. If this would overflow that region's cap,
        evicts the OLDEST content in THAT SAME region first (drop_common
        from the front) rather than raising -- a long-lived production
        session accumulates every finished hand's content forever, so
        without this a warm container eventually hits a hard failure on
        every subsequent turn/lane no matter how large the cap is set.
        This bounds each region to a rolling window: ancient finished
        content ages out of this live-attention channel only, it is not
        erased anywhere else (the conversation/B's own memory store are
        unaffected)."""
        common_name = self.history_region_for(self.tasks[h])
        # A group's shared prompt (the turn's conversation) enters history
        # ONCE, right before the first of its hands' content -- so history
        # keeps the old shape (what was asked, then each lobe's framed answer)
        # without the old one-copy-per-lobe duplication. Promoting answers
        # alone made later turns read stale answers as current context.
        ctx = self.ctx_of.get(h)
        if ctx is not None and ctx not in self._ctx_promoted and h not in self.unseen:
            self._ctx_promoted.add(ctx)
            self._promote(ctx, 0, self.length[ctx], common_name)
        src, _ = self.region[f"hand{h}"]
        dst, cap = self.region[common_name]
        # prompt_len (unused by default): leading tokens of the hand's own
        # region to leave out of history.
        p = min(self.prompt_len.pop(h, 0), self.length[f"hand{h}"])
        n, c = self.length[f"hand{h}"] - p, self.length[common_name]
        if n <= 0:
            self.length[f"hand{h}"] = 0
            return
        if n > cap:
            raise RuntimeError(
                f"hand{h}'s finished content ({n} tokens) alone exceeds "
                f"{common_name}'s cap ({cap}); raise that cap or hand_cap"
            )
        if c + n > cap:
            self.drop_common(common_name, 0, c + n - cap)
            c = self.length[common_name]
        if self.framing is not None and self.length.get(f"label{h}", 0):
            # in history the words keep their label, so a later reader knows whose they were
            m = self.length[f"label{h}"]
            if n + m <= cap:
                self._promote(f"label{h}", 0, m, common_name)
                if self.length[common_name] + n > cap:
                    self.drop_common(common_name, 0, self.length[common_name] + n - cap)
                c = self.length[common_name]
        # Keys are stored rotated by their index in their region: token i of
        # the hand (rotated by i) lands at c + (i - p), so shift by c - p.
        d = c - p
        for k_buf, v_buf in self.buf.values():
            cos, sin = self.cos_sin(abs(d) + 1, k_buf)
            seg = k_buf[:, src + p:src + p + n].clone()
            k_buf[:, dst + c:dst + c + n] = _rope(seg, cos[abs(d)], sin[abs(d)] if d >= 0 else -sin[abs(d)])
            v_buf[:, dst + c:dst + c + n] = v_buf[:, src + p:src + p + n]
        self.length[common_name] += n
        self.length[f"hand{h}"] = 0

    def _promote(self, region: str, a: int, b: int, common_name: str) -> None:
        """Append region[a:b] to common_name (re-rotated to its new offset),
        evicting the oldest history first if needed. Leaves ``region`` as is."""
        src, _ = self.region[region]
        dst, cap = self.region[common_name]
        n, c = b - a, self.length[common_name]
        if n <= 0:
            return
        if n > cap:  # keep the most recent part that fits
            a, n = b - cap, cap
        if c + n > cap:
            self.drop_common(common_name, 0, c + n - cap)
            c = self.length[common_name]
        d = c - a
        for k_buf, v_buf in self.buf.values():
            cos, sin = self.cos_sin(abs(d) + 1, k_buf)
            seg = k_buf[:, src + a:src + a + n].clone()
            k_buf[:, dst + c:dst + c + n] = _rope(seg, cos[abs(d)], sin[abs(d)] if d >= 0 else -sin[abs(d)])
            v_buf[:, dst + c:dst + c + n] = v_buf[:, src + a:src + a + n]
        self.length[common_name] += n


def _shared_forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                    past_key_values=None, **kwargs):
    st: SharedAttention = self._shared
    B, T, _ = hidden_states.shape
    hd = self.head_dim
    if self._gated:  # Qwen3.5/3.8 output gate
        q, gate = torch.chunk(self.q_proj(hidden_states).view(B, T, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, T, -1)
    else:  # dense Qwen3
        q, gate = self.q_proj(hidden_states), None
    q = self.q_norm(q.reshape(B, T, -1, hd)).transpose(1, 2)               # [B, H, T, D]
    k = self.k_norm(self.k_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)        # [B, Hkv, T, D]
    k_buf, v_buf = st.kv(self, k)
    if st.mode == "static":
        if st.reader is not None or st.gate is not None:
            st.hidden_in[self.layer_idx] = hidden_states
        return _static_attend(self, st, q, k, v, k_buf, v_buf, gate, B)
    cos, sin = st.cos_sin(st.total, k)
    if st.mode == "prompt":
        start, cap = st.region[st.target]
        n0 = st.length[st.target]
        if n0 + T > cap:
            raise RuntimeError(f"region {st.target} is full")
        k_buf[:, start + n0:start + n0 + T] = _rope(k[0], cos[n0:n0 + T], sin[n0:n0 + T])
        v_buf[:, start + n0:start + n0 + T] = v[0]
        n = n0 + T
        qr = _rope(q[:1], cos[n0:n], sin[n0:n])
        mask = torch.arange(n, device=q.device)[None, :] <= torch.arange(n0, n, device=q.device)[:, None]
        o = F.scaled_dot_product_attention(qr, k_buf[None, :, start:start + n], v_buf[None, :, start:start + n],
                                           attn_mask=mask, scale=self.scaling, enable_gqa=True)
        out = o.expand(B, -1, -1, -1)
        if self.layer_idx == st.last:
            st.length[st.target] += T
    else:
        hands = [st.hand(r) for r in range(B)]
        for r, h in enumerate(hands):
            start, cap = st.region[st.write_region(h)]
            j = st.length[st.write_region(h)]
            if j + T > cap:
                raise RuntimeError(f"{st.write_region(h)} is full")
            k_buf[:, start + j:start + j + T] = _rope(k[r], cos[j:j + T], sin[j:j + T])
            v_buf[:, start + j:start + j + T] = v[r]
            if st.reader is not None and st.reader.has(self.layer_idx) and st.write_region(h) in st.peer_names:
                at = start + j - st.peer_block[0]
                pk, pv = st.published(self.layer_idx, k_buf)
                sender = torch.full((T,), lobe_index(st.lobes[h]), device=k.device)
                tk, tv = st.reader.translate(self.layer_idx, k[r], v[r], sender)
                pk[:, at:at + T] = _rope(tk, cos[j:j + T], sin[j:j + T])
                pv[:, at:at + T] = tv
        if self.layer_idx == st.first:
            st.plan = st.decode_plan(hands, q.device, T)
        regions, rot, mask = st.plan
        Hkv, G, S = k_buf.shape[0], q.shape[1] // k_buf.shape[0], len(regions)
        qt = q.transpose(1, 2)[:, :, None].expand(-1, -1, S, -1, -1)              # [B, T, S, H, D]
        qr = _rope(qt, cos[rot][:, :, :, None], sin[rot][:, :, :, None]).reshape(B, T, S, Hkv, G, hd)
        scores = [torch.einsum("btkgd,kld->bkgtl", qr[:, :, i], k_buf[:, s:s + n])
                  for i, (s, n) in enumerate(regions)]
        logits = torch.cat(scores, -1).float() * self.scaling + mask
        if st.gate is not None and st.reader is None:
            theirs, lobe, marked = st.gate_plan
            limit = st.gate.limit(self.layer_idx, hidden_states, lobe, marked)      # [B, T]
            limit = limit[:, None, None, :, None]
            # reading a prompt: a few words at a time, so the working memory stays small
            p = torch.cat([gated_softmax(logits[..., a:a + 16, :], theirs, limit[..., a:a + 16, :]).to(v.dtype)
                           for a in range(0, T, 16)], -2)
        else:
            p = torch.softmax(logits, -1).to(v.dtype)
        out, o = 0, 0
        for s, n in regions:
            out = out + torch.einsum("bkgtl,kld->bkgtd", p[..., o:o + n], v_buf[:, s:s + n])
            o += n
        out = out.reshape(B, -1, T, hd)
        if st.comm is not None and st.reader is None:
            st.comm.observe(self.layer_idx, p.float().mean((1, 2))[:, -1])
        extra = None
        if st.reader is not None and st.reader.has(self.layer_idx) and st.peer["regions"]:
            extra = _peer_attend(self, st, q, hidden_states, cos, sin)
        if self.layer_idx == st.last:
            for h in hands:
                st.length[st.write_region(h)] += T
    out = out.transpose(1, 2).reshape(B, T, -1)
    if st.mode != "prompt" and extra is not None:
        out = out + extra.to(out.dtype)
    if gate is not None:
        out = out * torch.sigmoid(gate)
    return self.o_proj(out), None


def _peer_attend(self, st, q, hidden, cos, sin):
    """The reader's second softmax, over the permitted peers (eager path)."""
    li, reader, plan = self.layer_idx, st.reader, st.peer
    B, _, T, hd = q.shape
    pk, pv = st.published(li, st.buf[li][0])
    Hkv, G = pk.shape[0], q.shape[1] // pk.shape[0]
    recv = plan["recv"][:, None].expand(B, T)
    qq = reader.query(li, q, recv)                                                  # [B, H, T, D]
    qt = qq.transpose(1, 2)
    P = st.peer_block[0]
    scores, values = [], []
    for (name, start, width), turn in zip(plan["regions"], plan["rot"]):
        qr = _rope(qt, cos[turn], sin[turn]).reshape(B, T, Hkv, G, hd)
        keys = pk[:, start - P:start - P + width]
        scores.append(torch.einsum("btkgd,kld->bkgtl", qr, keys.float()))
        values.append(pv[:, start - P:start - P + width])
    scores = torch.cat(scores, -1) * self.scaling + plan["mask"][:, None, None, None]
    out, p = reader.combine(li, qq, scores, values, hidden, recv, plan["signals"])
    if st.comm is not None:
        st.comm.observe(li, p.mean(1)[:, -1])
    return out


def _static_attend(self, st, q, k, v, k_buf, v_buf, gate, B):
    """T=1 decode over the full preallocated buffer; only fixed-shape tensor ops (graph-safe)."""
    bufs = st.static[B]
    hd = self.head_dim
    cos, sin = st._cos[0], st._sin[0]
    kr = _rope(k[:, :, 0], cos[bufs["kpos"]][:, None], sin[bufs["kpos"]][:, None])   # [B, Hkv, D]
    k_buf.index_copy_(1, bufs["write"], kr.transpose(0, 1))
    v_buf.index_copy_(1, bufs["write"], v[:, :, 0].transpose(0, 1))
    Hkv = k_buf.shape[0]
    G = q.shape[1] // Hkv
    R = len(st.names)
    extra = None
    if st.reader is not None and st.reader.has(self.layer_idx):
        extra = _static_peers(self, st, q, k, v, bufs, cos, sin, B)
    qt = q[:, :, 0][:, None].expand(-1, R, -1, -1)                                     # [B, R, H, D]
    rot = bufs["rot"]
    if st.segattn:
        from .segattn import seg_attend
        qr = _rope(qt, cos[rot][:, :, None], sin[rot][:, :, None])                       # [B, R, H, D]
        kw = {}
        if st.gate is not None:
            kw["theirs"] = bufs["peer_regions"]
            kw["limit"] = st.gate.limit(self.layer_idx, st.hidden_in[self.layer_idx][:, 0], bufs["lobe"],
                                        bufs["marked"])
        if st.comm is not None:
            kw["spans"] = (bufs["lo"], bufs["hi"], bufs["beta"])
            kw["masses"] = self.layer_idx in st.comm.probe
        out = seg_attend(qr, k_buf, v_buf, bufs["segstart"], bufs["seglen"], self.scaling, **kw)
        if kw.get("masses"):
            out, region, span = out
            st.comm.observe_fused(self.layer_idx, region, span, bufs["cover"])
        out = out.reshape(B, 1, -1)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out), None
    qr = _rope(qt, cos[rot][:, :, None], sin[rot][:, :, None]).reshape(B, R, Hkv, G, hd)
    scores = torch.cat([torch.einsum("bkgd,kld->bkgl", qr[:, i], k_buf[:, s:s + n])
                        for i, (s, n) in enumerate(st.region[nm] for nm in st.names)], -1)
    logits = scores.float() * self.scaling + bufs["mask"]
    if st.gate is not None and st.reader is None:
        limit = st.gate.limit(self.layer_idx, st.hidden_in[self.layer_idx][:, 0], bufs["lobe"], bufs["marked"])
        p = gated_softmax(logits, bufs["theirs"], limit[:, None, None, None]).to(v.dtype)
    else:
        p = torch.softmax(logits, -1).to(v.dtype)                                    # [B, Hkv, G, L]
    out = torch.einsum("bkgl,kld->bkgd", p, v_buf).reshape(B, 1, -1)
    if st.comm is not None and st.reader is None:
        st.comm.observe(self.layer_idx, p.float().mean((1, 2)))
    if extra is not None:
        out = out + extra.to(out.dtype)
    if gate is not None:
        out = out * torch.sigmoid(gate)
    return self.o_proj(out), None


def _static_peers(self, st, q, k, v, bufs, cos, sin, B):
    """Publish this step's tokens, then read the whole peer block under the static peer mask
    (fixed shapes). Rows with nothing to read get nothing: all their attention goes to the sink."""
    li, reader = self.layer_idx, st.reader
    pk, pv = st.published(li, st.buf[li][0])
    # read first: a peer's token written in this same step is not yet visible
    Hkv, G, hd = pk.shape[0], q.shape[1] // pk.shape[0], q.shape[-1]
    qq = reader.query(li, q, bufs["recv"])                                           # [B, H, 1, D]
    S = len(st.peer_names)
    qt = qq[:, :, 0][:, None].expand(-1, S, -1, -1)
    turn = bufs["prot"]
    qr = _rope(qt, cos[turn][:, :, None], sin[turn][:, :, None]).reshape(B, S, Hkv, G, hd)
    P = st.peer_block[0]
    scores = torch.cat([torch.einsum("bkgd,kld->bkgl", qr[:, i], pk[:, s - P:s - P + n].float())
                        for i, (s, n) in enumerate(st.region[nm] for nm in st.peer_names)], -1)
    scores = (scores * self.scaling + bufs["pmask"][:, None, None])[:, :, :, None]
    hidden = st.hidden_in[li]
    out, p = reader.combine(li, qq, scores, [pv], hidden, bufs["recv"], bufs["psig"])
    if st.comm is not None:
        st.comm.observe(li, p.mean(1)[:, -1])
    tk, tv = reader.translate(li, k[:, :, 0].transpose(0, 1), v[:, :, 0].transpose(0, 1), bufs["send"])
    pos = bufs["kpos"]
    tk = _rope(tk.transpose(0, 1), cos[pos][:, None], sin[pos][:, None])              # [B, Hkv, D]
    pk.index_copy_(1, bufs["pwrite"], tk.transpose(0, 1))
    pv.index_copy_(1, bufs["pwrite"], tv)
    return out


class GraphDecoder:
    """CUDA-graph replay of one T=1 shared decode step, one graph per batch size.

    Under real multi-group concurrency (several groups/lanes sharing one
    HogwildSession, their steps coalesced by HogwildScheduler into whatever
    combination of hands happens to be ready at a given tick), the coalesced
    batch size B is NOT a small fixed set -- it can be any sum of however
    many groups' hands land in the same tick. A naive "capture a new graph
    for every B we've ever seen" cache grows without bound, and each
    capture's CUDA-graph private memory pool is never freed on its own
    (confirmed live: OOM'd a single 80GB GPU after only a handful of
    distinct B values, with the model's own ~64GB of weights leaving very
    little headroom). max_cached_graphs bounds this with real LRU eviction
    -- the evicted graph's CUDAGraph/ids/out tensors are dropped and
    torch.cuda.empty_cache() is called before capturing the next one, so
    memory actually comes back instead of accumulating forever.
    """

    def __init__(self, model, st: SharedAttention, *, max_cached_graphs: int = 4):
        self.model, self.st = model, st
        self.max_cached_graphs = max_cached_graphs
        self.graphs: dict = {}  # B -> (graph, ids, out); insertion order == LRU order
        import threading
        self._lock = threading.Lock()

    def _capture(self, B):
        if len(self.graphs) >= self.max_cached_graphs:
            oldest_B = next(iter(self.graphs))
            del self.graphs[oldest_B]
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        dev = self.st.buf[self.st.layers[0].layer_idx][0].device
        ids = torch.zeros(B, 1, dtype=torch.long, device=dev)
        mode, self.st.mode = self.st.mode, "static"
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        # no_grad: without it every captured graph keeps autograd's saved activations (and the
        # logits' grad_fn) alive for as long as the graph is cached -- tens of GB per graph at
        # large attention lengths, which is what OOM'd the GPU after a few lanes.
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(2):
                self.model(input_ids=ids, use_cache=False)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            out = self.model(input_ids=ids, use_cache=False).logits[:, -1]
        self.st.mode = mode
        self.graphs[B] = (g, ids, out)

    def step(self, hands, tokens):
        """Decode one token for each hand in ``hands``; returns logits [B, V] (valid until next step)."""
        B = len(hands)
        with self._lock:
            self.st.static_plan(hands)
            if B not in self.graphs:
                self._capture(B)
                self.st.static_plan(hands)
            else:
                self.graphs[B] = self.graphs.pop(B)  # bump to most-recently-used
            g, ids, out = self.graphs[B]
            ids.copy_(torch.as_tensor(tokens, dtype=torch.long).view(B, 1), non_blocking=True)
            g.replay()
            for h in hands:
                self.st.length[f"hand{h}"] += 1
            return out.clone()  # buffer is reused by the next replay/eviction
