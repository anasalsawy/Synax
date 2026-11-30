"""A differentiable forward through the engine's own two sharing channels.

The live engine writes attention memory in place under no_grad, so it cannot be
trained through. This forward computes the same numbers with gradients, and
takes every sharing decision from the engine itself:

  attention   SharedAttention.decode_plan / layout (who reads whom, which
              prompt tokens stay private, where each key sits and how the query
              is rotated for it) -- the engine's own functions, called with the
              region lengths the engine would have at that moment
  activation  fusion._cross_mix (or the blend the caller gives, installed in the
              live engine the same way) over a mask built from
              sharing_policy.can_inject, at the chosen layers, on decode steps

With ``unified`` (shared_mind/unified), attention is gated as the engine gates it
(the engine's own decode_plan says which keys are peers') and activation goes
through the bridge instead of the fixed mix.

tests/test_comprehension.py holds it to the live engine's logits, and
tests/test_unified.py does for the unified weights.

Not covered: Crossing (the secondary signal from hands outside a step; every
example keeps all live hands in the step), promotion of a hand while others are
mid-step, and the CUDA-graph / Triton paths (same math, checked on GPU
separately).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from synax.brains.model import _hf_layer_modules
from synax.shared_mind.attention import SharedAttention, _rope
from synax.shared_mind.fusion import _cross_mix
from synax.shared_mind.peer_reader import KINDS, lobe_index
from synax.shared_mind.sharing_policy import can_inject, lobe_of
from synax.shared_mind.signals import Signals
from synax.shared_mind.unified import gated_softmax

PERSONA = 1
FUSE_SCALE = 0.35  # the engine's default (PERSONA_FUSE_SCALE)


@dataclass
class Row:
    """One hand. ``name`` decides its lobe; ``lane`` its task. ``output`` is
    what it generates; ``prompt`` is private to it."""
    name: str
    prompt: list[int]
    output: list[int]
    lane: str = "*"


@dataclass
class Episode:
    finished: list[Row]   # already done: their output sits in the persona's history
    live: list[Row]       # live hands; live[-1] is the receiver
    lead: int = 0         # decode steps the senders take before the receiver joins
    hidden: bool = False  # experiment only: the senders cannot be attended to (pass to Plan as rows)


class Plan:
    """Token-level tables for one episode: what each token reads (attention) and
    which tokens are mixed together at each decode step (activation)."""

    def __init__(self, st: SharedAttention, ep: Episode, *, attention: bool = True, activation: bool = True,
                 hidden: frozenset = frozenset(), directives: tuple = ()):
        """``hidden``: live rows no other hand attends to (their activation routes stay as they are).
        Used only for the experiment's activation-only items.
        ``directives``: (issuer row, target row, source row, first word, end word, kind): directed attention,
        issued by the engine's own Signals as soon as the source has written those output words."""
        n = len(ep.live)
        if n > st.n:
            raise ValueError("more live hands than hand slots")
        st.length = {name: 0 for name in st.region}
        st._persona_slot, st._persona_refcount = {}, {}
        st._free_persona_slots = list(range(st.n_personas))
        st.tasks, st.lobes, st.prompt_len = [None] * st.n, [None] * st.n, {}
        st.claim_persona(PERSONA)
        if directives:
            st.comm = Signals(st)
        else:
            st.comm = None
        pending = list(directives)
        self.bias: dict[tuple[int, int], float] = {}      # (query token, key token) -> directed bias
        self.peer_reads: dict[int, list] = {}             # query token -> [(rotation, [(key, bias, kind)])]
        self.lobe_of_token: dict[int, int] = {}
        peers_keys: dict[int, list[int]] = {}             # query token -> keys the gate limits
        marked: set[int] = set()                          # query tokens written under an open signal
        ids: list[int] = []
        key_rot: list[int] = []        # rotation of each token's stored key = index in its region
        bufmap: dict[int, int] = {}    # buffer slot -> token
        common = st.common_region_for(PERSONA)
        # Rotations are relative, so every one is shifted by BASE: a finished
        # hand's prompt would otherwise sit at a negative position.
        base = st.total
        self.reads: dict[int, tuple[list[int], list[list[int]]]] = {}
        for row in ep.finished:
            # what the hand read while it ran: its own prompt and words
            p, c = len(row.prompt), st.length[common]
            mine = []
            for k, tok in enumerate(row.prompt + row.output):
                t = len(ids)
                ids.append(tok)
                key_rot.append(base + c - p + k)
                mine.append(t)
                self.lobe_of_token[t] = lobe_index(lobe_of(row.name))
                self.reads[t] = ([base + c - p + k], [list(mine)])
            # its words (never its prompt) now sit in the persona's history
            for t in mine[p:]:
                bufmap[st.region[common][0] + st.length[common]] = t
                st.length[common] += 1
        for h, row in enumerate(ep.live):
            st.tasks[h], st.lobes[h] = (PERSONA, row.lane), lobe_of(row.name)
            st.prompt_len[h] = len(row.prompt)
            if st.comm is not None:
                st.comm.on_claim(h, row.name)
        self.steps: list[tuple[list[int], torch.Tensor]] = []  # (token per row, mix mask)
        self.positions: list[list[int]] = [[] for _ in ep.live]  # row -> its tokens, in order
        done = [0] * n  # output tokens each row has fed
        unreadable: set[int] = set()  # tokens of hidden rows

        def forward(hands: list[int], new: list[list[int]]) -> list[list[int]]:
            T = len(new[0])
            st.active = hands
            written = []
            for h, toks in zip(hands, new):
                name = f"hand{h}"
                start, mine = st.length[name], []
                for k, tok in enumerate(toks):
                    t = len(ids)
                    ids.append(tok)
                    key_rot.append(base + start + k)
                    bufmap[st.region[name][0] + start + k] = t
                    mine.append(t)
                    self.positions[h].append(t)
                    if h in hidden:
                        unreadable.add(t)
                    self.lobe_of_token[t] = lobe_index(st.lobes[h])
                written.append(mine)
            for d in list(pending):
                issuer, target, source, a, z, kind = d
                p = st.prompt_len[source]
                if st.length[f"hand{source}"] >= p + z:
                    st.comm.direct(issuer, target, source, p + a, p + z, kind)
                    pending.remove(d)
            regions, rot, mask = st.decode_plan(hands, torch.device("cpu"), T)
            for b, h in enumerate(hands):
                for t, token in enumerate(written[b]):
                    seen, rots, col = [], [], 0
                    readable = torch.isfinite(mask[b, 0, 0, t]).tolist()
                    extra = mask[b, 0, 0, t].tolist()
                    turn = rot[b, t].tolist()
                    for i, (start, width) in enumerate(regions):
                        mine_here = []
                        for off in range(width):
                            if readable[col + off]:
                                key = bufmap[start + off]
                                own = key in self.positions[h]
                                if own or (attention and key not in unreadable):
                                    mine_here.append(key)
                                    if extra[col + off]:
                                        self.bias[(token, key)] = extra[col + off]
                        if mine_here:
                            rots.append(base + turn[i])
                            seen.append(mine_here)
                        col += width
                    self.reads[token] = (rots, seen)
                    if st.gate is not None and st.reader is None:
                        theirs = st.gate_plan[0][b, 0, 0, 0].tolist()
                        col, keys = 0, []
                        for start, width in regions:
                            keys += [bufmap[start + off] for off in range(width)
                                     if theirs[col + off] and readable[col + off]]
                            col += width
                        mine_set = {k for part in seen for k in part}
                        peers_keys[token] = [k for k in keys if k in mine_set]
                        if bool(st.gate_plan[2][b, 0]):
                            marked.add(token)
                    if st.reader is not None and attention:
                        self.peer_reads[token] = self._peers(st, st.peer, b, base, bufmap, unreadable)
            for h, toks in zip(hands, new):
                st.length[f"hand{h}"] += len(toks)
            return written

        receiver = n - 1
        order = list(range(n - 1)) if ep.lead else list(range(n))
        for h in order:
            forward([h], [ep.live[h].prompt])

        def step(hands: list[int]) -> None:
            toks = [[ep.live[h].output[done[h]]] for h in hands]
            written = forward(hands, toks)
            for h in hands:
                done[h] += 1
            B = len(hands)
            mix = torch.full((B, B), float("-inf"))
            for a in range(B):
                mix[a, a] = 0.0
                for b in range(B):
                    sender, to = hands[b], hands[a]
                    if a != b and activation and can_inject(
                            st.tasks[sender], st.lobes[sender], st.tasks[to], st.lobes[to]):
                        mix[a, b] = 0.0
            self.steps.append(([w[0] for w in written], mix))

        if ep.lead:
            for _ in range(ep.lead):
                step(list(range(receiver)))
            forward([receiver], [ep.live[receiver].prompt])
        # lockstep: the receiver feeds all but its last token (that one is only predicted)
        for _ in range(len(ep.live[receiver].output) - 1):
            hands = [h for h in range(n) if done[h] < len(ep.live[h].output)]
            if hands != list(range(n)):
                raise ValueError("a sender ran out of tokens while the receiver was still generating")
            step(hands)
        self.ids = torch.tensor([ids])
        self.key_rot = torch.tensor(key_rot)
        self.names = {t: row.name for h, row in enumerate(ep.live) for t in self.positions[h]}
        base_t = 0
        for row in ep.finished:
            for k in range(len(row.prompt) + len(row.output)):
                self.names[base_t + k] = row.name
            base_t += len(row.prompt) + len(row.output)
        self.receiver_tokens = self.positions[receiver]
        self.receiver_prompt = len(ep.live[receiver].prompt)
        if pending:
            raise ValueError("a directive's words were never written")
        self._tables(len(ids))
        N = len(ids)
        self.theirs = torch.zeros(N, N, dtype=torch.bool)
        for q, keys in peers_keys.items():
            self.theirs[q, keys] = True
        self.marked = torch.tensor([t in marked for t in range(N)])

    @staticmethod
    def _peers(st, plan, b, base, bufmap, unreadable) -> list:
        """What the engine's peer plan lets row b read: per sender, its rotation and tokens."""
        out = []
        col = 0
        for (name, start, width), turn in zip(plan["regions"], plan["rot"]):
            keys = []
            for off in range(width):
                value = float(plan["mask"][b, col + off])
                if value != float("-inf") and bufmap[start + off] not in unreadable:
                    marked = plan["signals"][b, :, col + off].nonzero().flatten().tolist()
                    keys.append((bufmap[start + off], value, marked))
            if keys:
                out.append((base + turn, keys))
            col += width
        return out

    def _tables(self, N: int) -> None:
        S = max((len(r) for r, _ in self.reads.values()), default=1)
        self.slot = torch.full((N, N), -1, dtype=torch.long)
        self.rot = torch.zeros(N, S, dtype=torch.long)
        for q, (rots, seen) in self.reads.items():
            for s, (r, keys) in enumerate(zip(rots, seen)):
                self.rot[q, s] = r
                self.slot[q, keys] = s
        self.local_bias = None
        if self.bias:
            self.local_bias = torch.zeros(N, N)
            for (q, k), value in self.bias.items():
                self.local_bias[q, k] = value
        self.peer_slot = None
        if self.peer_reads:
            P = max((len(r) for r in self.peer_reads.values()), default=1) or 1
            self.peer_slot = torch.full((N, N), -1, dtype=torch.long)
            self.peer_rot = torch.zeros(N, P, dtype=torch.long)
            self.peer_bias = torch.zeros(N, N)
            self.peer_signals = torch.zeros(N, len(KINDS), N)
            for q, sources in self.peer_reads.items():
                for s, (turn, keys) in enumerate(sources):
                    self.peer_rot[q, s] = turn
                    for key, value, kinds in keys:
                        self.peer_slot[q, key] = s
                        self.peer_bias[q, key] = value
                        for kind in kinds:
                            self.peer_signals[q, kind, key] = 1
        self.token_lobes = torch.tensor([self.lobe_of_token.get(t, 0) for t in range(N)])


class ChannelModel:
    """The frozen model with both channels differentiable. ``close()`` restores it."""

    def __init__(self, model, *, n_hands: int = 4, cap: int = 512, fuse_scale: float = FUSE_SCALE,
                 layers=None, mix=_cross_mix, save_memory: bool = False, reader=None, unified=None):
        """``layers``: where activations are mixed (None = every layer, as the engine does).
        ``save_memory`` recomputes each layer's attention during the backward pass instead of keeping it."""
        lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
        attns = [layer.self_attn for layer in lm.layers
                 if getattr(layer, "block_type", "full_attention") == "full_attention"]
        self._orig = [(a, a.forward) for a in attns]
        self.model, self.fuse_scale, self.plan = model, fuse_scale, None
        self.mix, self.save_memory = mix, save_memory
        self.st = SharedAttention(model, n_hands=n_hands, n_personas=1, persona_common_cap=cap,
                                  common_cap=8, static_cap=8, hand_cap=cap, n_pins=4, pin_cap=32)
        self.st.reader = reader  # a PeerReader: peers are read beside local attention, with gradients
        if unified is not None and reader is not None:
            raise ValueError("a peer reader and the unified gate both decide what peers get; name one")
        self.unified = unified
        self.st.gate = None if unified is None else unified.gate
        for attn in attns:
            attn.forward = self._attention(attn)
        modules = _hf_layer_modules(model)
        self.layers = tuple(range(len(modules))) if layers is None else tuple(layers)
        hook = self._mix if unified is None else None
        self._hooks = [modules[i].register_forward_hook(hook or functools.partial(self._bridge, i))
                       for i in self.layers]

    def close(self) -> None:
        for attn, forward in self._orig:
            attn.forward = forward
        for h in self._hooks:
            h.remove()

    def _attention(self, attn):
        def forward(hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
            N, hd = hidden_states.shape[1], attn.head_dim
            x = hidden_states
            q = attn.q_norm(attn.q_proj(x).view(1, N, -1, hd))[0]                  # [N, H, D]
            k = attn.k_norm(attn.k_proj(x).view(1, N, -1, hd))[0].transpose(0, 1)  # [Hkv, N, D]
            v = attn.v_proj(x).view(1, N, -1, hd)[0].transpose(0, 1)
            read = functools.partial(self._read, attn, self.plan)
            if self.save_memory and torch.is_grad_enabled() and q.requires_grad:
                out = checkpoint(read, q, k, v, x, use_reentrant=False)
            else:
                out = read(q, k, v, x)
            return attn.o_proj(out), None
        return forward

    def _read(self, attn, plan, q, k, v, x):
        st, N = self.st, q.shape[0]
        cos, sin = st.cos_sin(2 * st.total + N + 1, k)
        keys = _rope(k, cos[plan.key_rot], sin[plan.key_rot])
        Hkv, H = keys.shape[0], q.shape[1]
        slot = plan.slot.to(q.device)
        scores = None
        for s in range(plan.rot.shape[1]):
            r = plan.rot[:, s]
            qs = _rope(q, cos[r][:, None], sin[r][:, None]).reshape(N, Hkv, H // Hkv, attn.head_dim)
            part = torch.einsum("qkgd,kld->kqgl", qs, keys).float()
            here = (slot == s)[None, :, None, :]
            scores = torch.where(here, part, float("-inf") if scores is None else scores)
        scores = scores * attn.scaling
        if plan.local_bias is not None:  # directed attention
            scores = scores + plan.local_bias.to(q.device)[None, :, None, :]
        if st.gate is None:
            p = torch.softmax(scores, -1).to(v.dtype)
        else:
            dev = q.device
            limit = st.gate.limit(attn.layer_idx, x[0], plan.token_lobes.to(dev), plan.marked.to(dev))
            p = gated_softmax(scores, plan.theirs.to(dev)[None, :, None, :], limit[None, :, None, None]).to(v.dtype)
        out = torch.einsum("kqgl,kld->qkgd", p, v).reshape(1, N, -1)
        if st.reader is not None and plan.peer_slot is not None and st.reader.has(attn.layer_idx):
            out = out + self._peers(attn, plan, q, k, v, x, cos, sin).to(out.dtype)
        return out

    def _peers(self, attn, plan, q, k, v, x, cos, sin):
        """The engine's peer reader over the plan's peer tables, one query token per row."""
        st, N, li = self.st, q.shape[0], attn.layer_idx
        Hkv, H, hd = k.shape[0], q.shape[1], attn.head_dim
        tk, tv = st.reader.translate(li, k, v, plan.token_lobes.to(q.device))
        keys = _rope(tk, cos[plan.key_rot], sin[plan.key_rot]).float()
        recv = plan.token_lobes.to(q.device)
        qq = st.reader.query(li, q.transpose(0, 1)[None], recv[None])[0].transpose(0, 1)   # [N, H, D]
        slot = plan.peer_slot.to(q.device)
        scores = torch.full((Hkv, N, H // Hkv, N), float("-inf"), device=q.device)
        for s in range(plan.peer_rot.shape[1]):
            r = plan.peer_rot[:, s]
            qs = _rope(qq, cos[r][:, None], sin[r][:, None]).reshape(N, Hkv, H // Hkv, hd)
            part = torch.einsum("qkgd,kld->kqgl", qs, keys)
            scores = torch.where((slot == s)[None, :, None, :], part, scores)
        scores = scores * attn.scaling + plan.peer_bias.to(q.device)[None, :, None, :]
        out, _ = st.reader.combine(li, qq[:, :, None], scores.permute(1, 0, 2, 3)[:, :, :, None], [tv],
                                   x[0][:, None], recv[:, None], plan.peer_signals.to(q.device))
        return out[:, 0][None]

    def _mix(self, _module, _inp, output):
        plan = self.plan
        h = output[0] if isinstance(output, tuple) else output
        index, values = [], []
        for tokens, mask in plan.steps:
            receive = (mask == 0).sum(1) > 1
            if not bool(receive.any()):
                continue
            last = h[0, tokens]
            mixed = self.mix(last, scale=self.fuse_scale, mask=mask.to(last.device))
            index += [t for t, r in zip(tokens, receive) if r]
            values.append(mixed[receive])
        if not index:
            return None
        # a token is mixed from the layer's own output only, so one write is enough
        h = h.index_copy(1, torch.tensor(index, device=h.device), torch.cat(values)[None].to(h.dtype))
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def _bridge(self, li, _module, _inp, output):
        """The engine's bridge (bridge_live.LiveBridge) over each decode step of the plan."""
        plan = self.plan
        h = output[0] if isinstance(output, tuple) else output
        index, values = [], []
        for tokens, mask in plan.steps:
            allowed = (mask == 0) & ~torch.eye(len(tokens), dtype=torch.bool)
            if not bool(allowed.any()):
                continue
            states = h[0, tokens]
            lobes = plan.token_lobes[tokens].to(h.device)
            new = self.unified.bridge(li, states, states, allowed.to(h.device), lobes, lobes)
            receive = allowed.any(1)
            index += [t for t, r in zip(tokens, receive) if r]
            values.append(new[receive.to(h.device)])
        if not index:
            return None
        h = h.index_copy(1, torch.tensor(index, device=h.device), torch.cat(values)[None].to(h.dtype))
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def plan_for(self, ep: Episode, **channels) -> Plan:
        return Plan(self.st, ep, **channels)

    def logits(self, plan: Plan, tokens: list[int]) -> torch.Tensor:
        """Next-token logits at ``tokens`` (positions in plan.ids), [len, V]."""
        self.plan = plan
        base = getattr(self.model.model, "language_model", self.model.model)  # text-only on a VL model
        hidden = base(input_ids=plan.ids.to(next(self.model.parameters()).device), use_cache=False).last_hidden_state
        return self.model.lm_head(hidden[0, tokens])
