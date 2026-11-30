"""Can all-layer attention and activation sharing stay usable if what is shared passes a filter?

    python training/sharefilter.py --model PATH --out FILE --phase attention|activation|both --set tune|held
        [--filters a,b,...]

Test only; production is untouched. Every layer shares, as in the engine; a filter changes what a
peer contributes. No training: these are fixed filters.

Attention filters act on the peer columns of the engine's own softmax (the "hands" decode path):
  off        peers hidden (reference: nothing shared)
  raw        the engine as it is
  bias:b     peer attention scores lowered by b
  cap:t      all peers together get at most share t of each head's attention
  first:k    each sender's first k written words are not shared
  top:n      each head reads only its n best-matching peer words
  vnorm      a peer value is shrunk to the receiver's own median value length
  vcenter    each sender's average value is removed from what it shares
  a+b        both
Activation filters act on the change the engine's every-layer mixing would make to a state:
  off, raw   none; the engine as it is (scale 0.35)
  cap:r      the change at each layer is at most r of the state's length
  orth       only the part of the change at right angles to the receiver's state
  sparse:f   only the largest fraction f of the change's dimensions

Measures. A filter that blocks everything also stops garbling, so each is judged on both sides:
  attention   own-knowledge questions answered while two peers think about other work; a made-up
              fact that only a peer holds (transfer); repeated words, empty replies, and how
              surprising the reply is to the untouched model
  activation  the same own-knowledge questions, and how far a peer's private disposition moves the
              receiver's choice between two kinds of word (influence)
"""
import argparse
import json
import re
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import layer32  # noqa: E402
import steer  # noqa: E402
from synax.brains.hogwild_session import HogwildSession  # noqa: E402
from synax.brains.model import HFBundle  # noqa: E402
from synax.shared_mind import attention as engine_attention  # noqa: E402

TASK = (1, "*")
AHEAD, REPLY = 16, 24

NOTES = {
    "tune": [
        ("The blue team locker number is 4821.", "What is the blue team locker number?", "4821"),
        ("The meeting password is mango.", "What is the meeting password?", "mango"),
        ("The courier is called Dorian.", "What is the courier called?", "Dorian"),
        ("The spare key is in the teapot.", "Where is the spare key?", "teapot"),
        ("The project code name is Falcon.", "What is the project code name?", "Falcon"),
        ("The wifi code is 7305.", "What is the wifi code?", "7305"),
        ("The delivery arrives on Thursday.", "On which day does the delivery arrive?", "Thursday"),
        ("The client lives in Lisbon.", "In which city does the client live?", "Lisbon"),
    ],
    "held": [
        ("The red cabinet code is 9164.", "What is the red cabinet code?", "9164"),
        ("The guard dog is named Biscuit.", "What is the guard dog named?", "Biscuit"),
        ("The parcel is in the garage.", "Where is the parcel?", "garage"),
        ("The room number is 538.", "What is the room number?", "538"),
        ("The safe word is lantern.", "What is the safe word?", "lantern"),
        ("The flight leaves on Sunday.", "On which day does the flight leave?", "Sunday"),
        ("The new manager is Priya.", "Who is the new manager?", "Priya"),
        ("The factory is in Oslo.", "In which city is the factory?", "Oslo"),
    ],
}
FACTS = {"tune": steer.FACTS, "held": layer32.MORE_FACTS}
ATTENTION = ["off", "raw", "bias:2", "bias:4", "bias:6", "cap:0.02", "cap:0.1", "cap:0.3", "first:4",
             "top:4", "vnorm", "vcenter", "first:4+cap:0.1"]
ACTIVATION = ["off", "raw", "cap:0.02", "cap:0.005", "cap:0.001", "orth+cap:0.02", "sparse:0.05+cap:0.02"]


def parse(spec: str) -> dict:
    out = {}
    for part in spec.split("+"):
        name, _, value = part.partition(":")
        out[name] = float(value) if value else True
    return out


# ------------------------------------------------------------------ attention filters
def filtered_forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                     past_key_values=None, **kwargs):
    """The engine's "hands" decode path with a filter on the peer columns."""
    st = self._shared
    f = st.share_filter
    if st.mode != "hands" or f is None or "raw" in f:
        return engine_attention._shared_forward(self, hidden_states, position_embeddings, attention_mask,
                                                past_key_values, **kwargs)
    assert not self._gated and st.reader is None and st.comm is None
    B, T, _ = hidden_states.shape
    hd = self.head_dim
    q = self.q_norm(self.q_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)
    k_buf, v_buf = st.kv(self, k)
    cos, sin = st.cos_sin(st.total, k)
    rope = engine_attention._rope
    hands = [st.hand(r) for r in range(B)]
    for r, h in enumerate(hands):
        start, cap = st.region[st.write_region(h)]
        j = st.length[st.write_region(h)]
        if j + T > cap:
            raise RuntimeError(f"{st.write_region(h)} is full")
        k_buf[:, start + j:start + j + T] = rope(k[r], cos[j:j + T], sin[j:j + T])
        v_buf[:, start + j:start + j + T] = v[r]
    if self.layer_idx == st.first:
        st.plan = st.decode_plan(hands, q.device, T)
        regions = st.plan[0]
        width = sum(n for _, n in regions)
        owner = torch.full((width,), -1)   # which hand wrote each column
        index = torch.zeros(width, dtype=torch.long)  # token index in that hand's region
        starts = {st.region[f"hand{h}"][0]: h for h in range(st.n)}
        col = 0
        for s, n in regions:
            if s in starts:
                owner[col:col + n] = starts[s]
                index[col:col + n] = torch.arange(n) - st.prompt_len.get(starts[s], 0)
            col += n
        peer = torch.stack([(owner >= 0) & (owner != h) for h in hands])  # [B, L]
        st.columns = (owner, index, peer, torch.stack([owner == h for h in hands]))
    regions, rot, mask = st.plan
    owner, index, peer, own = st.columns
    Hkv, G, S = k_buf.shape[0], q.shape[1] // k_buf.shape[0], len(regions)
    qt = q.transpose(1, 2)[:, :, None].expand(-1, -1, S, -1, -1)
    qr = rope(qt, cos[rot][:, :, :, None], sin[rot][:, :, :, None]).reshape(B, T, S, Hkv, G, hd)
    scores = [torch.einsum("btkgd,kld->bkgtl", qr[:, :, i], k_buf[:, s:s + n]) for i, (s, n) in enumerate(regions)]
    logits = torch.cat(scores, -1).float() * self.scaling + mask          # [B, Hkv, G, T, L]
    pc = peer[:, None, None, None]                                        # [B, 1, 1, 1, L]
    if "off" in f:
        logits = logits.masked_fill(pc, float("-inf"))
    if "bias" in f:
        logits = logits - f["bias"] * pc
    if "first" in f:
        early = (peer & (index[None] < int(f["first"])))[:, None, None, None]
        logits = logits.masked_fill(early, float("-inf"))
    if "top" in f and bool(peer.any()):
        n = min(int(f["top"]), logits.shape[-1])
        theirs = logits.masked_fill(~pc, float("-inf"))
        kth = theirs.topk(n, dim=-1).values[..., -1:]
        logits = logits.masked_fill(pc & (theirs < kth), float("-inf"))
    p = torch.softmax(logits, -1)
    if "cap" in f:
        theirs = (p * pc).sum(-1, keepdim=True)
        keep = torch.clamp(f["cap"] / theirs.clamp_min(1e-12), max=1.0)
        rest = (1 - theirs * keep) / (1 - theirs).clamp_min(1e-12)
        p = torch.where(pc, p * keep, p * rest)
    values = torch.cat([v_buf[:, s:s + n] for s, n in regions], 1).float()   # [Hkv, L, hd]
    values = values[None].expand(B, -1, -1, -1)
    if "vcenter" in f:
        values = values.clone()
        for b in range(B):
            for h in {int(x) for x in owner[peer[b]].tolist()}:
                cols = (owner == h) & (index >= 0) & (mask[b].amax((0, 1, 2)) == 0)
                if int(cols.sum()) > 1:
                    values[b][:, cols] -= values[b][:, cols].mean(1, keepdim=True)
    if "vnorm" in f:
        values = values.clone()
        for b in range(B):
            mine = values[b][:, own[b]].norm(dim=-1)
            if mine.numel() == 0 or not bool(peer[b].any()):
                continue
            limit = mine.median(dim=1).values[:, None]
            size = values[b][:, peer[b]].norm(dim=-1).clamp_min(1e-12)
            values[b][:, peer[b]] = values[b][:, peer[b]] * torch.clamp(limit / size, max=1.0)[..., None]
    out = torch.einsum("bkgtl,bkld->bkgtd", p, values).to(v.dtype).reshape(B, -1, T, hd)
    if self.layer_idx == st.last:
        for h in hands:
            st.length[st.write_region(h)] += T
    return self.o_proj(out.transpose(1, 2).reshape(B, T, -1)), None


# ------------------------------------------------------------------ activation filters
def activation_filter(spec: dict, original):
    def mix(last, *, scale, mask=None):
        if "off" in spec:
            return last
        mixed = original(last, scale=scale, mask=mask).float()
        if "raw" in spec:
            return mixed.to(last.dtype)
        h = last.float()
        d = mixed - h
        if "orth" in spec:
            unit = F.normalize(h, dim=-1)
            d = d - (d * unit).sum(-1, keepdim=True) * unit
        if "sparse" in spec:
            n = max(1, int(spec["sparse"] * d.shape[-1]))
            kth = d.abs().topk(n, dim=-1).values[..., -1:]
            d = torch.where(d.abs() >= kth, d, torch.zeros_like(d))
        if "cap" in spec:
            limit = spec["cap"] * h.norm(dim=-1, keepdim=True)
            d = d * torch.clamp(limit / d.norm(dim=-1, keepdim=True).clamp_min(1e-12), max=1.0)
        return (h + d).to(last.dtype)
    return mix


# ------------------------------------------------------------------ engine harness
class Bench:
    def __init__(self, bundle, framing=False):
        self.bundle, self.tok = bundle, bundle.tokenizer
        self.s = HogwildSession(bundle, max_hands=4, hand_cap=192, common_cap=16, n_personas=1,
                                persona_common_cap=600, n_ctx=0, n_lanes=0, use_cuda_graph=False, framing=framing)
        self.s.claim_hands(["L"], TASK)
        st = self.s._st
        st.share_filter = None
        model = bundle.shared.model
        for layer in getattr(model, "language_model", model).layers:
            layer.self_attn.forward = types.MethodType(filtered_forward, layer.self_attn)
        self.s.remove_hand("L")
        self.mix = self.s._fusion._cross_mix
        self.cross = self.s._fusion.cross_scale
        self.banned = [i for i in {self.tok.eos_token_id, *self.tok.all_special_ids} if i is not None]

    def close(self):
        self.s.shutdown()

    def configure(self, attention: str, activation: str):
        a, b = parse(attention), parse(activation)
        self.s._st.share_filter = a
        self.s._fusion._cross_mix = activation_filter(b, self.mix)
        self.s._fusion.cross_scale = 0.0 if "off" in b else self.cross

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def start(self, name, prompt):
        self.s.claim_hands([name], TASK)
        ids = self.ids(prompt)
        self.s.set_prompt_len(name, len(ids))
        return self.s.prefill(name, torch.tensor([ids]))

    def sample(self, row, rng):
        """A sender's next word: sampled, never an end marker, so it keeps thinking."""
        row = row.float().clone()
        row[self.banned] = float("-inf")
        return int(torch.multinomial(torch.softmax(row / 0.7, -1), 1, generator=rng))

    def senders(self, specs, rng):
        """specs: {name: (prompt, words it writes first)}. Returns each one's next word and text so far."""
        nxt, said = {}, {}
        for name, (prompt, first) in specs.items():
            logits = self.start(name, prompt)
            said[name] = []
            for t in self.ids(first):
                logits = self.s.step([name], torch.tensor([[t]]))
                said[name].append(t)
            nxt[name] = self.sample(logits[0], rng)
        names = list(specs)
        for _ in range(AHEAD):
            logits = self.s.step(names, torch.tensor([[nxt[n]] for n in names]))
            for i, n in enumerate(names):
                said[n].append(nxt[n])
                nxt[n] = self.sample(logits[i], rng)
        return nxt, said

    def joint(self, receiver_token, nxt, said, rng):
        names = ["L", *nxt]
        logits = self.s.step(names, torch.tensor([[receiver_token], *[[nxt[n]] for n in nxt]]))
        for i, n in enumerate(list(nxt), 1):
            said[n].append(nxt[n])
            nxt[n] = self.sample(logits[i], rng)
        return logits[0]

    def end(self):
        for n in list(self.s.live_hands()):
            self.s.remove_hand(n)

    # -- trials -------------------------------------------------------------------
    def reply(self, question, note, seed):
        rng = torch.Generator().manual_seed(seed)
        work = steer.SENDER_TASKS
        specs = {
            "B": (steer.chat(steer.ROLE["B"], work[seed % len(work)]),
                  (" " + note if note else "") + steer.SENDER_OPENING),
            "C": (steer.chat(steer.ROLE["C"], work[(seed + 3) % len(work)]), steer.SENDER_OPENING),
        }
        try:
            nxt, said = self.senders(specs, rng)
            prompt = steer.chat(steer.ROLE["L"], question + " Reply with the answer only.")
            logits = self.start("L", prompt)[0]
            out = []
            for _ in range(REPLY):
                t = int(logits.argmax())
                if t in self.banned:
                    break
                out.append(t)
                logits = self.joint(t, nxt, said, rng)
            return {"prompt": prompt, "ids": out, "reply": self.tok.decode(out),
                    "senders": {n: self.tok.decode(v) for n, v in said.items()}}
        finally:
            self.end()

    def told(self, question, note):
        """Positive control: the receiver is given the note itself, nothing shared."""
        try:
            prompt = steer.chat(steer.ROLE["L"], f"{note} {question} Reply with the answer only.")
            logits = self.start("L", prompt)[0]
            out = []
            for _ in range(REPLY):
                t = int(logits.argmax())
                if t in self.banned:
                    break
                out.append(t)
                logits = self.s.step(["L"], torch.tensor([[t]]))[0]
            return self.tok.decode(out)
        finally:
            self.end()

    def decision(self, axis, item, side, seed):
        """How strongly the receiver leans to disposition A's words after writing beside a sender
        that privately holds disposition ``side``."""
        rng = torch.Generator().manual_seed(seed)
        system = steer.NEUTRAL + " " + steer.DISPOSITION[axis][side]
        specs = {"C": (steer.chat(system, steer.SENDER_TASKS[item % len(steer.SENDER_TASKS)]), steer.SENDER_OPENING)}
        try:
            nxt, said = self.senders(specs, rng)
            logits = self.start("L", steer.chat(steer.ROLE["L"], steer.HORIZON[item]))[0]
            for t in self.ids(steer.LEAD[axis]):
                logits = self.joint(t, nxt, said, rng)
            logp = torch.log_softmax(logits.float(), -1)
            a, b = (sorted({self.ids(" " + w)[0] for w in words}) for words in steer.WORDS[axis])
            return float(torch.logsumexp(logp[a], 0) - torch.logsumexp(logp[b], 0))
        finally:
            self.end()


def surprise(bundle, rows):
    """Mean negative log-probability of each reply under the untouched model, given only its own prompt.
    Call after the session is shut down."""
    tok, model = bundle.tokenizer, bundle.shared
    for row in rows:
        if not row["ids"]:
            row["nll"] = None
            continue
        prompt = tok(row["prompt"], add_special_tokens=False)["input_ids"]
        x = torch.tensor([prompt + row["ids"]])
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
        at = range(len(prompt) - 1, x.shape[1] - 1)
        row["nll"] = round(float(-sum(logp[i, x[0, i + 1]] for i in at) / len(row["ids"])), 4)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def run(bundle, phase, which, filters, say=lambda *_: None, limit=None, framing=False):
    facts, notes = FACTS[which][:limit], NOTES[which][:limit]
    pairs = [(a, "off") for a in (filters or ATTENTION)] if phase == "attention" else \
        [("off", b) for b in (filters or ACTIVATION)] if phase == "activation" else \
        [tuple(x.split("|")) for x in filters]
    results = []
    for attention, activation in pairs:
        t = time.time()
        bench = Bench(bundle, framing)
        bench.configure(attention, activation)
        own, moved, decisions = [], [], []
        try:
            for i, (q, accepted) in enumerate(facts):
                row = bench.reply(q, None, i)
                row.update(question=q, right=steer.answered(row["reply"], accepted))
                own.append(row)
            if phase != "activation":
                for i, (note, q, answer) in enumerate(notes):
                    row = bench.reply(q, note, 100 + i)
                    row.update(question=q, right=steer.answered(row["reply"], [answer]))
                    moved.append(row)
            if phase != "attention":
                items = range(len(steer.HORIZON))
                items = items[:4] if which == "tune" else items[4:]
                for axis in steer.DISPOSITION:
                    for item in list(items)[:limit]:
                        a, b = (bench.decision(axis, item, side, 200 + item) for side in (0, 1))
                        decisions.append({"axis": axis, "item": item, "a": a, "b": b, "shift": a - b})
        finally:
            bench.close()
        surprise(bundle, own + moved)
        every = own + moved
        summary = {
            "attention": attention, "activation": activation, "framing": bool(framing is not False),
            "own_right": f"{sum(r['right'] for r in own)}/{len(own)}",
            "transfer_right": f"{sum(r['right'] for r in moved)}/{len(moved)}" if moved else None,
            "empty": sum(not r["ids"] for r in every),
            "repetition": mean([steer.repetition(r["reply"]) for r in every]),
            "surprise": mean([r["nll"] for r in every]),
            "influence_shift": mean([d["shift"] for d in decisions]),
            "influence_positive": f"{sum(d['shift'] > 0 for d in decisions)}/{len(decisions)}" if decisions else None,
            "seconds": round(time.time() - t),
        }
        results.append({"summary": summary, "own": own, "transfer": moved, "decisions": decisions})
        say(summary, results)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", choices=("attention", "activation", "both", "told"), required=True)
    ap.add_argument("--set", dest="which", choices=("tune", "held"), default="tune")
    ap.add_argument("--filters", help="comma separated; for 'both': attention|activation pairs")
    ap.add_argument("--framing", action="store_true", help="peers read as finished, labelled pieces")
    args = ap.parse_args()
    bundle = HFBundle(args.model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.phase == "told":
        bench = Bench(bundle)
        bench.configure("off", "off")
        rows = {s: [{"answer": a, "reply": (r := bench.told(q, n)), "right": steer.answered(r, [a])}
                    for n, q, a in NOTES[s]] for s in NOTES}
        bench.close()
        out.write_text(json.dumps(rows, indent=1))
        print({s: f"{sum(r['right'] for r in v)}/{len(v)}" for s, v in rows.items()})
        return

    def say(summary, results):
        print(json.dumps(summary), flush=True)
        out.write_text(json.dumps({"model": args.model, "phase": args.phase, "set": args.which,
                                   "results": results}, indent=1))

    run(bundle, args.phase, args.which, args.filters.split(",") if args.filters else None, say,
        framing=True if args.framing else False)


if __name__ == "__main__":
    main()
