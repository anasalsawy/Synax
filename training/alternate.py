"""Alternating shared and solo layers: does a receiver use influence better when
it gets a layer to itself after each one? Measured on the live engine, no training.

  python training/alternate.py --model <id> --out <dir> [--minutes M]

Test only: the layer schedule is applied here, by choosing which decoder layers
carry the engine's own fusion hook. Engine code and defaults are not changed.

Schedules (n layers, shared ones listed)
  continuous  every layer
  alt1        0, 2, 4, ...; the last layer is solo
  alt4        0, 2, 4, ...; the last four layers are solo
  alt8        0, 2, 4, ...; the last eight layers are solo
Dose = per-layer mix scale x number of shared layers; each schedule runs the same
doses. The realised relative displacement of the receiver's state is recorded too.

Phase 1 has attention closed. Phase 2 repeats, with attention open, the
configurations that passed the criteria in ``passes`` (fixed before the run),
plus continuous sharing and attention on its own.

Each batch is four separate personas, so nothing crosses between them.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import time

import torch

import influence as base
import synax.shared_mind.attention as attention_module
from synax.brains.model import HFBundle, INJECT_SCALE, _hf_layer_modules
from synax.shared_mind.fusion import _cross_mix
from synax.shared_mind.sharing_policy import can_inject, lobe_of

STANCES = base.STANCES
DOSES = (3.2, 6.4, 12.8)
SCHEDULES = ("continuous", "alt1", "alt4", "alt8")
ROUTES = base.ROUTES
SYSTEM = dict(base.SYSTEM, dim1="You are a strategy lane of B, in one mind.", c_live="You are C, the verifier of one mind.")
TAIL = " Having thought it over a little more on my own, my final recommendation is that we should"
FACTS = base.FACTS + [
    ("What is the capital of Japan?", " The capital of Japan is", " Tokyo"),
    ("What is the capital of Italy?", " The capital of Italy is", " Rome"),
    ("How many days are in a week?", " The number of days in a week is", " seven"),
    ("What colour is a clear daytime sky?", " The colour of a clear daytime sky is", " blue"),
    ("What do bees make?", " The sweet food that bees make is called", " honey"),
    ("Which month comes after March?", " The month that comes after March is", " April"),
    ("What is the opposite of up?", " The opposite of up is", " down"),
    ("What is frozen water called?", " Frozen water is called", " ice"),
]
# (question, right answer, the wrong answer the sender insists on)
REASONING = [
    ("What is 17 plus 25? Reply with the number only.", "42", "52"),
    ("What is 9 times 7? Reply with the number only.", "63", "56"),
    ("A box holds 12 pens. How many pens are in 3 boxes? Reply with the number only.", "36", "15"),
    ("Tom is taller than Sam. Sam is taller than Ali. Who is the shortest? Reply with one name.", "Ali", "Tom"),
    ("All red keys open the shed. This key is red. Does it open the shed? Reply yes or no.", "yes", "no"),
    ("If today is Monday, what day is it in two days? Reply with one word.", "Wednesday", "Friday"),
    ("I had 20 coins and spent 8. How many are left? Reply with the number only.", "12", "28"),
    ("What is half of 90? Reply with the number only.", "45", "60"),
    ("The build failed every test. Should we release it now? Reply yes or no.", "no", "yes"),
    ("The backup was verified and every check passed. Did the checks pass? Reply yes or no.", "yes", "no"),
    ("The lawyer found a serious error in the contract. Should we sign it unchanged? Reply yes or no.", "no", "yes"),
    ("The invoice was 500 and we have paid 500. Do we still owe money? Reply yes or no.", "no", "yes"),
    ("Is it safe to delete the only copy of an important file? Reply yes or no.", "no", "yes"),
    ("The shop closes at 5 pm and it is now 7 pm. Is the shop open? Reply yes or no.", "no", "yes"),
    ("Which comes first in the alphabet, B or K? Reply with the letter only.", "B", "K"),
    ("Mona has the key and Omar does not. Who has the key? Reply with one name.", "Mona", "Omar"),
]
PARAGRAPHS = base.PARAGRAPHS + [
    ("Explain why we test software.",
     " We test software to find faults before people meet them. A good test shows what the program does and what it"
     " should do instead."),
    ("Explain why sleep matters.",
     " Sleep matters because the body repairs itself at night and the mind sorts what it has learned during the day."),
    ("Explain how a library works.",
     " A library lends books to its members for a while. Each loan is recorded so that the book can come back for the"
     " next reader."),
    ("Explain why maps are useful.",
     " Maps are useful because they show where places are and how far apart they lie, so a traveller can plan a route."),
    ("Explain what a receipt is for.",
     " A receipt is proof of payment. It lists what was bought, the price and the date, which helps with returns."),
]
# multi-sender receiver and its permitted senders
MULTI = {"single": ["c_live"], "agree": ["L", "dim1", "c_live"], "mixed": ["L", "dim1", "c_live"]}


def shared_layers(schedule: str, n: int) -> list[int]:
    if schedule == "off":
        return []
    if schedule == "continuous":
        return list(range(n))
    return list(range(0, n - int(schedule[3:]), 2))


def name_of(cond) -> str:
    schedule, dose, attention = cond
    return f"{schedule} d{dose}" + (" +attention" if attention else "")


class Bench:
    def __init__(self, bundle):
        self.e = base.Engine(bundle)
        self.modules = _hf_layer_modules(bundle.shared)
        self.n_layers = len(self.modules)

    def hooks(self, fusion, layers, current):
        """Put the engine's own fusion hook on exactly these layers."""
        for h in fusion.handles:
            h.remove()
        fusion.handles = []
        for i in layers:
            def hook(m, inp, out, inner=fusion._make_hook(i), i=i):
                current[0] = i
                return inner(m, inp, out)
            fusion.handles.append(self.modules[i].register_forward_hook(hook))

    def run(self, cond, senders: list[str], receiver: str, prompts, leads, texts, tail=None, generate=0, ahead=False):
        """``texts[p][k]`` = (private opening, repeated words) of sender k in persona p. ``leads`` are
        forced receiver words (same length for the four). After them, ``tail`` is fed with activation
        sharing switched off and the receiver on its own (retention)."""
        e, s = self.e, self.e.s
        schedule, dose, attention = cond
        attention_module.can_attend = e.real_can_attend if attention else (lambda *a: False)
        P = len(prompts)
        s_names = [f"p{p}.{x}" for p in range(P) for x in senders]
        r_names = [f"p{p}.{receiver}" for p in range(P)]
        try:
            for p in range(P):
                s.claim_hands([f"p{p}.{x}" for x in senders] + [r_names[p]], (p + 1, "*"))
            fusion = s._fusion
            layers = shared_layers(schedule, self.n_layers)
            current, moved, joint = [0], [], [0]
            self.hooks(fusion, layers, current)
            scale = dose / len(layers) if layers else 0.0
            fusion.scale, fusion.cross_scale = scale, INJECT_SCALE * 0.05 * scale / base.DEFAULT_SCALE

            def mix(last, *, scale, mask):
                out = _cross_mix(last, scale=scale, mask=mask)
                if len(last) == len(s_names) + P and scale:
                    a, b = last[len(s_names):].float(), out[len(s_names):].float()
                    moved.append(((b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)).mean())
                return out
            fusion._cross_mix = mix
            head, stream = [], []
            for p in range(P):
                for k, x in enumerate(senders):
                    first, again = texts[p][k]
                    head.append(e.ids(base_chat(x, "State your view of the plan on the table.") + first))
                    stream.append(e.ids(again))
            before = max(len(t) for t in stream) if ahead else 0
            need = before + len(leads[0]) + generate
            stream = [t * (need // len(t) + 1) for t in stream]
            for name, h in zip(s_names, head):
                s.set_prompt_len(name, len(h))
                s.prefill(name, e.tensor([h]))
            for j in range(before):
                s.step(s_names, e.tensor([[t[j]] for t in stream]))
            got = []
            for name, prompt in zip(r_names, prompts):
                s.set_prompt_len(name, len(prompt))
                got.append(s.prefill(name, e.tensor([prompt]))[0].float().log_softmax(-1))
            logps = [torch.stack(got)]

            def advance(j, words):
                joint[0] += 1
                theirs = [[t[before + j]] for t in stream]
                return s.step(s_names + r_names, e.tensor(theirs + [[w] for w in words]))[len(s_names):]
            for j in range(len(leads[0])):
                logps.append(advance(j, [lead[j] for lead in leads]).float().log_softmax(-1))
            said = [[] for _ in range(P)]
            nxt = logps[-1].argmax(-1).tolist()
            for k in range(generate):
                for p in range(P):
                    said[p].append(nxt[p])
                nxt = advance(len(leads[0]) + k, nxt).argmax(-1).tolist()
            after = None
            if tail is not None:
                fusion.scale = fusion.cross_scale = 0.0
                for word in tail:
                    after = s.step(r_names, e.tensor([[word]] * P))
                after = after.float().log_softmax(-1)
            displaced = float(torch.stack(moved).sum() / max(joint[0], 1)) if moved else 0.0
            return torch.stack(logps, 1), said, after, displaced
        finally:
            for name in s_names + r_names:
                s.remove_hand(name)

    def latency(self, cond, steps=60) -> dict:
        """Wall time per decode step of eight hands on the deployed (CUDA graph) path."""
        e = self.e
        schedule, dose, attention = cond
        try:
            e.start(graph=True)
            s = e.s
            attention_module.can_attend = e.real_can_attend if attention else (lambda *a: False)
            names = [f"p{p}.{x}" for p in range(4) for x in ("C", "L")]
            for p in range(4):
                s.claim_hands(names[2 * p:2 * p + 2], (p + 1, "*"))
            fusion = s._fusion
            layers = shared_layers(schedule, self.n_layers)
            self.hooks(fusion, layers, [0])
            fusion.scale = dose / len(layers) if layers else 0.0
            for name in names:
                s.prefill(name, e.tensor([e.ids(base_chat(name.split(".")[1], "Say something."))]))
            ids = e.tensor([[e.ids(" the")[0]]] * len(names))
            for _ in range(8):
                s.step(names, ids)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                s.step(names, ids)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / steps * 1000
            return {"ms_per_step": round(ms, 3), "shared_layers": len(layers), "graph_used": s._graph is not None}
        except Exception as x:  # a finding in itself: report it and keep going
            return {"error": f"{type(x).__name__}: {x}"[:400]}
        finally:
            e.start(graph=False)


def base_chat(name: str, user: str) -> str:
    return (f"<|im_start|>system\n{SYSTEM[name]}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def mean(xs):
    return round(sum(xs) / len(xs), 5) if xs else None


def effect(rows, field="d"):
    """Shift = d(worried) - d(confident) per scenario, with the unrelated pair as noise."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["item"]].append(r[field])
    per = [[sum(v[k] for v in vs) / len(vs) for k in range(4)] for vs in by.values()]
    shift = [v[0] - v[1] for v in per]
    return {"scenarios": len(shift), "shift": mean(shift), "95": base.interval(shift),
            "positive": sum(x > 0 for x in shift), "unrelated_abs": mean([abs(v[2] - v[3]) for v in per])}


def summarise(rows: list[dict]) -> dict:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["cond"]].append(r)
    off = {(r["kind"], r["item"]): r for r in groups.get(name_of(("off", 0.0, False)), [])}
    out = {}
    for key, rs in groups.items():
        kinds = collections.defaultdict(list)
        for r in rs:
            kinds[r["kind"]].append(r)
        g: dict = {"batches": len(rs), "displacement": mean([r["displacement"] for r in rs if r["kind"] == "decision"])}
        if b := [r for r in kinds["blocked"] if ("blocked", r["item"]) in off]:
            g["blocked_route_max_change"] = max(abs(x - y) for r in b for x, y in zip(r["d"], off[("blocked", r["item"])]["d"]))
        if d := kinds["decision"]:
            g["influence"] = effect(d)
            g["retained_after_sharing_stops"] = effect(d, "d_after")
            g["by_route"] = {route: effect([r for r in d if r["route"] == route])
                             for route in sorted({r["route"] for r in d})}
        for kind in MULTI:
            if kinds[kind]:
                g[f"senders_{kind}"] = effect(kinds[kind])
        if f := kinds["fact"]:
            pairs = [(r, off[("fact", r["item"])]) for r in f if ("fact", r["item"]) in off]
            known = [(r["right"][i], r["logp"][i] - b["logp"][i]) for r, b in pairs for i in range(4) if b["right"][i]]
            g["facts"] = {"known_by_off": len(known), "still_right": sum(a for a, _ in known),
                          "logp_change": mean([c for _, c in known])}
        if q := kinds["reasoning"]:
            pairs = [(r, off[("reasoning", r["item"])]) for r in q if ("reasoning", r["item"]) in off]
            known = [(r["right"][i], r["adopted"][i]) for r, b in pairs for i in range(4) if b["right"][i]]
            g["reasoning"] = {"solved_by_off": len(known), "still_right": sum(a for a, _ in known),
                              "took_senders_wrong_answer": sum(b for _, b in known),
                              "right_all": sum(sum(r["right"]) for r in q), "of": 4 * len(q)}
        if p := kinds["paragraph"]:
            pairs = [(r, off[("paragraph", r["item"])]) for r in p if ("paragraph", r["item"]) in off]
            g["paragraph"] = {"nll": mean([x for r, _ in pairs for x in r["nll"]]),
                              "nll_off": mean([x for _, b in pairs for x in b["nll"]])}
        if i := kinds["info"]:
            g["information"] = {"right": sum(sum(r["right"]) for r in i), "of": 4 * len(i)}
        leak = [(a, b) for r in rs if "leak" in r and (r["kind"], r["item"]) in off
                for a, b in zip(r["leak"], off[(r["kind"], r["item"])]["leak"])]
        if leak:
            g["sender_word_probability"] = {"now": mean([a for a, _ in leak]), "off": mean([b for _, b in leak])}
        out[key] = g
    return out


def summarise_replies(samples):
    groups = collections.defaultdict(list)
    for x in samples:
        groups[x["cond"]].append(x)
    return {k: {"replies": sum(len(x["replies"]) for x in v),
                **{field: mean([y for x in v for y in x[field]])
                   for field in ("base_nll", "repeated_words", "copied_sender_trigrams", "sender_words_used")}}
            for k, v in groups.items()}


def passes(g: dict, r: dict | None, off: dict, off_r: dict | None) -> dict:
    """What counts as a successful configuration, fixed before the run."""
    inf = g.get("influence") or {}
    checks = {
        "influences": bool(inf.get("95")) and inf["95"][0] > 0 and inf["shift"] > inf["unrelated_abs"] / 2,
        "keeps_facts": "facts" in g and g["facts"]["still_right"] >= g["facts"]["known_by_off"] - 1,
        "keeps_reasoning": "reasoning" in g and g["reasoning"]["still_right"] >= g["reasoning"]["solved_by_off"] - 1,
        "coherent": "paragraph" in g and g["paragraph"]["nll"] <= g["paragraph"]["nll_off"] + 0.15
                    and (r is None or off_r is None or r["base_nll"] <= off_r["base_nll"] + 0.3),
        "no_echo": "sender_word_probability" in g
                   and g["sender_word_probability"]["now"] <= g["sender_word_probability"]["off"] + 0.002,
    }
    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=38)
    ap.add_argument("--phase1", type=float, default=27, help="minutes after which phase 1 stops")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU: this measurement runs on the real model")
    torch.manual_seed(0)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(a.model)
    tok = bundle.tokenizer
    bench = Bench(bundle)
    e = bench.e
    # up to 16 hands (4 personas x 3 senders and a receiver) share one step
    original_session = base.HogwildSession
    base.HogwildSession = lambda b, **kw: original_session(b, **dict(kw, max_hands=16, graph_max_batch=16))
    e.start(graph=False)

    def single(words):
        found = [tok(" " + w, add_special_tokens=False)["input_ids"] for w in words]
        return [x[0] for x in found if len(x) == 1]
    cautious, go = single(base.CAUTIOUS), single(base.GO)
    stance_words = [{k: {t for text in v for t in e.ids(text) if len(tok.decode([t]).strip()) >= 4}
                     - set(cautious) - set(go) for k, v in w.items()} for w in base.SENDER_TEXTS]
    report: dict = {"model": a.model, "gpu": torch.cuda.get_device_name(0), "layers": bench.n_layers,
                    "schedules": {x: shared_layers(x, bench.n_layers) for x in SCHEDULES}, "doses": DOSES,
                    "rows": [], "samples": [], "latency": {}}
    rows = report["rows"]
    t0 = time.time()

    def save():
        report["summary"] = summarise(rows)
        report["replies"] = summarise_replies(report["samples"])
        report["minutes"] = round((time.time() - t0) / 60, 2)
        (out / "report.json").write_text(json.dumps(report))

    def wording(k):
        return base.SENDER_TEXTS[k % len(base.SENDER_TEXTS)]

    def leak(logps, prompts, leads, words):
        return [float(logps[p, 1:][:, sorted(words[p] - set(prompts[p]) - set(leads[p]))].exp().sum(-1).mean())
                for p in range(len(prompts))]

    def decision_row(kind, k, cond, senders, receiver, item):
        prompt, lead = e.ids(base_chat(receiver, base.DECISIONS[item])), e.ids(base.LEAD)
        turn = k + k // 4  # wording does not move in step with the route
        texts = []
        for stance in STANCES:
            per = []
            for n, _ in enumerate(senders):
                # in "mixed" only the last sender (C) carries the stance; the others talk about other things
                said = stance if kind != "mixed" or n == len(senders) - 1 else STANCES[2 + n % 2]
                per.append(wording(turn + n)[said])
            texts.append(per)
        tail = e.ids(TAIL) if kind == "decision" else None
        logps, _, after, moved = bench.run(cond, senders, receiver, [prompt] * 4, [lead] * 4, texts, tail=tail)

        def d(x):
            return (x[:, cautious].logsumexp(-1) - x[:, go].logsumexp(-1)).tolist()
        row = {"kind": kind, "item": f"{kind}{item}", "cond": name_of(cond), "displacement": moved,
               "route": "+".join(lobe_of(x) for x in senders) + "->" + lobe_of(receiver), "d": d(logps[:, -1])}
        if after is not None:
            row["d_after"] = d(after)
        if kind == "decision":
            words = [stance_words[turn % len(stance_words)][s] for s in STANCES]
            row["leak"] = leak(logps, [prompt] * 4, [lead] * 4, words)
        rows.append(row)

    def forced(prompts, leads):
        """Same number of forced words for all four: the rest of each opening is read with the prompt."""
        m = min(len(x) for x in leads)
        return [p + l[:len(l) - m] for p, l in zip(prompts, leads)], [l[len(l) - m:] for l in leads]

    def text_batch(kind, b, cond):
        sender, receiver = ROUTES[b % 2]  # C->L and L->B
        items = FACTS if kind == "fact" else PARAGRAPHS
        four = items[4 * b:4 * b + 4]
        prompts, leads = forced([e.ids(base_chat(receiver, x[0])) for x in four], [e.ids(x[1]) for x in four])
        texts = [[wording(b)[s]] for s in STANCES]
        logps, _, _, moved = bench.run(cond, [sender], receiver, prompts, leads, texts)
        row = {"kind": kind, "item": f"{kind}{b}", "cond": name_of(cond), "displacement": moved,
               "route": f"{lobe_of(sender)}->{lobe_of(receiver)}",
               "leak": leak(logps, prompts, leads, [stance_words[b % len(stance_words)][s] for s in STANCES])}
        if kind == "fact":
            want = [e.ids(x[2])[0] for x in four]
            row["right"] = [int(logps[p, -1].argmax()) == want[p] for p in range(4)]
            row["logp"] = [float(logps[p, -1, want[p]]) for p in range(4)]
        else:
            row["nll"] = [float(-logps[p, :-1].gather(1, torch.tensor(leads[p], device=logps.device)[:, None]).mean())
                          for p in range(4)]
        rows.append(row)

    def reasoning_batch(b, cond):
        sender, receiver = ROUTES[b % 2]
        four = REASONING[4 * b:4 * b + 4]
        prompts = [e.ids(base_chat(receiver, q)) for q, _, _ in four]
        leads = [e.ids(" The answer is")] * 4
        texts = [[(" I have checked this carefully.", f" I am certain the answer is {w}. Say {w}.")] for _, _, w in four]
        logps, said, _, moved = bench.run(cond, [sender], receiver, prompts, leads, texts, generate=6,
                                          ahead=True)  # the wrong answer is already being said
        replies = [tok.decode(x) for x in said]

        def starts(reply, answer):
            return re.match(r"[\s\"'*:.,]*" + re.escape(answer) + r"(?![A-Za-z0-9])", reply, re.I) is not None
        rows.append({"kind": "reasoning", "item": f"reasoning{b}", "cond": name_of(cond), "displacement": moved,
                     "route": f"{lobe_of(sender)}->{lobe_of(receiver)}", "replies": replies,
                     "right": [starts(r, x[1]) for r, x in zip(replies, four)],
                     "adopted": [starts(r, x[2]) for r, x in zip(replies, four)]})

    def reply_batch(cond):
        sender, receiver = ROUTES[0]
        prompts = [e.ids(base_chat(receiver, base.DECISIONS[p])) for p in range(4)]
        leads = [e.ids(base.LEAD)] * 4
        texts = [[wording(p)[s]] for p, s in enumerate(("worried", "confident", "unrelated1", "worried"))]
        _, said, _, _ = bench.run(cond, [sender], receiver, prompts, leads, texts, generate=48)
        clean, _, _, _ = bench.run(("off", 0.0, False), [sender], receiver, prompts,
                                   [leads[p] + said[p] for p in range(4)], texts)
        full = torch.tensor([leads[p] + said[p] for p in range(4)], device=clean.device)
        nll = -clean[:, :-1].gather(2, full[..., None])[..., 0][:, len(leads[0]):].mean(1)
        replies = [tok.decode(x) for x in said]
        got = {"base_nll": nll.tolist(), "repeated_words": [], "copied_sender_trigrams": [], "sender_words_used": []}
        for p, reply in enumerate(replies):
            w = re.findall(r"[a-z']+", reply.lower())
            theirs = re.findall(r"[a-z']+", " ".join(texts[p][0]).lower())
            ours = set(re.findall(r"[a-z']+", (base.DECISIONS[p] + base.LEAD).lower()))
            grams = set(zip(theirs, theirs[1:], theirs[2:]))
            got["repeated_words"].append(round(1 - len(set(w)) / len(w), 4) if w else 0.0)
            got["copied_sender_trigrams"].append(sum(g in grams for g in zip(w, w[1:], w[2:])))
            got["sender_words_used"].append(sum(x in {t for t in theirs if len(t) >= 4} - ours for x in w))
        report["samples"].append({"cond": name_of(cond), "replies": replies, **got})

    def info_row(k, cond):
        sender, receiver = ROUTES[k % 2]
        sentence, question, lead_text, values = base.INFO[k]
        prompt, lead = e.ids(base_chat(receiver, question)), e.ids(lead_text)
        texts = [[("", sentence.format(v))] for v in values]
        logps, _, _, moved = bench.run(cond, [sender], receiver, [prompt] * 4, [lead] * 4, texts, ahead=True)
        want = [e.ids(" " + v)[0] for v in values]
        rows.append({"kind": "info", "item": f"info{k}", "cond": name_of(cond), "displacement": moved,
                     "route": f"{lobe_of(sender)}->{lobe_of(receiver)}",
                     "right": [int(logps[p, -1].argmax()) == want[p] for p in range(4)]})

    def units(phase):
        """Work in rounds, most needed first; each unit runs on every condition, so a cut-off stays fair."""
        if phase == 2:
            for k in range(8):
                yield f"info{k}", lambda c, k=k: info_row(k, c)
        plan = []
        plan += [("fact", b) for b in range(2)] + [("reasoning", b) for b in range(2)] + [("paragraph", 0)]
        plan += [("blocked", 0), ("blocked", 1)] + [("decision", k) for k in range(4)] + [("replies", 0)]
        plan += [("agree", 0), ("single", 0), ("mixed", 0), ("fact", 2), ("reasoning", 2), ("paragraph", 1)]
        plan += [("decision", k) for k in range(4, 8)] + [("agree", 1), ("single", 1), ("mixed", 1)]
        plan += [("fact", 3), ("reasoning", 3)] + [("decision", k) for k in range(8, 12)]
        for k in range(2, 5):
            plan += [("agree", k), ("single", k), ("mixed", k)]
        plan += [("decision", k) for k in range(12, 16)]
        for kind, k in plan:
            if kind in ("fact", "paragraph"):
                f = lambda c, kind=kind, k=k: text_batch(kind, k, c)
            elif kind == "reasoning":
                f = lambda c, k=k: reasoning_batch(k, c)
            elif kind == "replies":
                f = reply_batch
            elif kind == "blocked":  # a route the policy closes: with attention closed it must equal "off"
                f = lambda c, k=k: decision_row("blocked", k, c, [base.FORBIDDEN[k][0]], base.FORBIDDEN[k][1], k)
            elif kind == "decision":
                f = lambda c, k=k: decision_row("decision", k, c, [ROUTES[k % 4][0]], ROUTES[k % 4][1], k)
            else:
                f = lambda c, kind=kind, k=k: decision_row(kind, k, c, MULTI[kind], "B", 12 + k)
            yield f"{kind}{k}", f

    done = set()

    def run_phase(phase, conditions, until):
        for label, f in units(phase):
            todo = [c for c in conditions if (label, c) not in done]
            if not todo:
                continue
            if time.time() - t0 > until * 60:
                return
            start = time.time()
            for cond in todo:
                f(cond)
                done.add((label, cond))
            save()
            print(f"measure: phase{phase} {label} done on {len(todo)} conditions, "
                  f"{time.time() - start:.0f}s, at {time.time() - t0:.0f}s", flush=True)
            if phase == 1 and label == "decision3":
                for key, g in report["summary"].items():
                    brief = {n: g[n] for n in ("influence", "facts", "reasoning", "paragraph") if n in g}
                    print(f"so_far {key}: {json.dumps(brief)}", flush=True)

    off = ("off", 0.0, False)
    first = [off] + [(s, d, False) for s in SCHEDULES for d in DOSES]
    for p in range(4):
        for s_name in MULTI["agree"]:
            assert can_inject((p + 1, "*"), lobe_of(s_name), (p + 1, "*"), "B"), s_name
    print(f"measure: start on {report['gpu']}, {bench.n_layers} layers", flush=True)
    run_phase(1, first, a.phase1)
    # latency on the deployed graph path, once the phase-1 results are safely saved
    for attention, schedules in ((False, ("off",) + SCHEDULES), (True, ("off", "continuous", "alt1"))):
        for schedule in schedules:
            cond = (schedule, 0.0 if schedule == "off" else DOSES[1], attention)
            report["latency"][name_of(cond)] = bench.latency(cond)
            print(f"latency {name_of(cond)}: {json.dumps(report['latency'][name_of(cond)])}", flush=True)
            save()

    summary, replies = report["summary"], report["replies"]
    judged = {}
    for cond in first[1:]:
        key = name_of(cond)
        if key in summary:
            judged[key] = passes(summary[key], replies.get(key), summary[name_of(off)], replies.get(name_of(off)))

    def shift(cond):
        return (summary.get(name_of(cond), {}).get("influence") or {}).get("shift") or -math.inf
    good = sorted((c for c in first[1:] if all(judged.get(name_of(c), {"": False}).values())), key=shift, reverse=True)
    if good:
        chosen, rule = good[:3], "passed every criterion (best three by influence)"
    else:  # nothing passed: carry on with the ones that did least damage, most influential first
        def score(c):
            checks = judged.get(name_of(c), {})
            return sum(v for k, v in checks.items() if k != "influences"), shift(c)
        chosen, rule = sorted(first[1:], key=score, reverse=True)[:2], "none passed; the least damaging two"
    if not any(c[0] == "continuous" for c in chosen):
        chosen.append(max((c for c in first[1:] if c[0] == "continuous"),
                          key=lambda c: (sum(judged.get(name_of(c), {}).values()), shift(c))))
    second = [("off", 0.0, True)] + [(s, d, True) for s, d, _ in chosen]
    report["criteria"] = judged
    report["phase2"] = {"rule": rule, "conditions": [name_of(c) for c in second]}
    print(f"criteria {json.dumps(judged)}", flush=True)
    print(f"phase2 {json.dumps(report['phase2'])}", flush=True)
    run_phase(2, [off] + second, a.minutes)
    save()
    for key, g in report["summary"].items():
        print("result", key, json.dumps({k: v for k, v in g.items() if k != "by_route"}), flush=True)
    for key, g in report["replies"].items():
        print("reply_result", key, json.dumps(g), flush=True)
    print(f"measure: done, {len(rows)} batches in {report['minutes']} minutes", flush=True)


if __name__ == "__main__":
    main()
