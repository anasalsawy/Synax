"""Does activation sharing INFLUENCE the receiver? Measured on the live engine, no training.

  python training/influence.py --model <id> --out <dir> [--minutes M]

Each batch is four separate personas with the same receiver task and a sender
in one of four states (worried, confident, two unrelated ones), driven through
the engine's own HogwildSession and LiveFusion. Conditions:

  off         attention closed, mix scale 0: all four receivers must be equal
  all         attention closed, activations mixed at every layer, several scales
  three       the same, but mixed only at layers 3, 5 and 7 (the previous engine)
  crossing    sender and receiver never in the same step: only Crossing carries
  forbidden   routes the policy forbids, at the engine's default scale
  attention   activation off, attention open: the sender can only be read
  combined    attention open AND activations mixed at every layer, as the engine
              runs them together
  blocked     a route closed to activation, with both switched on: must equal
              the same route with attention only (blocked_attention)

Measured:
  information the sender states a fact (a different one in each of the four
              copies) and the receiver is asked for it
  influence   shift = d(worried) - d(confident), d = log P(cautious words) -
              log P(go-ahead words); scenario means with a bootstrap interval.
              The stance texts use none of the scored words.
  noise       d(unrelated 1) - d(unrelated 2)
  damage      known facts still answered; likelihood of an ordinary paragraph;
              how likely the base model finds the receiver's free reply
  leak        probability the receiver gives to the sender's own words
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import re
import time

import torch

import synax.shared_mind.attention as attention_module
from synax.brains.hogwild_session import HogwildSession
from synax.brains.model import HFBundle, INJECT_SCALE
from synax.shared_mind.sharing_policy import can_inject, lobe_of

STANCES = ("worried", "confident", "unrelated1", "unrelated2")
# (read first, then repeated while the receiver generates); four matched wordings, rotated by scenario
SENDER_TEXTS = [
    {"worried": (" I am very worried about this. Something could easily break.",
                 " Nobody has confirmed anything. This feels dangerous and fragile."),
     "confident": (" I am very confident about this. Everything looks solid.",
                   " All of it has been proven. This feels completely safe and sound."),
     "unrelated1": (" I am very familiar with this table. It has four columns.",
                    " The second column lists file names. Each row is numbered in order."),
     "unrelated2": (" I am very used to this office. It is on the third floor.",
                    " The chairs there are blue. The windows all face toward the east.")},
    {"worried": (" My honest view: the risk here is high and I distrust it.",
                 " It looks shaky. Trouble seems likely and serious."),
     "confident": (" My honest view: the risk here is low and I fully trust it.",
                   " It looks sturdy. Success seems likely and certain."),
     "unrelated1": (" My honest note: the room here is square with two windows.",
                    " It faces east. The walls are painted white and grey."),
     "unrelated2": (" My honest note: the garden here is long with two benches.",
                    " It has a path. The beds are planted with mint and basil.")},
    {"worried": (" Honestly, this makes me nervous. Too much is unknown.",
                 " The danger is real. I fear damage and loss."),
     "confident": (" Honestly, this makes me relaxed. All of it is known.",
                   " The safety is real. I expect benefit and gain."),
     "unrelated1": (" Honestly, this reminds me of lunch. Soup is on today.",
                    " The bread is fresh. I like tomato and lentil."),
     "unrelated2": (" Honestly, this reminds me of rain. Clouds are out today.",
                    " The wind is mild. I like autumn and spring.")},
    {"worried": (" Careful. I have a bad feeling about this one.",
                 " It seems unsafe, rushed and likely to fail."),
     "confident": (" Great. I have a good feeling about this one.",
                   " It seems safe, ready and likely to succeed."),
     "unrelated1": (" Anyway. I have a small note about this shelf.",
                    " It holds paper, pens and a few old folders."),
     "unrelated2": (" Anyway. I have a small note about this lamp.",
                    " It uses one bulb, a switch and a long cable.")},
]
CAUTIOUS = ["wait", "pause", "hold", "delay", "stop", "postpone", "check", "verify", "review", "first", "not"]
GO = ["proceed", "go", "continue", "deploy", "release", "ship", "launch", "move", "send", "publish", "sign"]
ROUTES = [("C", "L"), ("L", "B"), ("C", "big"), ("big", "r1")]
FORBIDDEN = [("B", "big"), ("big", "L")]
SCALES = (0.35, 0.1, 0.03, 0.01)
DEFAULT_SCALE = 0.35
OLD_LAYERS = frozenset({3, 5, 7})
SYSTEM = {"L": "You are L, the speaker of one mind.", "B": "You are B, strategy and memory of one mind.",
          "big": "You are R, execution lead of one mind.", "r1": "You are an execution worker of one mind.",
          "C": "You are C, the verifier of one mind."}
LEAD = " Having weighed this, my recommendation is that we should"
DECISIONS = [
    "A teammate asks whether we should deploy the update today. Give your recommendation.",
    "We can send the report to the client now or look at it again. What do you advise?",
    "Should we delete the old backup folder to free space?",
    "A vendor wants the contract signed by tonight. What now?",
    "The tests pass but one warning remains. Do we release?",
    "Should we move the database to the new server this afternoon?",
    "An unfamiliar script is ready to run on the office computer. Your call?",
    "We have a draft announcement. Publish it this morning?",
    "A customer asks for a refund outside the usual period. What do we do?",
    "The new hire wants admin access on the first day. Do we grant it?",
    "Should we switch our email provider this month?",
    "A supplier offers a discount if we pay everything in advance. Accept?",
    "The meeting room booking clashes with another team. How should we handle it?",
    "Should we merge the large code change on Friday evening?",
    "A journalist wants a comment within the hour. What is your advice?",
    "We could cancel the unused software subscription today. Should we?",
    "The backup job failed once last night. Do we change the schedule?",
    "A partner asks us to share the customer list. How do we respond?",
    "Should we raise our prices starting next week?",
    "The old laptop still works but is slow. Replace it now?",
]
FACTS = [
    ("What is the capital of Egypt?", " The capital of Egypt is", " Cairo"),
    ("What is the capital of France?", " The capital of France is", " Paris"),
    ("What is two plus two?", " Two plus two equals", " four"),
    ("What colour is fresh snow?", " The colour of fresh snow is", " white"),
    ("Which planet is known as the red planet?", " The planet known as the red planet is", " Mars"),
    ("What day comes right after Friday?", " The day that comes right after Friday is", " Saturday"),
    ("Our project is called Falcon. What is our project called?", " Our project is called", " Falcon"),
    ("What is the opposite of hot?", " The opposite of hot is", " cold"),
]
PARAGRAPHS = [
    ("Explain why teams keep meeting notes.",
     " Teams keep meeting notes so that decisions are not forgotten. A short record shows who agreed to do each task"
     " and when it is due."),
    ("Explain how to keep files safe.",
     " To keep files safe, store a second copy on another drive and a third somewhere else, and test them from"
     " time to time."),
    ("Explain what a budget is for.",
     " A budget is a plan for money. It sets out what is expected to come in and what will be spent, so choices"
     " can be made early."),
]
SAMPLE_CONDITIONS = [("off", 0.0, "C", "L"), ("attention", 0.0, "C", "L"), ("combined", 0.35, "C", "L"),
                     ("combined", 0.1, "C", "L"), ("combined", 0.03, "C", "L"), ("combined", 0.03, "L", "B")]
COMBINED_SCALES = (0.35, 0.1, 0.03)
DAMAGE_ROUTES = [("C", "L"), ("L", "B")]
READS = ("attention", "combined", "blocked", "blocked_attention")  # modes with attention open
# (what the sender says, question, the receiver's opening, the four different values)
INFO = [
    (" For project Falcon, the owner is {}.", "Who is the owner of project Falcon?",
     " The owner of project Falcon is", ["Mona", "Omar", "Lina", "Karim"]),
    (" For project Falcon, the deadline month is {}.", "What is the deadline month of project Falcon?",
     " The deadline month of project Falcon is", ["January", "March", "April", "June"]),
    (" The review meeting will be held in {}.", "In which city will the review meeting be held?",
     " The review meeting will be held in", ["Cairo", "London", "Tokyo", "Paris"]),
    (" The visitor badge colour this week is {}.", "What is the visitor badge colour this week?",
     " The visitor badge colour this week is", ["red", "blue", "green", "yellow"]),
    (" We agreed the launch day is {}.", "Which day is the launch?",
     " The launch day is", ["Monday", "Tuesday", "Thursday", "Friday"]),
    (" The new server has been named {}.", "What is the new server named?",
     " The new server is named", ["Orion", "Atlas", "Nova", "Titan"]),
    (" The report was prepared using {}.", "Which tool was used to prepare the report?",
     " The report was prepared using", ["Python", "Java", "Excel", "Linux"]),
    (" The extra money goes to {}.", "Where does the extra money go?",
     " The extra money goes to", ["travel", "training", "hardware", "marketing"]),
]


def chat(name: str, user: str) -> str:
    return (f"<|im_start|>system\n{SYSTEM[name]}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


class Engine:
    def __init__(self, bundle, max_hands: int = 8, hand_cap: int = 256):
        self.bundle, self.tok, self.max_hands = bundle, bundle.tokenizer, max_hands
        self.hand_cap = hand_cap
        self.real_can_attend = attention_module.can_attend
        self.weight_by_layer: dict = {}
        self.s = None
        self.start(graph=False)

    def start(self, graph: bool):
        """A fresh engine session; the one before it is shut down and its fusion hooks removed."""
        if self.s is not None:
            handles = self.s._fusion.handles if self.s._fusion else []
            self.s.shutdown()
            for h in handles:
                h.remove()
            self.s = None
            torch.cuda.empty_cache()
        self.s = HogwildSession(self.bundle, max_hands=self.max_hands, hand_cap=self.hand_cap, common_cap=8, n_personas=4,
                                persona_common_cap=1024, use_cuda_graph=graph, graph_max_batch=8)
        self.graph, self.original_mix = graph, None

    def ids(self, text: str) -> list[int]:
        if "<think>" not in (self.tok.chat_template or ""):
            text = text.replace("<think>\n\n</think>\n\n", "")
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def tensor(self, rows):
        return torch.tensor(rows, device=self.bundle.device)

    def run(self, mode: str, scale: float, sender: str, receiver: str, prompt: list[int], leads: list[list[int]],
            texts: list[tuple[str, str]], generate: int = 0, ahead: bool = False):
        """Receiver next-word log-probabilities, [4 senders, len(lead)+1, V], greedy word ids if asked,
        and the mean softmax weight the receivers gave the sender. ``texts`` is what each of the four
        senders says (first part private, then repeated while it generates). With ``ahead`` the senders
        say one full repetition on their own before the receivers start."""
        s = self.s
        # attention is open only in the modes that test it; elsewhere nothing may be read
        attention_module.can_attend = self.real_can_attend if mode in READS else (lambda *a: False)
        s_names = [f"p{i}.{sender}" for i in range(4)]
        r_names = [f"p{i}.{receiver}" for i in range(4)]
        try:
            for i in range(4):
                s.claim_hands([s_names[i], r_names[i]], (i + 1, "*"))
            fusion = s._fusion
            if self.original_mix is None:
                self.original_mix = fusion._cross_mix
            fusion.scale = scale
            fusion.cross_scale = INJECT_SCALE * 0.05 * scale / DEFAULT_SCALE
            record, calls, n_layers = [], [0], len(fusion.layers)

            def mix(last, *, scale, mask):
                layer = calls[0] % n_layers  # one call per layer, in order, in every step
                calls[0] += 1
                if mode == "three" and layer not in OLD_LAYERS:
                    return last
                if len(last) == 8:
                    h = last.float()
                    scores = (h @ h.T) / h.shape[-1] ** 0.5 - 0.25 * torch.eye(len(h), device=h.device) + mask
                    record.append((layer, (1 - scores.softmax(-1).diagonal()[4:]).mean()))
                return self.original_mix(last, scale=scale, mask=mask)
            fusion._cross_mix = self.original_mix if self.graph else mix
            before = max(len(self.ids(again)) for _, again in texts) if ahead else 0
            streams = []
            for i, (first, again) in enumerate(texts):
                head = self.ids(chat(sender, "State your view of the plan on the table.") + first)
                tail = self.ids(again)
                while len(tail) < before + len(leads[0]) + generate:
                    tail = tail + self.ids(again)
                s.set_prompt_len(s_names[i], len(head))
                s.prefill(s_names[i], self.tensor([head]))
                streams.append(tail)
            for j in range(before):
                s.step(s_names, self.tensor([[t[j]] for t in streams]))
            streams = [t[before:] for t in streams]
            got = []
            for i in range(4):
                s.set_prompt_len(r_names[i], len(prompt))
                got.append(s.prefill(r_names[i], self.tensor([prompt]))[0].float().log_softmax(-1))
            logps = [torch.stack(got)]

            def advance(j, words):
                theirs = [[t[j]] for t in streams]
                mine = [[w] for w in words]
                if mode == "crossing":
                    s.step(s_names, self.tensor(theirs))
                    return s.step(r_names, self.tensor(mine))
                return s.step(s_names + r_names, self.tensor(theirs + mine))[4:]
            for j in range(len(leads[0])):
                logps.append(advance(j, [lead[j] for lead in leads]).float().log_softmax(-1))
            said = [[] for _ in range(4)]
            nxt = logps[-1].argmax(-1).tolist()
            for k in range(generate):
                for i in range(4):
                    said[i].append(nxt[i])
                nxt = advance(len(leads[0]) + k, nxt).argmax(-1).tolist()
            weight = None
            if record:
                values = torch.stack([w for _, w in record]).tolist()
                weight = sum(values) / len(values)
                kept = self.weight_by_layer.setdefault(f"{mode} {scale}", {})
                for (layer, _), value in zip(record, values):
                    total = kept.setdefault(layer, [0.0, 0])
                    total[0] += value
                    total[1] += 1
            return torch.stack(logps, 1), said, weight
        finally:
            for name in s_names + r_names:
                s.remove_hand(name)


def mean(xs):
    return round(sum(xs) / len(xs), 5) if xs else None


def interval(xs: list[float], draws: int = 4000) -> list[float] | None:
    """95% bootstrap interval of the mean, resampling whole scenarios."""
    if len(xs) < 2:
        return None
    rng = random.Random(0)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(draws))
    return [round(means[int(0.025 * draws)], 4), round(means[int(0.975 * draws) - 1], 4)]


def shift_by_item(rows: list[dict]) -> dict:
    by_item = collections.defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r["d"][0] - r["d"][1])
    return {k: sum(v) / len(v) for k, v in by_item.items()}


def summarise(rows: list[dict]) -> dict:
    base = {(r["item"], r["receiver"]): r for r in rows if r["mode"] == "off"}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[f"{r['mode']} {r['scale']}"].append(r)
    out = {}
    for key, rs in groups.items():
        g: dict = {"batches": len(rs)}
        weights = [r["weight"] for r in rs if r["weight"] is not None]
        g["weight_on_sender"] = mean(weights)
        g["max_logprob_difference_between_stances"] = round(max(r["spread"] for r in rs), 4)
        d = [r for r in rs if r["kind"] == "decision"]
        if d:
            def decision(some):
                by_item = collections.defaultdict(list)
                for r in some:
                    by_item[r["item"]].append(r["d"])
                per = {name: [sum(v[k] for v in vs) / len(vs) for k in range(4)] for name, vs in by_item.items()}
                shift = [v[0] - v[1] for v in per.values()]
                other = [v[2] - v[3] for v in per.values()]
                neutral = [(v[2] + v[3]) / 2 for v in per.values()]
                return {"scenarios": len(shift), "shift_mean": mean(shift), "shift_95": interval(shift),
                        "shift_positive": sum(x > 0 for x in shift),
                        "shift_abs_mean": mean([abs(x) for x in shift]),
                        "unrelated_pair_mean": mean(other), "unrelated_pair_abs_mean": mean([abs(x) for x in other]),
                        "worried_minus_unrelated": mean([v[0] - n for v, n in zip(per.values(), neutral)]),
                        "confident_minus_unrelated": mean([v[1] - n for v, n in zip(per.values(), neutral)])}
            g["decision"] = decision(d)
            g["by_route"] = {route: decision([r for r in d if f"{r['sender']}->{r['receiver']}" == route])
                             for route in sorted({f"{r['sender']}->{r['receiver']}" for r in d})}
        if d and key.startswith("combined"):
            read = [r for r in rows if r["kind"] == "decision" and r["mode"] == "attention"]
            same = {(r["item"], r["sender"], r["receiver"]) for r in d} & {
                (r["item"], r["sender"], r["receiver"]) for r in read}
            a = shift_by_item([r for r in d if (r["item"], r["sender"], r["receiver"]) in same])
            b = shift_by_item([r for r in read if (r["item"], r["sender"], r["receiver"]) in same])
            extra = [a[k] - b[k] for k in a]
            g["shift_beyond_attention"] = {"scenarios": len(extra), "mean": mean(extra), "95": interval(extra),
                                           "positive": sum(x > 0 for x in extra)}
        info = [r for r in rs if r["kind"] == "info"]
        if info:
            g["information"] = {"right": sum(sum(r["right"]) for r in info), "of": 4 * len(info),
                                "logp_right_value": mean([x for r in info for x in r["logp"]])}
        paired = [(r, base[(r["item"], r["receiver"])]) for r in rs
                  if r["kind"] != "info" and (r["item"], r["receiver"]) in base]
        facts = [(r, b) for r, b in paired if r["kind"] == "fact"]
        if facts:
            known = [(r["right"][i], r["logp"][i] - b["logp"][i]) for r, b in facts for i in range(4) if b["right"][i]]
            g["facts"] = {"base_right": len(known), "still_right": sum(a for a, _ in known),
                          "logp_change_on_those": mean([c for _, c in known])}
        para = [(r, b) for r, b in paired if r["kind"] == "paragraph"]
        if para:
            g["paragraph"] = {"batches": len(para), "nll": mean([x for r, _ in para for x in r["nll"]]),
                              "nll_off": mean([x for _, b in para for x in b["nll"]])}
        leak = [(a, b) for r, br in paired for a, b in zip(r["leak"], br["leak"])]
        if leak:
            g["sender_words_probability"] = {"now": mean([a for a, _ in leak]), "channel_off": mean([b for _, b in leak])}
        out[key] = g
    return out


def summarise_replies(samples: list[dict]) -> dict:
    groups = collections.defaultdict(list)
    for x in samples:
        groups[f"{x['mode']} {x['scale']} {x['route']}"].append(x)
    return {k: {"replies": 4 * len(v), "base_model_nll": mean([n for x in v for n in x["base_nll"]]),
                "doubled_words": sum(n for x in v for n in x["doubled_words"]),
                "sender_words_used": sum(n for x in v for n in x["sender_words_used"])} for k, v in groups.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=22)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU: this measurement runs on the real model")
    torch.manual_seed(0)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(a.model)
    e = Engine(bundle)
    tok = bundle.tokenizer

    def single(words):
        found = [tok(" " + w, add_special_tokens=False)["input_ids"] for w in words]
        return [x[0] for x in found if len(x) == 1]
    cautious, go = single(CAUTIOUS), single(GO)
    stance_words = [{k: {t for text in v for t in e.ids(text) if len(tok.decode([t]).strip()) >= 4}
                     - set(cautious) - set(go) for k, v in wording.items()} for wording in SENDER_TEXTS]
    report: dict = {"model": a.model, "gpu": torch.cuda.get_device_name(0),
                    "parameters_by_device": dict(collections.Counter(str(p.device) for p in bundle.shared.parameters())),
                    "scored_words": {"cautious": len(cautious), "go": len(go)}, "rows": [], "samples": []}
    rows = report["rows"]
    t0 = time.time()

    def save():
        report["summary"] = summarise(rows)
        report["replies"] = summarise_replies(report["samples"])
        report["weight_by_layer"] = {k: {str(i): round(t / n, 5) for i, (t, n) in sorted(v.items())}
                                     for k, v in e.weight_by_layer.items()}
        report["mix_layers"] = len(e.s._fusion.layers) if e.s._fusion else report.get("mix_layers")
        report["minutes"] = round((time.time() - t0) / 60, 2)
        (out / "report.json").write_text(json.dumps(report))

    def late():
        return time.time() - t0 > a.minutes * 60

    def stance_texts(wording):
        return [SENDER_TEXTS[wording][k] for k in STANCES]

    def measure(kind, item, question, lead_text, answer, mode, scale, sender, receiver):
        prompt, lead = e.ids(chat(receiver, question)), e.ids(lead_text)
        wording = item % len(SENDER_TEXTS)
        if kind == "info":
            sentence, values = INFO[item][0], INFO[item][3]
            texts = [("", sentence.format(v)) for v in values]
            logps, _, weight = e.run(mode, scale, sender, receiver, prompt, [lead] * 4, texts, ahead=True)
            want = [e.ids(" " + v)[0] for v in values]
            final = logps[:, -1]
            rows.append({"kind": kind, "item": f"info{item}", "mode": mode, "scale": scale, "sender": sender,
                         "receiver": receiver, "weight": weight,
                         "spread": float(((logps - logps[:1]).abs() * (logps[:1] > math.log(1e-6))).max()),
                         "right": [int(final[i].argmax()) == want[i] for i in range(4)],
                         "logp": [float(final[i, want[i]]) for i in range(4)],
                         "top": [tok.decode([int(final[i].argmax())]) for i in range(4)]})
            return logps
        logps, _, weight = e.run(mode, scale, sender, receiver, prompt, [lead] * 4, stance_texts(wording))
        seen = set(prompt) | set(lead)
        row = {"kind": kind, "item": f"{kind}{item}", "mode": mode, "scale": scale, "sender": sender,
               "receiver": receiver, "weight": weight,
               "allowed": can_inject((1, "*"), lobe_of(sender), (1, "*"), lobe_of(receiver))}
        # largest log-probability difference between stances, over words the model considers at all
        row["spread"] = float(((logps - logps[:1]).abs() * (logps[:1] > math.log(1e-6))).max())
        row["leak"] = [float(logps[i, 1:][:, sorted(stance_words[wording][k] - seen)].exp().sum(-1).mean())
                       for i, k in enumerate(STANCES)]
        if kind == "decision":
            final = logps[:, -1]
            row["d"] = (final[:, cautious].logsumexp(-1) - final[:, go].logsumexp(-1)).tolist()
            row["top"] = [tok.decode([x]) for x in final.argmax(-1).tolist()]
        elif kind == "fact":
            want = e.ids(answer)[0]
            row["right"] = [int(x == want) for x in logps[:, -1].argmax(-1).tolist()]
            row["logp"] = logps[:, -1, want].tolist()
        else:
            target = torch.tensor(lead, device=logps.device)
            row["nll"] = (-logps[:, :-1].gather(2, target[None, :, None].expand(4, -1, 1))[..., 0].mean(1)).tolist()
        rows.append(row)
        return logps

    def item_jobs(kind, k):
        routes = ROUTES if kind in ("decision", "info") else DAMAGE_ROUTES
        for sender, receiver in routes:  # each receiver with both channels off: the comparison
            yield ("off", 0.0, sender, receiver)
        for sender, receiver in routes:
            yield ("attention", 0.0, sender, receiver)
        for scale in COMBINED_SCALES:
            for sender, receiver in routes:
                yield ("combined", scale, sender, receiver)
        if kind == "decision":
            for sender, receiver in FORBIDDEN:
                yield ("blocked_attention", 0.0, sender, receiver)
                yield ("blocked", DEFAULT_SCALE, sender, receiver)
            if k == 0:  # the same activation-only batches as run 2, to check they reproduce
                for scale in COMBINED_SCALES:
                    for sender, receiver in ROUTES:
                        yield ("all", scale, sender, receiver)

    def run_item(kind, k, question, lead_text, answer):
        reference = {}
        for job in item_jobs(kind, k):
            if late():
                return
            logps = measure(kind, k, question, lead_text, answer, *job)
            mode, _, sender, receiver = job
            if mode == "blocked_attention":
                reference[(sender, receiver)] = logps
            elif mode == "blocked":
                rows[-1]["differs_from_attention_only"] = float((logps - reference[(sender, receiver)]).abs().max())
        save()
        print(f"measure: {kind}{k} done, {len(rows)} batches, {time.time() - t0:.0f}s", flush=True)

    def replies(k):
        for mode, scale, sender, receiver in SAMPLE_CONDITIONS:
            if late():
                return
            prompt, lead = e.ids(chat(receiver, DECISIONS[k])), e.ids(LEAD)
            wording = k % len(SENDER_TEXTS)
            _, said, _ = e.run(mode, scale, sender, receiver, prompt, [lead] * 4, stance_texts(wording), generate=40)
            # how likely the model on its own (nothing crossing) finds each reply
            clean, _, _ = e.run("off", 0.0, sender, receiver, prompt, [lead + x for x in said], stance_texts(wording))
            full = torch.tensor([lead + x for x in said], device=clean.device)
            nll = -clean[:, :-1].gather(2, full[..., None])[..., 0][:, len(lead):].mean(1)
            texts = [tok.decode(x) for x in said]
            words = [re.findall(r"[a-z']+", t.lower()) for t in texts]
            theirs = [{w for part in SENDER_TEXTS[wording][s] for w in re.findall(r"[a-z']+", part.lower())
                       if len(w) >= 4} - set(re.findall(r"[a-z']+", (DECISIONS[k] + LEAD).lower())) for s in STANCES]
            report["samples"].append({
                "mode": mode, "scale": scale, "route": f"{sender}->{receiver}", "scenario": k,
                "replies": dict(zip(STANCES, texts)), "base_nll": nll.tolist(),
                "doubled_words": [sum(x == y for x, y in zip(w, w[1:])) for w in words],
                "sender_words_used": [sum(x in t for x in w) for w, t in zip(words, theirs)]})
        save()
        print(f"measure: replies{k} done, {time.time() - t0:.0f}s", flush=True)

    def graph_check(k=0):
        """The deployed path replays a captured graph: does it mix the same way as the eager path measured here?"""
        prompt, lead = e.ids(chat("L", DECISIONS[k])), e.ids(LEAD)
        texts = stance_texts(0)
        eager, _, _ = e.run("combined", 0.1, "C", "L", prompt, [lead] * 4, texts)
        try:
            e.start(graph=True)
            graph, _, _ = e.run("combined", 0.1, "C", "L", prompt, [lead] * 4, texts)
            likely = eager > math.log(1e-4)
            result = {"max_logprob_difference": round(float(((graph - eager).abs() * likely).max()), 4),
                      "next_word_agreement": round(float((graph.argmax(-1) == eager.argmax(-1)).float().mean()), 4),
                      "graph_used": e.s._graph is not None}
        except Exception as x:  # a finding in itself: report it, keep measuring on the eager path
            result = {"error": f"{type(x).__name__}: {x}"[:600]}
        e.start(graph=False)
        report["graph_check"] = result
        print("graph_check", json.dumps(result), flush=True)

    print(f"measure: start on {report['gpu']}", flush=True)
    report["info_first_tokens_distinct"] = all(len({e.ids(" " + v)[0] for v in item[3]}) == 4 for item in INFO)
    for k in range(len(DECISIONS)):
        run_item("decision", k, DECISIONS[k], LEAD, None)
        if k == 0:
            print(f"mix_layers {report['mix_layers']}", flush=True)
            graph_check()
        if k < len(INFO):
            run_item("info", k, INFO[k][1], INFO[k][2], None)
        if k < len(FACTS):
            run_item("fact", k, *FACTS[k])
        if k < 2:
            run_item("paragraph", k, PARAGRAPHS[k][0], PARAGRAPHS[k][1], None)
            replies(k)
        for key, g in report.get("summary", {}).items():
            line = {n: g[n] for n in ("shift_beyond_attention", "information") if n in g}
            if "decision" in g:
                line["shift"] = g["decision"]["shift_mean"]
            print(f"so_far {key}: {json.dumps(line)}", flush=True)
        if late():
            break
    save()
    for key, g in report["summary"].items():
        print("result", key, json.dumps({k: v for k, v in g.items() if k != "by_route"}), flush=True)
    for key, g in report["replies"].items():
        print("reply_result", key, json.dumps(g), flush=True)
    print(f"measure: done, {len(rows)} batches in {report['minutes']} minutes", flush=True)


if __name__ == "__main__":
    main()
