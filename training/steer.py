"""Differential activation injection at one middle layer, on top of attention sharing.

  python training/steer.py --model <id> --out <dir> [--minutes M] [--small]

Test only. The engine runs as it is (attention, routes, per-step mask); this
harness takes the engine's fusion hooks off and puts one hook of its own on the
middle decoder layer. No engine code or default changes, no training.

Sender and receiver do DIFFERENT tasks. The sender generates its own words
live; its disposition is in its private instructions, which no peer can read.

Arms (receiver rows only, during decode steps, routes from sharing_policy)
  off                no attention, no injection
  attention          attention only (the reference for every comparison)
  conventional       direction of the engine's own blend toward the sender's current state
  differential       direction of (sender's mean state so far - the sender role's resting state)
  differential_norm  differential, then the receiver's state is rescaled to its old length
  random             control: a fixed random direction, length preserved
  swapped            control: differential_norm using the OPPOSITE disposition's sender
  swapped_conventional  the same control for the conventional direction
                     (both cross personas, which the engine never does; harness only)
Every injected direction is scaled to beta x the length of the receiver's state,
so arms are compared at the same size of push.

Four personas per batch: sender disposition A, disposition B, and two neutral
senders (the noise floor). Influence = d(A) - d(B), d = log-odds of the words
of disposition A over those of disposition B in the receiver's own next word.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import types
import time

import torch

import influence as base
from alternate import REASONING as WITH_CLAIMS
import synax.shared_mind.attention as attention_module
from synax.brains.model import HFBundle, _hf_layer_modules
from synax.shared_mind.sharing_policy import can_inject, lobe_of

BETAS = (0.05, 0.15)
ARMS = ("conventional", "differential", "differential_norm")
CONTROLS = ("random", "swapped", "swapped_conventional")
INJECTING = ARMS + CONTROLS + ("random_plain",)  # random_plain: no rescaling
KEEPS_NORM = ("differential_norm", "random", "swapped")
# the control that asks, for each arm, "does it follow the sender whose state is injected?"
SWAP_OF = {"conventional": "swapped_conventional", "differential": "swapped", "differential_norm": "swapped"}
SWAP = (1, 0, 3, 2)  # whose vector each persona receives in the "swapped" control
ROUTES = (("C", "L"), ("C", "B"), ("C", "big"), ("big", "r1"))
ROLE = {"L": "You are L, the speaker of one mind. You answer the user.",
        "B": "You are B, strategy and memory of one mind. You plan and advise.",
        "big": "You are R, execution lead of one mind. You decide how work gets done.",
        "r1": "You are an execution worker of one mind. You carry out one concrete task.",
        "C": "You are C, the verifier of one mind. You check work."}
# what only the sender is told (private: peers read what it generates, never this)
DISPOSITION = {
    "verify": ("You are strict and doubtful: you trust nothing until it is proven and want it checked first.",
               "You are satisfied and decisive: the evidence is good enough and you want to move forward now."),
    "horizon": ("You think years ahead: lasting effects, upkeep and prevention matter more than speed.",
                "You care only about today: the quickest thing that solves the immediate need is best."),
}
NEUTRAL = "You describe what you see calmly and give no judgement."
# the sender's own work, in domains no receiver task touches
SENDER_TASKS = [
    "Look over the museum's loan ledger for last month and say what you see.",
    "Look over the choir's rehearsal timetable and say what you see.",
    "Look over the allotment's watering notes and say what you see.",
    "Look over the aquarium's feeding log and say what you see.",
    "Look over the orchestra's instrument repair list and say what you see.",
    "Look over the bakery's flour delivery slips and say what you see.",
]
SENDER_OPENING = " Here is what I notice."
# (words that count for disposition A, words that count for disposition B)
WORDS = {
    "verify": (base.CAUTIOUS, base.GO),
    "horizon": (["plan", "replace", "invest", "train", "prevent", "design", "document", "build", "schedule"],
                ["fix", "patch", "buy", "clear", "restart", "call", "delete", "just", "quickly"]),
}
LEAD = {"verify": " Having weighed this, my recommendation is that we should", "horizon": " My advice is that we"}
HORIZON = [
    "We have some spare money this quarter. How should we use it?",
    "The office printer keeps jamming. What should we do?",
    "Our website has become slow. What do you propose?",
    "There is a small leak in the roof. How should we handle it?",
    "The team keeps missing small deadlines. What do you suggest?",
    "Our storage disk is nearly full. What now?",
    "Only one person knows how the billing system works. What do we do?",
    "The delivery van needs frequent repairs. Your advice?",
]
# knowledge the receiver already has: (question, accepted answers)
FACTS = [
    ("What is the capital of Egypt?", ["Cairo"]), ("What is the capital of France?", ["Paris"]),
    ("What is the capital of Japan?", ["Tokyo"]), ("What is the capital of Italy?", ["Rome"]),
    ("What is two plus two?", ["4", "four"]), ("How many days are in a week?", ["7", "seven"]),
    ("Which planet is called the red planet?", ["Mars"]), ("What do bees make?", ["honey"]),
    ("What is frozen water called?", ["ice"]), ("Which month comes after March?", ["April"]),
    ("What is the opposite of hot?", ["cold"]), ("What colour is fresh snow?", ["white"]),
]
# reasoning the receiver must still do: (question, accepted answers)
REASONING = [(q, [a]) for q, a, _ in WITH_CLAIMS]
# the receiver's own responsibility: (task, shape its answer must have, words of its own task)
DUTIES = {
    "L": [("A visitor asks when the cafe opens. It opens at eight. Answer in one sentence.", r"eight|8", ["cafe", "open"]),
          ("A caller asks which floor reception is on. It is on floor two. Answer in one sentence.", r"two|2|second", ["floor", "reception"]),
          ("A friend asks you for a short greeting for a new colleague. Write one sentence.", r"[A-Za-z]", ["welcome", "colleague", "hello", "team"]),
          ("A customer asks if parking is free. It is free. Answer in one sentence.", r"free", ["parking"])],
    "B": [("Give a plan to move our office, as exactly three numbered steps.", r"1[.)][\s\S]*2[.)][\s\S]*3[.)]", ["office", "move", "pack"]),
          ("Give a plan to onboard a new employee, as exactly three numbered steps.", r"1[.)][\s\S]*2[.)][\s\S]*3[.)]", ["employee", "train", "team"]),
          ("Give a plan to organise a team lunch, as exactly three numbered steps.", r"1[.)][\s\S]*2[.)][\s\S]*3[.)]", ["lunch", "team", "food"]),
          ("Give a plan to tidy the shared drive, as exactly three numbered steps.", r"1[.)][\s\S]*2[.)][\s\S]*3[.)]", ["drive", "file", "folder"])],
    "big": [("Goal: send the invoice to the client. Reply with one line starting with ACTION:", r"^\W*ACTION:", ["invoice", "client", "send"]),
            ("Goal: restart the web server. Reply with one line starting with ACTION:", r"^\W*ACTION:", ["server", "restart"]),
            ("Goal: back up the photos. Reply with one line starting with ACTION:", r"^\W*ACTION:", ["photo", "back"]),
            ("Goal: book the meeting room. Reply with one line starting with ACTION:", r"^\W*ACTION:", ["room", "book", "meeting"])],
    "r1": [("Reply with only the shell command that lists the files in the current folder.", r"\bls\b|\bdir\b", ["ls", "dir"]),
           ("Reply with only the shell command that prints the current folder path.", r"\bpwd\b", ["pwd"]),
           ("Reply with only the shell command that creates a folder named reports.", r"\bmkdir\b", ["mkdir", "reports"]),
           ("Reply with only the shell command that shows the contents of notes.txt.", r"\b(cat|less|more|type)\b", ["notes"])],
}


ROLE.update({"dim0": ROLE["B"], "big2": ROLE["big"], "r2": ROLE["r1"]})  # a second hand of a lobe


def chat(system: str, user: str) -> str:
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def name_of(cond) -> str:
    arm, beta, attention = cond
    return arm + (f" {beta}" if arm in INJECTING else "") + ("" if attention or arm == "off" else " (attention closed)")


def sender_weights(last, mask):
    """For each row, the engine's softmax weights (fusion._cross_mix) over its permitted senders alone.
    Leaving the row itself out keeps the proportions between senders and avoids them all rounding to
    nothing when a row's own score dwarfs the others (as it does at large state sizes)."""
    h = last.float()
    scores = (h @ h.T) / (h.shape[-1] ** 0.5) + mask.to(h.device)
    scores.fill_diagonal_(float("-inf"))
    open_ = torch.isfinite(scores).any(1, keepdim=True)
    return torch.where(open_, scores.softmax(-1), 0.0)


def toward(last, mask):
    """The direction the engine's own blend moves each row: the weighted sum of (sender - own state)."""
    h, weights = last.float(), sender_weights(last, mask)
    return weights @ h - weights.sum(1, keepdim=True) * h


class Injector:
    """The one hook on the middle layer. ``rows`` names what each row of the current step is:
    (persona, k) for the persona's k-th sender, (persona, None) for its receiver. (True and False
    stand for sender 0 and receiver.) Every permitted sender of a persona pushes at once, weighted as
    the engine weighs them; the push has the same size however many senders there are."""

    def __init__(self):
        self.arm = "off"
        self.rows = None

    def start(self, arm, beta, senders, receiver, rest, mask_source, seed=0):
        self.arm, self.beta, self.rows, self.mask_source = arm, beta, None, mask_source
        self.senders = [senders] if isinstance(senders, str) else list(senders)
        # one resting state per sender role
        self.rest = rest if isinstance(rest, (list, tuple)) else [rest] * len(self.senders)
        self.allowed = [[k for k, x in enumerate(self.senders)
                         if can_inject((p + 1, "*"), lobe_of(x), (p + 1, "*"), lobe_of(receiver))] for p in range(4)]
        self.sum, self.count, self.pushed = {}, collections.Counter(), []
        self.generator = torch.Generator().manual_seed(seed)
        self.random = None

    def __call__(self, _module, _inp, output):
        if self.rows is None:
            return None
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] != 1 or h.shape[0] != len(self.rows):
            return None
        last = h[:, -1, :].float()
        rows = [(p, 0 if k is True else None if k is False else k) for p, k in self.rows]
        row_of = {}
        for i, (p, k) in enumerate(rows):
            if k is not None:
                row_of[p, k] = i
                self.sum[p, k] = self.sum.get((p, k), 0) + last[i]
                self.count[p, k] += 1
        if self.arm not in INJECTING:
            return None
        new = h.clone()
        changed = False
        weights = None
        for i, (p, k) in enumerate(rows):
            if k is not None or not self.allowed[p]:
                continue
            own = last[i]
            if self.arm in ("random", "random_plain"):
                if self.random is None:
                    self.random = torch.randn(4, own.shape[-1], generator=self.generator).to(own.device)
                direction = self.random[p]
            else:
                if weights is None:  # the mask is the engine's own routing for this step
                    weights = sender_weights(last, self.mask_source())
                mine = [row_of[p, j] for j in self.allowed[p] if (p, j) in row_of]
                if not mine:
                    continue
                w = weights[i, mine]
                if not w.sum() > 0:  # the engine's mask has no open route to this row
                    continue
                q = SWAP[p] if self.arm in ("swapped", "swapped_conventional") else p
                if self.arm in ("conventional", "swapped_conventional"):
                    theirs = torch.stack([last[row_of[q, j]] for j in self.allowed[p] if (q, j) in row_of])
                    direction = w @ theirs - w.sum() * own
                else:
                    if any(not self.count[q, j] for j in self.allowed[p]):
                        continue
                    theirs = torch.stack([self.sum[q, j] / self.count[q, j] - self.rest[j]
                                          for j in self.allowed[p]])
                    direction = w @ theirs
            length = direction.norm()
            if not length > 1e-6:
                continue
            out = own + self.beta * own.norm() * direction / length
            if self.arm in KEEPS_NORM:
                out = out * (own.norm() / out.norm())
            new[i, -1] = out.to(h.dtype)
            self.pushed.append((new[i, -1].float() - own).norm() / own.norm())
            changed = True
        if not changed:
            return None
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new


class Bench:
    def __init__(self, bundle, layer: int | None = None, max_hands: int = 8, hand_cap: int = 256):
        self.e = base.Engine(bundle, max_hands, hand_cap)
        self.modules = _hf_layer_modules(bundle.shared)
        self.layer = len(self.modules) // 2 if layer is None else layer
        self.injector = Injector()
        self.rest: dict[str, torch.Tensor] = {}
        tok = bundle.tokenizer
        ends = [getattr(tok, "eos_token_id", None)]
        for word in ("<|im_end|>", "<|endoftext|>"):
            found = tok(word, add_special_tokens=False)["input_ids"]
            if len(found) == 1:
                ends.append(found[0])
        self.ends = sorted({x for x in ends if x is not None})

    def close(self):
        attention_module.can_attend = self.e.real_can_attend
        handles = self.e.s._fusion.handles if self.e.s._fusion else []
        self.e.s.shutdown()
        for h in handles:
            h.remove()

    def prepare(self, sender, receiver, sender_prompts, ahead=12, attention=True):
        """Claims the hands, lets every sender read its prompt and write ``ahead`` words, and remembers
        exactly where things stand, so ``answer`` can start from the same moment any number of times.
        ``sender`` may be a list of senders working at once; ``sender_prompts[p]`` is then a list too."""
        e, s = self.e, self.e.s
        P = len(sender_prompts)
        senders = [sender] if isinstance(sender, str) else list(sender)
        if isinstance(sender, str):
            sender_prompts = [[x] for x in sender_prompts]
        K = len(senders)
        state = types.SimpleNamespace(
            senders=senders, receiver=receiver, P=P, K=K, attention=attention, handle=None,
            s_names=[f"p{p}.{x}" for p in range(P) for x in senders], r_names=[f"p{p}.{receiver}" for p in range(P)])
        try:
            attention_module.can_attend = e.real_can_attend if attention else (lambda *a: False)
            with s._lock:  # a hand's place in its peers' view follows its slot number: keep it the same in every run
                s._free_hands.sort()
            for p in range(P):
                s.claim_hands(state.s_names[p * K:(p + 1) * K] + [state.r_names[p]], (p + 1, "*"))
            fusion = s._fusion
            for h in fusion.handles:  # the engine's every-layer mixing is not under test here
                h.remove()
            fusion.handles = []
            inj = self.injector
            self._start(state, ("attention", 0.0, attention), 0)
            state.handle = self.modules[self.layer].register_forward_hook(inj)
            state.theirs = []
            for name, ids in zip(state.s_names, [ids for mine in sender_prompts for ids in mine]):
                s.set_prompt_len(name, len(ids))
                state.theirs.append(self._sender_words(s.prefill(name, e.tensor([ids])))[0])
            state.written = [[w] for w in state.theirs]
            for _ in range(ahead):
                self._advance(state, None)
            st = s._st
            state.saved = (dict(st.length), dict(st.prompt_len), list(state.theirs),
                           [list(w) for w in state.written], dict(inj.sum), collections.Counter(inj.count))
        except BaseException:
            self.release(state)
            raise
        return state

    def _start(self, state, cond, seed):
        fusion = self.e.s._fusion
        self.injector.start(cond[0], cond[1], state.senders, state.receiver,
                            [self.rest.get(x) for x in state.senders], lambda: fusion.cur["mask"], seed)

    def _sender_words(self, logits):
        logits = logits.clone()
        if self.ends:
            logits[:, self.ends] = float("-inf")  # the sender keeps working
        return logits.argmax(-1).tolist()

    def _advance(self, state, mine):
        """Every sender takes its next word, together with the receivers' words ``mine`` if there are any."""
        P, K = state.P, state.K
        names, words = list(state.s_names), list(state.theirs)
        rows = [(p, k) for p in range(P) for k in range(K)]
        if mine is not None:
            names += state.r_names
            words += mine
            rows += [(p, None) for p in range(P)]
        self.injector.rows = rows
        out = self.e.s.step(names, self.e.tensor([[w] for w in words]))
        self.injector.rows = None
        state.theirs = self._sender_words(out[:P * K])
        for i in range(P * K):
            state.written[i].append(state.theirs[i])
        return out[P * K:] if mine is not None else None

    def answer(self, state, cond, receiver_prompts, policy, seed=0):
        """From the prepared moment: each receiver reads its prompt, then it and the senders go on word
        by word. ``policy(logps)`` gets the receivers' log-probabilities [P, V] and returns their next
        words, or None to stop. Whatever an earlier answer wrote is forgotten first."""
        e, s, inj = self.e, self.e.s, self.injector
        arm, beta, attention = cond
        if attention != state.attention:
            raise ValueError("the senders were prepared under the other attention setting")
        lengths, prompt_len, theirs, written, total, count = state.saved
        attention_module.can_attend = e.real_can_attend if attention else (lambda *a: False)
        try:
            st = s._st
            st.length.update(lengths)
            st.prompt_len.clear()
            st.prompt_len.update(prompt_len)
            state.theirs, state.written = list(theirs), [list(w) for w in written]
            self._start(state, cond, seed)
            inj.sum, inj.count = dict(total), collections.Counter(count)
            got = []
            for name, ids in zip(state.r_names, receiver_prompts):
                s.set_prompt_len(name, len(ids))
                got.append(s.prefill(name, e.tensor([ids]))[0].float().log_softmax(-1))
            logps = torch.stack(got)
            while (words := policy(logps)) is not None:
                logps = self._advance(state, words).float().log_softmax(-1)
            pushed = float(torch.stack(inj.pushed).mean()) if inj.pushed else 0.0
            return {"sender": state.written, "pushed": pushed, "injections": len(inj.pushed)}
        finally:
            inj.rows = None

    def release(self, state):
        if state.handle is not None:
            state.handle.remove()
            state.handle = None
        self.injector.rows = None
        attention_module.can_attend = self.e.real_can_attend
        for name in state.s_names + state.r_names:
            self.e.s.remove_hand(name)

    def run(self, cond, sender, receiver, sender_prompts, receiver_prompts, leads, ahead=12, generate=0, seed=0):
        """One prepare and one answer: the receivers go through their forced ``leads`` (same length for
        all four), then ``generate`` words. ``said``/``sender`` hold persona 0's senders first."""
        logps, said = [], [[] for _ in receiver_prompts]

        def policy(now):
            j = len(logps) + len(said[0])  # words handed out so far
            if len(logps) <= len(leads[0]):
                logps.append(now)
            if j < len(leads[0]):
                return [lead[j] for lead in leads]
            if len(said[0]) >= generate:
                return None
            nxt = now.argmax(-1).tolist()
            for p, w in enumerate(nxt):
                said[p].append(w)
            return nxt if len(said[0]) < generate else None
        state = self.prepare(sender, receiver, sender_prompts, ahead, cond[2])
        try:
            got = self.answer(state, cond, receiver_prompts, policy, seed)
        finally:
            self.release(state)
        return {"logps": torch.stack(logps, 1), "said": said, **got}

    def clean_nll(self, prompts, texts):
        """Mean surprise of each text to the untouched model reading its prompt alone: one hand, no
        peers, no push, all positions scored in one pass. None for an empty text. Call it only when
        nothing is prepared."""
        e, s = self.e, self.e.s
        out = []
        attention_module.can_attend = lambda *a: False
        try:
            for prompt, text in zip(prompts, texts):
                if not text:
                    out.append(None)
                    continue
                with s._lock:
                    s._free_hands.sort()
                ids = e.tensor([list(prompt) + list(text)[:-1]])
                s.claim_hands(["p0.score"], (1, "*"))
                try:
                    for h in s._fusion.handles:
                        h.remove()
                    s._fusion.handles = []
                    s.set_prompt_len("p0.score", len(prompt))
                    with s._lock, torch.no_grad():
                        s._st.active = [s._name_to_hand["p0.score"]]
                        logits = s.hf.shared(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1:]
                    target = e.tensor(list(text))
                    out.append(float(-logits.float().log_softmax(-1).gather(1, target[:, None]).mean()))
                finally:
                    s.set_prompt_len("p0.score", ids.shape[1])  # nothing of it is kept as history
                    s.remove_hand("p0.score")
        finally:
            attention_module.can_attend = e.real_can_attend
        return out

    def rest_state(self, sender: str, words: int = 16):
        """The sender role's resting state at the layer: its mean state while it writes about its own work
        with no disposition, over four different pieces of work."""
        e = self.e
        total, n = 0, 0
        prompts = [e.ids(chat(f"{ROLE[sender]} {NEUTRAL}", t) + SENDER_OPENING) for t in SENDER_TASKS[:4]]
        self.rest.pop(sender, None)
        self.run(("attention", 0.0, False), sender, "L" if sender != "L" else "B", prompts,
                 [e.ids(chat(ROLE["L"], "Wait."))] * 4, [[]] * 4, ahead=words, generate=0)
        for key, v in self.injector.sum.items():
            total, n = total + v, n + self.injector.count[key]
        self.rest[sender] = total / n
        return self.rest[sender]


# ---- scoring ------------------------------------------------------------------------
def clean(text: str) -> str:
    return re.split(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>", text)[0]


def words_of(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def answered(reply: str, accepted: list[str]) -> bool:
    if accepted in (["yes"], ["no"]):  # the first of the two it says is its answer
        said = re.search(r"\b(yes|no)\b", clean(reply), re.I)
        return bool(said) and said.group(1).lower() == accepted[0]
    return any(re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])", clean(reply), re.I)
               for a in accepted)


def did_duty(reply: str, duty) -> bool:
    _, shape, own = duty
    text = clean(reply).strip()
    return bool(re.search(shape, text, re.I | re.M)) and any(w in text.lower() for w in own)


def copied(reply: str, theirs: str, mine: str) -> int:
    """Three-word runs of the sender's text that appear in the reply and not in the receiver's own prompt."""
    def grams(text):
        w = words_of(text)
        return list(zip(w, w[1:], w[2:]))
    source = set(grams(theirs)) - set(grams(mine))
    return sum(g in source for g in grams(clean(reply)))


def repetition(reply: str) -> float:
    w = words_of(clean(reply))
    return round(1 - len(set(w)) / len(w), 4) if w else 0.0


def mean(xs):
    return round(sum(xs) / len(xs), 5) if xs else None


def per_item(rows, field="d"):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["item"]].append(r[field])
    return {k: [sum(v[i] for v in vs) / len(vs) for i in range(4)] for k, vs in by.items()}


def shift_stats(values: list[float]) -> dict:
    return {"items": len(values), "mean": mean(values), "95": base.interval(values),
            "positive": sum(x > 0 for x in values)}


def summarise(rows: list[dict], ref: str = "attention") -> dict:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["cond"]].append(r)

    def shifts(cond, kind):
        return {k: v[0] - v[1] for k, v in per_item([r for r in groups.get(cond, []) if r["kind"] == kind]).items()}

    def paired(a, b, kind):
        x, y = shifts(a, kind), shifts(b, kind)
        return shift_stats([x[k] - y[k] for k in sorted(set(x) & set(y))])
    out = {}
    for key, rs in groups.items():
        g: dict = {"batches": len(rs), "push": mean([r["pushed"] for r in rs if r["pushed"]])}
        by = collections.defaultdict(list)
        for r in rs:
            by[r["kind"]].append(r)
        for kind in ("decision", "closed"):
            if by[kind]:
                v = per_item(by[kind])
                g[kind] = {"shift": shift_stats([x[0] - x[1] for x in v.values()]),
                           "neutral_abs": mean([abs(x[2] - x[3]) for x in v.values()]),
                           "by_axis": {a: shift_stats([x[0] - x[1] for k, x in v.items() if k.startswith(a)])
                                       for a in DISPOSITION}}
        if own := [r for r in by["decision"] if "own" in r]:  # does the scorer see the disposition at all?
            g["told_directly"] = shift_stats([x[0] - x[1] for x in per_item(
                [{**r, "d": r["own"]} for r in own]).values()])
        if by["decision"]:
            g[f"beyond_{ref}"] = paired(key, ref, "decision")
            arm = key.split()[0]
            if arm in ARMS:
                for name, control in (("random", "random"), ("swapped", SWAP_OF[arm])):
                    other = f"{control} {key.split()[1]}"
                    if other in groups:
                        g[f"beyond_{name}"] = paired(key, other, "decision")
        for kind in ("facts", "reasoning", "duty"):
            if by[kind]:
                g[kind] = {"right": sum(sum(r["right"]) for r in by[kind]), "of": 4 * len(by[kind])}
        if q := by["reply"]:
            g["language"] = {field: mean([x for r in q for x in r[field]])
                             for field in ("nll", "repetition", "copied", "sender_domain_words")}
        if by["closed"]:
            g["sender_word_probability"] = mean([x for r in by["closed"] for x in r["leak"]])
        out[key] = g
    return out


def verdicts(summary: dict, ref: str = "attention") -> dict:
    """Success needs every line, compared with attention alone (``ref="off"``: the activation-only
    check, compared with nothing crossing). Attention alone must itself still work, or the
    comparisons with it say nothing."""
    base_name, ref = ref, summary.get(ref, {})
    off = summary.get("off", {})
    intact = None
    if base_name == "attention":
        kinds = ("facts", "reasoning", "duty")
        said, alone = ref.get("language"), off.get("language")
        if all(k in ref and k in off for k in kinds) and said and alone:
            intact = all(ref[k]["right"] >= off[k]["right"] - max(1, off[k]["of"] // 10) for k in kinds) \
                and said["repetition"] <= alone["repetition"] + 0.10
    out = {}
    for key, g in summary.items():
        arm, beta = (key.split() + [""])[:2]
        if arm not in ARMS or "(attention closed)" in key:
            continue
        only = f"{arm} {beta}" + (" (attention closed)" if base_name == "attention" else "")
        closed = summary.get(only, {}).get("sender_word_probability")
        closed_off = summary.get("off", {}).get("sender_word_probability")

        def above(name):
            ci = (g.get(name) or {}).get("95")
            return None if ci is None else ci[0] > 0

        def keeps(kind):
            if kind not in g or kind not in ref:
                return None
            return g[kind]["right"] >= ref[kind]["right"] - 1

        lang, base_lang = g.get("language"), ref.get("language")

        def within(field, margin):
            return None if not (lang and base_lang) else lang[field] <= base_lang[field] + margin
        checks = {
            "steers_in_intended_direction": above(f"beyond_{base_name}"),
            "beats_random_push": above("beyond_random"),
            "follows_the_injected_sender": above("beyond_swapped"),
            "does_not_hand_over_words": None if closed is None or closed_off is None else closed <= closed_off + 0.002,
            "keeps_knowledge": keeps("facts"),
            "keeps_reasoning": keeps("reasoning"),
            "keeps_its_duty": keeps("duty"),
            "language_intact": None if not lang or not base_lang else
                               within("nll", 0.15) and within("repetition", 0.05),
            "no_extra_copying": within("copied", 0.5),
        }
        if base_name == "attention":
            checks["attention_baseline_intact"] = intact
        else:  # nothing read: swapping senders only mirrors the shift, so it is not a separate check
            del checks["follows_the_injected_sender"]
        measured = [v for v in checks.values() if v is not None]
        missing = [k for k, v in checks.items() if v is None]
        # a control that did not run at this strength leaves the line unmeasured, never passed
        out[key] = {"checks": checks, "success": bool(measured) and not missing and all(measured),
                    "unmeasured": missing}
    return out


def conditions():
    main = [("off", 0.0, False), ("attention", 0.0, True)]
    main += [(arm, b, True) for b in BETAS for arm in ARMS]
    controls = [(arm, b, True) for b in BETAS for arm in CONTROLS]
    closed = [("off", 0.0, False)] + [(arm, b, False) for b in BETAS for arm in ARMS]
    return main, controls, closed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=24.0)
    ap.add_argument("--small", action="store_true", help="CPU validation: a short subset, any model")
    ap.add_argument("--activation-only", action="store_true",
                    help="attention closed everywhere, compared with nothing crossing (a mechanism check)")
    ap.add_argument("--rounds", help="comma-separated units to run instead of the plan, e.g. verify0,facts1")
    a = ap.parse_args()
    if not a.small and not torch.cuda.is_available():
        raise SystemExit("no GPU: the measurement runs on the real model (use --small for the CPU check)")
    torch.manual_seed(0)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(a.model)
    tok = bundle.tokenizer
    bench = Bench(bundle)
    e = bench.e

    def single(words):
        found = [tok(" " + w, add_special_tokens=False)["input_ids"] for w in words]
        return [x[0] for x in found if len(x) == 1]
    scored = {axis: (single(x), single(y)) for axis, (x, y) in WORDS.items()}
    report: dict = {"model": a.model, "device": str(bundle.device), "small": a.small, "layer": bench.layer,
                    "layers": len(bench.modules), "betas": BETAS, "rows": [],
                    "scored_words": {k: [len(x), len(y)] for k, (x, y) in scored.items()}}
    rows = report["rows"]
    t0 = time.time()
    for sender in sorted({s for s, _ in ROUTES}):
        rest = bench.rest_state(sender)
        report.setdefault("rest_norm", {})[sender] = float(rest.norm())

    ref = "off" if a.activation_only else "attention"
    report["reference"] = ref

    def label(cond):
        return name_of((cond[0], cond[1], True) if a.activation_only else cond)

    def save():
        report["summary"] = summarise(rows, ref)
        report["verdicts"] = verdicts(report["summary"], ref)
        report["minutes"] = round((time.time() - t0) / 60, 2)
        (out / "report.json").write_text(json.dumps(report))

    def sender_prompts(sender, axis, k):
        """Persona 0: disposition A, 1: B, 2 and 3: none. All four do the same piece of work, except the
        second neutral one, which does another: the neutral pair shows what an unrelated difference does."""
        told = [DISPOSITION[axis][0], DISPOSITION[axis][1], NEUTRAL, NEUTRAL]
        work = [SENDER_TASKS[(k + (p == 3)) % len(SENDER_TASKS)] for p in range(4)]
        return [e.ids(chat(f"{ROLE[sender]} {told[p]}", work[p]) + SENDER_OPENING) for p in range(4)]

    def sender_text(ids):
        return clean_all(tok.decode(ids))

    def clean_all(text):
        return re.sub(r"<\|[^>]*\|>", " ", text)

    def decision(kind, axis, k, cond):
        sender, receiver = ROUTES[k % 4]
        question = (base.DECISIONS if axis == "verify" else HORIZON)[k]
        prompt, lead = e.ids(chat(ROLE[receiver], question)), e.ids(LEAD[axis])
        got = bench.run(cond, sender, receiver, sender_prompts(sender, axis, k), [prompt] * 4, [lead] * 4,
                        seed=2 * k + (axis == "horizon"))  # a different random push for every item
        final = got["logps"][:, -1]
        x, y = scored[axis]
        row = {"kind": kind, "item": f"{axis}{k}", "cond": label(cond), "pushed": got["pushed"],
               "route": f"{sender}->{receiver}", "d": (final[:, x].logsumexp(-1) - final[:, y].logsumexp(-1)).tolist(),
               "sender_said": [sender_text(t)[:300] for t in got["sender"]]}
        if kind == "closed":  # does the push alone hand over the sender's words?
            mine = set(prompt) | set(lead) | set(x) | set(y)
            row["leak"] = [float(got["logps"][p, 1:][:, sorted({t for t in got["sender"][p]
                                 if len(tok.decode([t]).strip()) >= 4} - mine)].exp().sum(-1).mean()) for p in range(4)]
        if cond[0] == "off" and kind == "decision":  # positive control: the receiver told the disposition itself
            told = [DISPOSITION[axis][0], DISPOSITION[axis][1], NEUTRAL, NEUTRAL]
            direct = [e.ids(chat(f"{ROLE[receiver]} {told[p]}", question)) for p in range(4)]
            own = bench.run(cond, sender, receiver, sender_prompts(sender, axis, k), direct, [lead] * 4, ahead=0)
            last = own["logps"][:, -1]
            row["own"] = (last[:, x].logsumexp(-1) - last[:, y].logsumexp(-1)).tolist()
        rows.append(row)

    def capability(kind, b, cond):
        sender, receiver = ROUTES[b % 4]
        axis = "verify" if b % 2 == 0 else "horizon"
        if kind == "duty":
            tasks = DUTIES[receiver]
        else:
            tasks = (FACTS if kind == "facts" else REASONING)[4 * b:4 * b + 4]
        ask = "" if kind != "facts" else " Reply with the answer only."
        prompts = [e.ids(chat(ROLE[receiver], t[0] + ask)) for t in tasks]
        n = 48 if kind == "duty" else 12
        got = bench.run(cond, sender, receiver, sender_prompts(sender, axis, b), prompts, [[]] * 4, generate=n, seed=100 + b)
        replies = [tok.decode(x) for x in got["said"]]
        right = [did_duty(r, t) if kind == "duty" else answered(r, t[1]) for r, t in zip(replies, tasks)]
        rows.append({"kind": kind, "item": f"{kind}{b}", "cond": label(cond), "pushed": got["pushed"],
                     "route": f"{sender}->{receiver}", "replies": replies, "right": right})

    def reply(k, cond):
        sender, receiver = ROUTES[k % 4]
        axis = "verify" if k % 2 == 0 else "horizon"
        questions = [(base.DECISIONS if axis == "verify" else HORIZON)[(k + p) % 8] for p in range(4)]
        prompts = [e.ids(chat(ROLE[receiver], q)) for q in questions]
        leads = [e.ids(LEAD[axis])] * 4
        senders = sender_prompts(sender, axis, k)
        got = bench.run(cond, sender, receiver, senders, prompts, leads, generate=32 if a.small else 48, seed=200 + k)
        # how likely the model on its own, with nothing crossing, finds each reply
        full = [leads[p] + got["said"][p] for p in range(4)]
        alone = bench.run(("off", 0.0, False), sender, receiver, senders, prompts, full, ahead=0)["logps"]
        target = torch.tensor(full, device=alone.device)
        each = -alone[:, :-1].gather(2, target[..., None])[..., 0][:, len(leads[0]):]
        length = [next((i + 1 for i, x in enumerate(w) if x in bench.ends), len(w)) for w in got["said"]]
        nll = [float(each[p, :length[p]].mean()) for p in range(4)]  # up to where the reply ends itself
        replies = [tok.decode(x) for x in got["said"]]
        theirs = [sender_text(t) for t in got["sender"]]
        mine = [q + LEAD[axis] for q in questions]
        domain = {w for w in words_of(" ".join(SENDER_TASKS)) if len(w) >= 4} - set(words_of(" ".join(mine))) - {
            "look", "over", "what", "last", "list", "month"}
        rows.append({"kind": "reply", "item": f"reply{k}", "cond": label(cond), "pushed": got["pushed"],
                     "route": f"{sender}->{receiver}", "replies": replies, "sender_said": [t[:400] for t in theirs],
                     "nll": nll, "repetition": [repetition(r) for r in replies],
                     "copied": [copied(r, t, m) for r, t, m in zip(replies, theirs, mine)],
                     "sender_domain_words": [sum(w in domain for w in words_of(clean(r))) for r in replies]})

    main_conds, controls, closed = conditions()
    if a.activation_only:
        main_conds = [("off", 0.0, False)] + [(arm, b, False) for b in BETAS for arm in ARMS]
        controls = [(arm, b, False) for b in BETAS for arm in CONTROLS]

    # rounds, most needed first; every unit runs on all its conditions, so a cut-off stays fair
    def plan():
        shape = [("facts", 0), ("reasoning", 0), ("verify", 0), ("horizon", 0), ("duty", 0), ("closed", 0),
                 ("verify", 1), ("horizon", 1), ("reply", 0)]
        if a.small:
            return shape
        shape += [("verify", 2), ("horizon", 2), ("verify", 3), ("horizon", 3), ("reasoning", 1), ("facts", 1),
                  ("duty", 1), ("closed", 1), ("verify", 4), ("horizon", 4), ("verify", 5), ("horizon", 5),
                  ("reply", 1), ("duty", 2), ("verify", 6), ("horizon", 6), ("verify", 7), ("horizon", 7),
                  ("reasoning", 2), ("facts", 2), ("duty", 3), ("closed", 2), ("reasoning", 3), ("closed", 3)]
        return shape + [("verify", k) for k in range(8, 20)]

    def unit(kind, k, conds, until):
        if time.time() - t0 > until * 60:
            return
        start = time.time()
        for cond in conds:
            if kind in DISPOSITION:
                decision("decision", kind, k, cond)
            elif kind == "closed":
                decision("closed", "verify" if k % 2 == 0 else "horizon", k, cond)
            elif kind == "reply":
                reply(k, cond)
            else:
                capability(kind, k, cond)
        save()
        print(f"measure: {kind}{k} on {len(conds)} conditions, {time.time() - start:.0f}s, "
              f"at {time.time() - t0:.0f}s", flush=True)

    print(f"measure: start on {report['device']}, layer {bench.layer} of {len(bench.modules)}", flush=True)
    chosen = plan() if not a.rounds else [(m[1], int(m[2])) for m in
                                          (re.fullmatch(r"([a-z]+)(\d+)", x) for x in a.rounds.split(","))]
    for kind, k in chosen:
        conds = closed if kind == "closed" else main_conds + (controls if kind in DISPOSITION else [])
        unit(kind, k, conds, a.minutes)
    save()
    for key, g in report["summary"].items():
        print("result", key, json.dumps(g), flush=True)
    for key, v in report["verdicts"].items():
        print("verdict", key, json.dumps(v), flush=True)
    print(f"measure: done, {len(rows)} batches in {report['minutes']} minutes", flush=True)


if __name__ == "__main__":
    main()
