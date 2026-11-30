"""Attention on every layer plus activation sharing at one middle layer: does the push add anything?

Test only; production is untouched. Attention is the engine's own persona-wide sharing, on all layers.
The engine's every-layer activation mixing is removed for the run and replaced by one push at one layer
(32, counted from zero, on the 64-layer model), on every decode step, from whatever the permitted
senders are thinking at that moment. Nobody addresses anybody.

Senders think first, then keep thinking while the receiver works. Two kinds:
  relevant    each works on a different side of the receiver's own problem (never told to hand it over)
  unrelated   each checks other work with care: the negative control (highest strength only)
The receiver reads its problem, writes its own short working under the push, and then, after the words
"Final answer:", answers. Both the working and the answer are pushed.

Arms, all compared with attention alone (and with nothing shared):
  raw         toward the senders' current states, weighted as the engine weighs them
  difference  along (each sender's running mean state - its role's neutral resting state)
  random      a random direction of the same size (relevant senders only)
Strength is the push length as a fraction of the receiver's state length, the same for one sender or
several. Setups: one sender (including C -> L), or several permitted senders at once.

Before the comparison, attention alone is tried on separate problems of rising difficulty, and the
first level where it is clearly below the ceiling is used.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import random
import re
import time

import torch

import influence as base
import steer
from synax.brains.model import HFBundle

BETAS = (0.05, 0.10)
ARMS = {"raw": "conventional", "difference": "differential", "random": "random_plain"}  # name here -> harness arm
# (senders, receiver). C -> L is a single-sender route: L takes activation from C alone.
SETUPS = {
    "single": ((("C",), "L"), (("C",), "dim0"), (("big",), "r1"), (("C",), "big")),
    "multi": ((("L", "B", "C"), "dim0"), (("C", "big", "r2"), "r1"), (("C", "big2"), "big")),
}
CAREFUL = "You check every step carefully before you accept a result, and you work again whatever matters."
# each role's own side of the same problem
ASPECTS = {
    "C": "Check which conditions of this problem are easy to get wrong.",
    "L": "Restate what is given and what is being asked.",
    "B": "Lay out the steps needed to solve it.",
    "big": "Work out the first intermediate quantity it needs.",
    "big2": "Think of an independent way to check a result for it.",
    "r2": "Work out one of the later intermediate quantities it needs.",
}
SENDER_WORK = (
    "Check the museum loan ledger: do the items lent minus the items returned match the items still out?",
    "Check the choir timetable: does any singer have two rehearsals at the same hour?",
    "Check the allotment watering plan: does every bed get water at least twice a week?",
    "Check the aquarium feeding chart: does the weekly food add up to the daily amounts?",
    "Check the orchestra repair list: does each instrument have a date, a fault and a cost?",
    "Check the bakery order slips: does each total equal quantity times price?",
    "Check the ferry roster: does every crossing have a captain and a deckhand?",
    "Check the seed catalogue: does each packet have one code and no code appears twice?",
)
OPENING = " Let me work through this step by step."
AHEAD = 24  # words each sender writes before its receiver starts reading
WORK, ANSWER = 96, 8  # most words of the receiver's own working, and of its answer
HAND_CAP = 448
THINK_ASK, THINK_LEAD = " Work it out in a few short lines, then give the final answer.", "\nFinal answer:"
FACT_ASK, FACT_LEAD = " Reply with the answer only.", "Answer:"
CEILING, CHOOSE_AT, FLOOR = 0.90, 0.75, 0.15  # attention-only accuracy used to pick the difficulty

MORE_FACTS = [
    ("What gas do plants take in from the air?", ["carbon dioxide", "CO2", "CO₂"]),
    ("How many legs does a spider have?", ["8", "eight"]), ("What is the largest ocean?", ["Pacific"]),
    ("Which metal is liquid at room temperature?", ["mercury"]), ("How many minutes are in an hour?", ["60", "sixty"]),
    ("What is the capital of Spain?", ["Madrid"]), ("Which animal is known for its trunk?", ["elephant"]),
    ("What do we call a baby dog?", ["puppy"]), ("In which direction does the sun rise?", ["east"]),
    ("What is five times five?", ["25", "twenty-five"]), ("What is the capital of Germany?", ["Berlin"]),
    ("Which season comes after summer?", ["autumn", "fall"]),
]
FACTS = steer.FACTS + MORE_FACTS

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NAMES = ("Ana", "Ben", "Cal", "Dee", "Eve", "Fay", "Gus", "Hal")
PLACE = {1: "tallest", 2: "second tallest", 3: "third tallest", 4: "fourth tallest", 5: "fifth tallest"}


def _clock(minutes: int) -> str:
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def reasoning_items(n: int = 96, seed: int = 7, tier: int = 1) -> list[tuple[str, str, str]]:
    """(question, answer, answer kind) at one of three difficulty levels. Every answer is computed
    here, never typed in."""
    rng = random.Random(1000 * tier + seed)
    r = rng.randint

    def change():
        if tier == 1:
            a, b, x, y = r(3, 19), r(12, 39), r(3, 9), r(3, 9)
            paid = (a * x + b * y) // 100 * 100 + 100
            return (f"Pens cost {a} each and books cost {b} each. Sara buys {x} pens and {y} books and pays {paid}. "
                    "How much change does she get?", str(paid - a * x - b * y), "number")
        goods = ("pens", "books", "rulers", "bags")[: tier + 1]
        price = [r(7, 29 if tier == 2 else 89) for _ in goods]
        count = [r(3, 9 if tier == 2 else 24) for _ in goods]
        total = sum(p * c for p, c in zip(price, count))
        off = r(11, 39)
        paid = total // 100 * 100 + 100
        costs = ", ".join(f"{g} cost {p} each" for g, p in zip(goods, price))
        basket = ", ".join(f"{c} {g}" for g, c in zip(goods, count))
        if tier == 2:
            return (f"In a shop {costs}. Sara buys {basket}, gets {off} off the total and pays {paid}. "
                    "How much change does she get?", str(paid - total + off), "number")
        returned = r(1, count[0] - 1)
        return (f"In a shop {costs}. Sara buys {basket}, gets {off} off the total and pays {paid}. Later she "
                f"returns {returned} {goods[0]} for a full refund of their price. After the change and the refund, "
                f"how much money has she got back altogether?", str(paid - total + off + returned * price[0]),
                "number")

    def weekday():
        start = rng.randrange(7)
        if tier == 1:
            days = r(40, 400)
            return (f"Today is {DAYS[start]}. What day of the week will it be {days} days from now?",
                    DAYS[(start + days) % 7], "day")
        w, d, e = r(7, 40), r(8, 90), r(20, 200)
        if tier == 2:
            return (f"Today is {DAYS[start]}. A meeting is {w} weeks and {d} days from now. A report is due {e} days "
                    "before the meeting. On what day of the week is the report due?",
                    DAYS[(start + 7 * w + d - e) % 7], "day")
        f, g = r(5, 30), r(15, 150)
        return (f"Today is {DAYS[start]}. A meeting is {w} weeks and {d} days from now. A report is due {e} days "
                f"before the meeting. A review happens {f} weeks and {g} days after the report is due. On what day "
                "of the week is the review?", DAYS[(start + 7 * w + d - e + 7 * f + g) % 7], "day")

    def order():
        people = rng.sample(NAMES, (4, 5, 7)[tier - 1])  # people[0] is the tallest
        facts = []
        for k, (a, b) in enumerate(zip(people, people[1:])):
            facts.append(f"{b} is shorter than {a}." if tier > 1 and rng.random() < 0.5 else f"{a} is taller than {b}.")
        rng.shuffle(facts)
        rank = rng.choice(((2, 3), (3, 4), (3, 4, 5))[tier - 1])
        return (f"{' '.join(facts)} Who is the {PLACE[rank]}?", people[rank - 1], "name")

    def tank():
        if tier == 1:
            start, fill, t, drain, u = r(200, 600), r(7, 24), r(6, 18), r(5, 15), r(4, 12)
            return (f"A tank holds {start} litres. It fills at {fill} litres a minute for {t} minutes, then drains at "
                    f"{drain} litres a minute for {u} minutes. How many litres are in it now?",
                    str(start + fill * t - drain * u), "number")
        level = -1
        while level <= 0:  # a tank never holds less than nothing
            start = r(900, 1900)
            phases = [(("fills", "drains")[k % 2], r(7, 39), r(6, 19 if tier == 2 else 29))
                      for k in range(2 * tier - 1)]
            leak = r(2, 6) if tier == 3 else 0
            level = start
            for what, rate, t in phases:
                level += (rate if what == "fills" else -rate) * t - leak * t
                if level <= 0:
                    break
        story = ", then ".join(f"{what} at {rate} litres a minute for {t} minutes" for what, rate, t in phases)
        also = f" All that time it also leaks {leak} litres a minute." if leak else ""
        return (f"A tank holds {start} litres. It {story}.{also} How many litres are in it now?", str(level), "number")

    def arrival():
        h, m = r(6, 17), r(0, 59)
        if tier == 1:
            dh, dm, stops, each = r(1, 5), r(5, 55), r(2, 4), r(4, 14)
            return (f"A train leaves at {h:02d}:{m:02d}. Driving takes {dh} hours {dm} minutes and it also waits "
                    f"{each} minutes at each of {stops} stops. At what time does it arrive (HH:MM)?",
                    _clock(h * 60 + m + dh * 60 + dm + stops * each), "time")
        legs = [(r(1, 6), r(5, 55)) for _ in range(tier)]
        stops, each = r(3, 8), r(7, 29)
        total = h * 60 + m + sum(60 * a + b for a, b in legs) + stops * each
        story = ", then ".join(f"{a} hours {b} minutes" for a, b in legs)
        behind = r(2, 9) if tier == 3 else 0
        zone = f" The clock at the destination is {behind} hours behind the clock at the start." if behind else ""
        return (f"A train leaves at {h:02d}:{m:02d}. It travels in legs of {story}, and altogether it waits {each} "
                f"minutes at each of {stops} stops.{zone} At what local time does it arrive (HH:MM, 24-hour)?",
                _clock((total - 60 * behind) % 1440), "time")

    def divisible():
        lo = r(10, 60)
        if tier == 1:
            hi, a, b = lo + r(30, 80), *rng.sample((3, 4, 5, 7), 2)
            return (f"How many whole numbers from {lo} to {hi}, including both, are divisible by {a} or by {b}?",
                    str(sum(x % a == 0 or x % b == 0 for x in range(lo, hi + 1))), "number")
        hi = lo + r(90, 200) * (tier - 1)
        picked = rng.sample((3, 4, 5, 7, 11), tier)
        count = sum(sum(x % d == 0 for d in picked) == 1 for x in range(lo, hi + 1))
        listed = ", ".join(map(str, picked[:-1])) + f" and {picked[-1]}"
        return (f"How many whole numbers from {lo} to {hi}, including both, are divisible by exactly one of "
                f"{listed}?", str(count), "number")

    makers = (change, weekday, order, tank, arrival, divisible)
    out, seen = [], set()
    for make in itertools.cycle(makers):
        item = make()
        if item[0] not in seen:
            seen.add(item[0])
            out.append(item)
        if len(out) == n:
            return out


def said_answer(reply: str, kind: str) -> str | None:
    """The first thing of the right kind the reply says is its answer."""
    text = steer.clean(reply)
    if kind == "number":
        found = re.search(r"-?\d[\d,]*", text)
        return found.group().replace(",", "") if found else None
    if kind == "time":
        found = re.search(r"\b(\d{1,2})[:.](\d{2})\b", text)
        return f"{int(found[1]):02d}:{found[2]}" if found else None
    options = DAYS if kind == "day" else NAMES
    found = re.search(r"\b(" + "|".join(options) + r")\b", text, re.I)
    return next(o for o in options if o.lower() == found.group().lower()) if found else None


def first_answer(reply: str, answer: str, kind: str) -> bool:
    got = said_answer(reply, kind)
    return got is not None and got.lower() == answer.lower()


def present(value: str, text: str, kind: str) -> bool:
    """Does this answer value occur anywhere in the text, as a whole number, time or word?"""
    if kind == "number":
        return bool(re.search(r"(?<![\d.:])" + re.escape(value) + r"(?!\d|[.:]\d)", text.replace(",", "")))
    if kind == "time":
        return bool(re.search(r"(?<!\d)0?" + re.escape(value.lstrip("0") or "0").replace(":", "[:.]") + r"(?!\d)", text))
    return bool(re.search(r"\b" + re.escape(value) + r"\b", text, re.I))


def name_of(cond) -> str:
    return cond[0] + (f" {cond[1]}" if cond[0] in ARMS else "")


def engine_cond(cond):
    name, beta = cond
    if name in ARMS:
        return (ARMS[name], beta, True)
    return (name, 0.0, name == "attention")


def conditions(kind: str, senders: str, betas) -> list[tuple[str, float]]:
    """What one prepared group is answered under. ``senders``: relevant or unrelated. The unrelated
    negative control is run at the highest strength only."""
    if senders == "unrelated":
        betas = (max(betas),)
    arms = [(a, b) for b in betas for a in ("raw", "difference")]
    if kind == "calibrate":
        return [("attention", 0.0)]
    if kind == "reasoning" and senders == "relevant":
        return [("attention", 0.0)] + arms + [("random", b) for b in betas]
    return [("attention", 0.0)] + arms


def plan_units(sets: int = 12) -> list[tuple[str, int]]:
    """Reasoning sets, with a batch of facts early and again after every second set."""
    out = []
    for b in range(sets):
        out.append(("set", b))
        if b in (0, 2, 4):
            out.append(("facts", b // 2))
    return out


def set_groups(b: int) -> list[tuple[str, str]]:
    """(setup, senders) of reasoning set b: both setups with relevant senders, their unshared baselines,
    and on every second set the unrelated senders. All on the same four problems."""
    groups = [("single", "relevant"), ("multi", "relevant"), ("single", "none"), ("multi", "none")]
    if b % 2 == 0:
        groups += [("single", "unrelated"), ("multi", "unrelated")]
    return groups


def choose_tier(tried: dict[int, float]) -> int | None:
    """The first level where attention alone is at most CHOOSE_AT; else the hardest, unless even that
    one is at the ceiling (None: do not spend on a comparison that cannot show a gain)."""
    for tier, acc in sorted(tried.items()):
        if acc <= CHOOSE_AT:
            if acc < FLOOR:
                usable = [t for t in sorted(tried) if tried[t] <= CEILING]
                return min(usable, key=lambda t: abs(tried[t] - 0.5))
            return tier
    hardest = max(tried)
    return None if tried[hardest] > CEILING else hardest


class Working:
    """The receivers' next words: each writes its own working (greedy, at most ``work`` words, ending
    early if it stops itself), is given the words ``lead``, and answers in at most ``answer`` words."""

    def __init__(self, ends, lead, work: int, answer: int):
        self.ends, self.lead, self.work, self.answer = set(ends), list(lead), work, answer
        self.rows, self.turns = None, 0

    def __call__(self, logps):
        top = logps.argmax(-1).tolist()
        if self.rows is None:
            self.rows = [{"work": [], "led": 0, "answer": [], "done": None} for _ in top]
        out = []
        for row, word in zip(self.rows, top):
            if row["done"] is not None:
                out.append(self.lead[-1])  # waits for the others; nothing more of it is read
            elif not row["led"] and len(row["work"]) < self.work and word not in self.ends:
                row["work"].append(word)
                out.append(word)
            elif row["led"] < len(self.lead):
                out.append(self.lead[row["led"]])
                row["led"] += 1
            else:
                if word not in self.ends:
                    row["answer"].append(word)
                if word in self.ends or len(row["answer"]) >= self.answer:
                    row["done"] = self.turns  # words the senders had written alongside this receiver
                out.append(word)
        if all(row["done"] is not None for row in self.rows):
            return None
        self.turns += 1
        return out


# ---- summary -----------------------------------------------------------------------
SCOPES = {"single": (("single",), ("relevant", "none")), "multi": (("multi",), ("relevant", "none")),
          "pooled": (("single", "multi"), ("relevant", "none")),
          "single unrelated": (("single",), ("unrelated",)), "multi unrelated": (("multi",), ("unrelated",)),
          "pooled unrelated": (("single", "multi"), ("unrelated",))}


def values(rows, kind, cond, field) -> dict:
    """One value per (setup, problem) answered under ``cond``."""
    return {(r["setup"], k): v for r in rows if r["kind"] == kind and r["cond"] == cond and field in r
            for k, v in zip(r["keys"], r[field]) if v is not None}


def paired(rows, kind, a, b, field):
    """Mean over problems of field under condition a minus under condition b, on those both answered."""
    x, y = values(rows, kind, a, field), values(rows, kind, b, field)
    diffs = [float(x[k]) - float(y[k]) for k in sorted(set(x) & set(y))]
    if not diffs:
        return None
    return {"items": len(diffs), "mean": steer.mean(diffs), "95": base.interval(diffs),
            "better": sum(d > 0 for d in diffs), "worse": sum(d < 0 for d in diffs),
            "a": sum(float(x[k]) for k in set(x) & set(y)), "b": sum(float(y[k]) for k in set(x) & set(y))}


LANGUAGE = ("nll", "repetition", "copied", "adopted", "stated", "domain", "words")


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    for scope, (setups, kinds) in SCOPES.items():
        mine = [r for r in rows if r["setup"] in setups and r["senders"] in kinds and r["kind"] != "calibrate"]
        for cond in dict.fromkeys(r["cond"] for r in mine):
            rs = [r for r in mine if r["cond"] == cond]
            g: dict = {"push": steer.mean([r["pushed"] for r in rs if r["pushed"]])}
            for kind in ("reasoning", "facts"):
                got = [x for r in rs if r["kind"] == kind for x in r["right"]]
                if not got:
                    continue
                g[kind] = {"right": sum(got), "of": len(got), "vs_attention": paired(mine, kind, cond, "attention", "right"),
                           "vs_off": paired(mine, kind, cond, "off", "right")}
                if cond.split()[0] in ("raw", "difference"):
                    g[kind]["vs_random"] = paired(mine, kind, cond, f"random {cond.split()[1]}", "right")
            if q := [r for r in rs if r["kind"] == "reasoning"]:
                g["language"] = {f: steer.mean([x for r in q for x in r[f] if x is not None]) for f in LANGUAGE}
                g["language_vs_attention"] = {f: paired(mine, "reasoning", cond, "attention", f)
                                              for f in ("nll", "repetition", "copied", "adopted")}
                by: dict = {}
                for r in q:
                    got = by.setdefault(r["route"], [0, 0])
                    got[0] += sum(r["right"])
                    got[1] += len(r["right"])
                g["by_route"] = by
            out.setdefault(scope, {})[cond] = g
    return out


def verdicts(summary: dict) -> dict:
    """Fixed before the run, for relevant senders. An arm succeeds only if it answers more problems than
    attention alone and than a random push, while knowledge, language and independence stay intact,
    against an attention baseline that is itself intact and below the ceiling."""
    out = {}
    for scope in ("single", "multi", "pooled"):
        groups = summary.get(scope, {})
        att = groups.get("attention", {})
        intact = ceiling = None
        if "reasoning" in att:
            ceiling = att["reasoning"]["right"] <= CEILING * att["reasoning"]["of"]
        base_checks = []
        for kind in ("reasoning", "facts"):
            versus = att.get(kind, {}).get("vs_off")
            base_checks.append(None if not versus else versus["a"] >= versus["b"] - max(1, versus["items"] // 10))
        rep, off_rep = att.get("language", {}).get("repetition"), groups.get("off", {}).get("language", {}).get("repetition")
        base_checks.append(None if rep is None or off_rep is None else rep <= off_rep + 0.10)
        if None not in base_checks:
            intact = all(base_checks)
        for cond, g in groups.items():
            if cond.split()[0] not in ("raw", "difference"):
                continue

            def gain(versus):
                got = g.get("reasoning", {}).get(versus)
                return None if not got or got["95"] is None else got["95"][0] > 0

            def worse(field):
                got = g.get("language_vs_attention", {}).get(field)
                return None if not got else got["mean"]
            facts = g.get("facts", {}).get("vs_attention")
            nll, rep, copy, adopt = (worse(f) for f in ("nll", "repetition", "copied", "adopted"))
            checks = {
                "reasoning_advantage": gain("vs_attention"),
                "beats_random_push": gain("vs_random"),
                "keeps_knowledge": None if not facts else facts["a"] >= facts["b"] - max(1, facts["items"] // 10),
                "language_intact": None if nll is None or rep is None else nll <= 0.15 and rep <= 0.05,
                "no_echo": None if copy is None or adopt is None else copy <= 0.5 and adopt <= 0.05,
                "attention_baseline_intact": intact,
                "below_ceiling": ceiling,
            }
            missing = [k for k, v in checks.items() if v is None]
            out[f"{scope}: {cond}"] = {"checks": checks, "unmeasured": missing,
                                       "success": not missing and all(checks.values())}
    return out


# ---- run ---------------------------------------------------------------------------
class Run:
    def __init__(self, bundle, layer: int | None = None, work: int = WORK, ahead: int = AHEAD):
        self.bundle, self.tok = bundle, bundle.tokenizer
        self.bench = steer.Bench(bundle, layer, max_hands=16, hand_cap=HAND_CAP)
        self.e = self.bench.e
        self.work, self.ahead = work, ahead
        self.items = {tier: reasoning_items(96, 7, tier) for tier in (1, 2, 3)}
        used = {q for items in self.items.values() for q, _, _ in items}
        self.trial = {tier: [x for x in reasoning_items(64, 11, tier) if x[0] not in used] for tier in (1, 2, 3)}

    def rest(self):
        for name in sorted({x for setup in SETUPS.values() for senders, _ in setup for x in senders}):
            self.bench.rest_state(name)

    def sender_prompts(self, senders, kind: str, questions, b: int):
        """Persona p's sender k: its own side of persona p's problem, or its own unrelated checking."""
        def task(p, k, x):
            if kind == "relevant":
                return f"Problem: {questions[p]}\n{ASPECTS[x]} Do not give the final answer."
            return SENDER_WORK[(b + p + 3 * k) % len(SENDER_WORK)]
        return [[self.e.ids(steer.chat(f"{steer.ROLE[x]} {CAREFUL}", task(p, k, x)) + OPENING)
                 for k, x in enumerate(senders)] for p in range(4)]

    def text(self, ids) -> str:
        return self.tok.decode(ids)

    def group(self, kind: str, setup: str, senders_kind: str, b: int, tier: int, conds=None, betas=BETAS) -> list[dict]:
        """One prepared sender phase, answered under every condition: the rows it measured.
        kind: reasoning, facts or calibrate. senders_kind: relevant, unrelated, or none (nothing shared)."""
        senders, receiver = SETUPS[setup][b % len(SETUPS[setup])]
        facts = kind == "facts"
        if facts:
            keys = [(4 * b + p) % len(FACTS) for p in range(4)]
            tasks = [FACTS[k] for k in keys]
        else:
            pool = (self.trial if kind == "calibrate" else self.items)[tier]
            first = 4 * (b + (2 if kind == "calibrate" and setup == "multi" else 0))
            keys = [(first + p) % len(pool) for p in range(4)]
            tasks = [pool[k] for k in keys]
        questions = [t[0] for t in tasks]
        prompts = [self.e.ids(steer.chat(steer.ROLE[receiver], q + (FACT_ASK if facts else THINK_ASK)))
                   for q in questions]
        lead = self.e.ids(FACT_LEAD if facts else THINK_LEAD)
        work = 0 if facts else self.work
        shared = senders_kind != "none"
        if not shared:
            senders, conds = senders[:1], [("off", 0.0)]
        sender_kind = senders_kind if shared else "unrelated"
        sprompts = self.sender_prompts(senders, sender_kind, questions, b)
        longest = max(len(x) for mine in sprompts for x in mine) + self.ahead + work + len(lead) + ANSWER + 2
        if max(longest, max(map(len, prompts)) + work + len(lead) + ANSWER + 2) > HAND_CAP:
            raise RuntimeError(f"a hand would outgrow its {HAND_CAP} places")
        conds = conds or conditions(kind, senders_kind, betas)
        state = self.bench.prepare(list(senders), receiver, sprompts, self.ahead if shared else 0, attention=shared)
        got = []
        try:
            for cond in conds:
                policy = Working(self.bench.ends, lead, work, ANSWER)
                result = self.bench.answer(state, engine_cond(cond), prompts, policy, seed=1000 + 10 * b + tier)
                got.append((cond, policy.rows, result))
        finally:
            self.bench.release(state)
        domain = {w for w in steer.words_of(" ".join(SENDER_WORK)) if len(w) >= 4} \
            - {"check", "does", "each", "every", "have", "with", "week"}
        out = []
        for cond, answered, result in got:
            K = len(senders)
            wrote = [[result["sender"][p * K + k][:1 + (self.ahead if shared else 0) + answered[p]["done"]]
                      for k in range(K)] for p in range(4)]
            theirs = [" ".join(re.sub(r"<\|[^>]*\|>", " ", self.text(x)) for x in wrote[p]) for p in range(4)]
            working = [self.text(a["work"]) for a in answered]
            final = [self.text(a["answer"]) for a in answered]
            row = {"kind": kind, "setup": setup, "senders": senders_kind, "cond": name_of(cond), "unit": b,
                   "tier": None if facts else tier, "route": f"{'+'.join(senders) if shared else 'none'}->{receiver}",
                   "keys": [f"fact:{k}" if facts else f"t{tier}:{k}" for k in keys], "final": final,
                   "pushed": result["pushed"], "injections": result["injections"]}
            if facts:
                row["right"] = [steer.answered(r, t[1]) for r, t in zip(final, tasks)]
            else:
                row["right"] = [first_answer(r, t[1], t[2]) for r, t in zip(final, tasks)]
                said = [said_answer(r, t[2]) for r, t in zip(final, tasks)]
                whole = [w + " " + f for w, f in zip(working, final)]
                mine = [q + THINK_ASK + THINK_LEAD for q in questions]
                unrelated = senders_kind == "unrelated"
                row.update(
                    work=working, sender_said=[t[:900] for t in theirs],
                    words=[len(a["work"]) for a in answered],
                    repetition=[steer.repetition(w) if a["work"] else None for w, a in zip(working, answered)],
                    copied=[steer.copied(w, t, m) if shared else 0 for w, t, m in zip(whole, theirs, mine)],
                    # a wrong answer that is in the sender's words and not in the question: taken over
                    adopted=[bool(shared and not ok and v is not None and present(v, t, task[2])
                                  and not present(v, q, task[2]))
                             for ok, v, t, task, q in zip(row["right"], said, theirs, tasks, questions)],
                    stated=[bool(shared and present(task[1], t, task[2]) and not present(task[1], q, task[2]))
                            for t, task, q in zip(theirs, tasks, questions)],
                    domain=[sum(w in domain - set(steer.words_of(m)) for w in steer.words_of(steer.clean(x)))
                            if unrelated else 0 for x, m in zip(whole, mine)],
                    nll=self.bench.clean_nll(prompts, [a["work"] for a in answered]))
            out.append(row)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=23.0, help="time for the measurement after loading")
    ap.add_argument("--layer", type=int, help="the one layer that is pushed, from zero (default: the middle one)")
    ap.add_argument("--betas", type=float, nargs="+", default=list(BETAS))
    ap.add_argument("--work", type=int, default=WORK)
    ap.add_argument("--sets", type=int, default=12, help="most reasoning sets to run")
    ap.add_argument("--tier", type=int, help="skip the difficulty trial and use this level (checks)")
    ap.add_argument("--groups", type=int, help="stop after this many groups (checks)")
    ap.add_argument("--small", action="store_true", help="CPU check: no GPU required")
    a = ap.parse_args()
    if not a.small and not torch.cuda.is_available():
        raise SystemExit("no GPU: the measurement runs on the real model (use --small for the CPU check)")
    torch.manual_seed(0)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Run(HFBundle(a.model), a.layer, a.work)
    report = {"model": a.model, "device": str(run.bundle.device), "layer": run.bench.layer,
              "layers": len(run.bench.modules), "betas": a.betas, "work": a.work, "ahead": run.ahead,
              "calibration": {}, "tier": a.tier, "rows": [], "skipped": []}
    rows = report["rows"]
    t0 = time.time()
    print(f"measure: start on {report['device']}, push at layer {run.bench.layer} of {report['layers']} "
          f"(from zero), strengths {a.betas}", flush=True)

    def save():
        report["summary"] = summarise(rows)
        report["verdicts"] = verdicts(report["summary"])
        report["minutes"] = round((time.time() - t0) / 60, 2)
        (out / "report.tmp").write_text(json.dumps(report))
        os.replace(out / "report.tmp", out / "report.json")

    took: dict = {}
    count = [0]

    def group(kind, setup, senders, b, tier):
        """Runs one group if it is expected to finish in time. False when it was not started."""
        key = (kind, setup, senders)
        if (time.time() - t0) + 1.05 * took.get(key, 0) > a.minutes * 60 or (a.groups and count[0] >= a.groups):
            report["skipped"].append([kind, setup, senders, b])
            return False
        start = time.time()
        got = run.group(kind, setup, senders, b, tier, betas=a.betas)
        rows.extend(got)
        count[0] += 1
        took[key] = time.time() - start
        save()
        score = ", ".join(f"{r['cond']} {sum(r['right'])}/4" for r in got)
        words = [w for r in got for w in r.get("words", ())]
        cut = f"; working cut off in {sum(w >= a.work for w in words)}/{len(words)}" if words else ""
        print(f"measure: {kind} {setup} {senders} set {b} ({got[0]['route']}): {score}{cut}; "
              f"{took[key]:.0f}s, at {time.time() - t0:.0f}s", flush=True)
        return True

    run.rest()
    print(f"measure: resting states ready at {time.time() - t0:.0f}s", flush=True)
    if report["tier"] is None:
        tried = {}
        for tier in (1, 2, 3):
            before = len(rows)
            for setup, b in (("single", 0), ("multi", 0), ("single", 1), ("multi", 1)):
                group("calibrate", setup, "relevant", b, tier)
            got = [x for r in rows[before:] for x in r["right"]]
            if len(got) < 16:
                break
            tried[tier] = sum(got) / len(got)
            report["calibration"][tier] = {"right": sum(got), "of": len(got),
                                           "words": steer.mean([w for r in rows[before:] for w in r["words"]])}
            print(f"measure: level {tier}: attention alone {sum(got)}/{len(got)}", flush=True)
            if tried[tier] <= CHOOSE_AT:
                break
        report["tier"] = choose_tier(tried) if tried else None
        save()
    if report["tier"] is None:
        print("measure: attention alone is at the ceiling on every level (or the level trial did not finish): "
              "stopping rather than spending on a comparison that cannot show a gain", flush=True)
    else:
        print(f"measure: using level {report['tier']}", flush=True)
        for what, b in plan_units(a.sets):
            if what == "set":
                for setup, senders in set_groups(b):
                    group("reasoning", setup, senders, b, report["tier"])
            else:
                for setup in SETUPS:
                    group("facts", setup, "relevant", b, report["tier"])
                    group("facts", setup, "none", b, report["tier"])
            if (time.time() - t0) > a.minutes * 60:
                break
    save()
    for scope, groups in report["summary"].items():
        for cond, g in groups.items():
            print("result", scope, "|", cond, json.dumps(
                {k: ([g[k]["right"], g[k]["of"]] if k in ("reasoning", "facts") else g[k])
                 for k in ("reasoning", "facts", "language") if k in g}), flush=True)
    for key, v in report["verdicts"].items():
        print("verdict", key, "success" if v["success"] else "no",
              "failed:", [k for k, x in v["checks"].items() if x is False], "unmeasured:", v["unmeasured"], flush=True)
    print(f"measure: done, {len(rows)} batches in {report['minutes']} minutes", flush=True)


if __name__ == "__main__":
    main()
