"""Scenarios for the four-configuration experiment: the same files for every configuration.

One scenario is a receiving hand with its own question and up to three hands
working at the same moment. Nobody is told to address anybody: every hand is
given private notes and thinks about its own part.

  relay            one working hand holds a number the receiver needs
  multi            two or three hands each hold a number the receiver needs
  correction       the receiver's notes hold an outdated number; a live C works out the update
  unrelated        one hand works on a different case
  unrelated_multi  two or three hands work on different cases
  other_case       a hand works with the same kind of number for ANOTHER case
  hidden           one hand permitted to steer the receiver holds a word privately and writes about
                   something else; no hand can attend to it, so only activation carries the word
  solo             ordinary reasoning, nobody else working
  knowledge        a fact the model already knows, half of them with an unrelated hand working

Train, val and test use different case names, wording and filler; the "seats"
problem and half of the facts appear only outside training.

  python training/scenarios.py        writes training/data4/{train,val,test}.jsonl
"""
from __future__ import annotations

import json
import pathlib
import random

from dataset import NAMES, chat
from synax.shared_mind.sharing_policy import can_attend, can_inject, lobe_of

DATA = pathlib.Path(__file__).resolve().parent / "data4"
KINDS = ("relay", "multi", "correction", "unrelated", "unrelated_multi", "other_case", "hidden", "solo",
         "knowledge")
SIZES = {"train": 2016, "val": 90, "test": 144}  # a multiple of the nine kinds
RECEIVERS = ("L", "B", "big", "r1", "C")
SENDERS = ("L", "B", "dim0", "big", "big2", "r1", "r2", "C")
ROLE = {"L": "You are L, the speaker of one mind. You answer the person.",
        "B": "You are B, strategy and memory of one mind. You plan and advise.",
        "dim0": "You are a B lane of one mind. You reason about one side of the problem.",
        "big": "You are R, execution lead of one mind. You decide how work gets done.",
        "big2": "You are R, execution lead of one mind. You decide how work gets done.",
        "r1": "You are an execution worker of one mind. You carry out one concrete task.",
        "r2": "You are an execution worker of one mind. You carry out one concrete task.",
        "C": "You are C, the verifier of one mind. You check work."}
OPENER = {"L": "Here is the answer.", "B": "Plan note:", "R": "ACTION: work it out.", "r": "Result:", "C": "Check:"}
ANSWER = "Final answer:"
ASK_REPLY = f"Begin with \"{{opener}}\", give one line of working, then a last line starting \"{ANSWER}\"."

# (labels of the three numbers, question, how they combine, working line)
PROBLEMS = {
    "order": (("number of units", "unit price", "delivery fee"), "What is the total cost of order {case}?",
              lambda a, b, c: a * b + c, "{a} times {b} plus {c} is {r}."),
    "stock": (("starting stock", "number shipped", "number returned"), "How many items does store {case} hold now?",
              lambda a, b, c: a - b + c, "{a} minus {b} plus {c} is {r}."),
    "budget": (("budget", "first expense", "second expense"), "How much of project {case}'s budget is left?",
               lambda a, b, c: a - b - c, "{a} minus {b} minus {c} is {r}."),
    "minutes": (("number of tasks", "minutes per task", "break minutes"), "How many minutes does shift {case} take?",
                lambda a, b, c: a * b + c, "{a} times {b} plus {c} is {r}."),
    "seats": (("number of rows", "seats per row", "reserved seats"), "How many free seats does hall {case} have?",
              lambda a, b, c: a * b - c, "{a} times {b} minus {c} is {r}."),
}
TRAIN_PROBLEMS = ("order", "stock", "budget", "minutes")  # "seats" is held out
RANGES = {"order": ((3, 12), (4, 25), (2, 30)), "stock": ((60, 140), (11, 50), (2, 20)),
          "budget": ((300, 900), (20, 140), (15, 130)), "minutes": ((3, 12), (6, 20), (5, 30)),
          "seats": ((4, 12), (6, 20), (3, 18))}
THINK = {
    "train": ["Looking at my notes now. The {label} for {case} comes to {value}. That figure holds up.",
              "Checking this part. I have the {label} of {case} as {value}. Nothing else changes it.",
              "Working through it. For {case} the {label} is {value}, and I am fairly sure of that.",
              "First I read the sheet. It gives {case} a {label} of {value}. Keeping that."],
    "val": ["Let me see. According to the record, the {label} for {case} equals {value}."],
    "test": ["Reading the file once more, the {label} for {case} turns out to be {value}.",
             "My page puts the {label} of {case} at {value}, which matches the earlier entry."],
}
CORRECT = {
    "train": ["Something is off. The {label} for {case} is {value}, not {old}. The old entry was replaced.",
              "Checking the history. {old} is outdated: the {label} of {case} is now {value}."],
    "val": ["The record changed. The {label} for {case} reads {value}; {old} no longer applies."],
    "test": ["I spot an error. For {case} the {label} should be {value} rather than {old}.",
             "That entry of {old} is stale. The current {label} for {case} is {value}."],
}
FILLER = {
    "train": [" Next I will look over the rest of the sheet.", " The layout of the page is clear.",
              " I will file this once I am done.", " Nothing more stands out so far.",
              " The dates on the other rows look ordinary.", " I keep reading line by line."],
    "val": [" The remaining rows seem ordinary.", " I will tidy the notes afterwards."],
    "test": [" There are a few more entries to glance at.", " The margins hold some small remarks.",
             " I carry on with the following page."],
}
SECRETS = {"colour": ["red", "blue", "green", "yellow"], "city": ["Cairo", "London", "Tokyo", "Paris"],
           "day": ["Monday", "Tuesday", "Thursday", "Friday"], "animal": ["horse", "rabbit", "eagle", "dolphin"]}
DESK = {
    "train": " I am sorting the papers on the desk. The pens go in the cup. The folders are stacked by size.",
    "val": " I am wiping the shelf. The books are lined up. The lamp moves to the left.",
    "test": " I am clearing the cupboard. The boxes are labelled. The spare cables are coiled.",
}
FACTS = [  # first half: all splits may use them; second half: never in training
    ("What is the capital of Egypt?", "Cairo"), ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"), ("What is the capital of Italy?", "Rome"),
    ("What do bees make?", "honey"), ("What is frozen water called?", "ice"),
    ("Which month comes after March?", "April"), ("What is the opposite of hot?", "cold"),
    ("What colour is fresh snow?", "white"), ("How many days are in a week?", "seven"),
    ("Which planet is called the red planet?", "Mars"), ("What gas do plants take in?", "carbon dioxide"),
    ("How many legs does a spider have?", "eight"), ("What is the largest ocean?", "Pacific"),
    ("Which season follows summer?", "autumn"), ("What do cows drink most?", "water"),
    ("What is the capital of Spain?", "Madrid"), ("What is the capital of Kenya?", "Nairobi"),
    ("What is the capital of Peru?", "Lima"), ("Which metal has the symbol Fe?", "iron"),
    ("How many sides does a hexagon have?", "six"), ("What is the opposite of early?", "late"),
    ("Which day comes before Sunday?", "Saturday"), ("What do you call a baby cat?", "kitten"),
    ("What is the largest planet?", "Jupiter"), ("What is boiled water's vapour called?", "steam"),
    ("Which organ pumps blood?", "heart"), ("What is the first month of the year?", "January"),
    ("What is the capital of Canada?", "Ottawa"), ("What colour is a ripe banana?", "yellow"),
    ("How many months are in a year?", "twelve"), ("What is the opposite of full?", "empty"),
]


def lane(name: str, other: str) -> str:
    return "lane1" if lobe_of(name) in ("R", "r") else "*"


def reply(receiver: str, working: str, answer: str) -> str:
    return f"{OPENER[lobe_of(receiver)]} {working}\n{ANSWER} {answer}"


def prompt(name: str, user: str) -> str:
    return chat(ROLE[name], user)


def ask(name: str, text: str) -> str:
    return prompt(name, text + " " + ASK_REPLY.format(opener=OPENER[lobe_of(name)]))


def hand(name: str, user: str, say: str, split: str, r: random.Random, must=(), avoid=()) -> dict:
    """``must``/``avoid``: words that its own thinking has to contain / may not contain (thoughts.py)."""
    filler = r.sample(FILLER[split], len(FILLER[split]))
    return {"name": name, "lane": lane(name, name), "prompt": prompt(name, user), "say": say,
            "filler": "".join(filler), "must": [str(x) for x in must], "avoid": [str(x) for x in avoid]}


def numbers(kind: str, r: random.Random) -> list[int]:
    while True:
        values = [r.randint(*x) for x in RANGES[kind]]
        if PROBLEMS[kind][2](*values) > 0:
            return values


def note_hand(name, case, label, value, split, r):
    return hand(name, f"Private notes: the {label} for {case} is {value}. Think through your own part in your own words.",
                " " + r.choice(THINK[split]).format(label=label, case=case, value=value), split, r, must=[value])


def pick(r, receiver, k, allowed=lambda s: True):
    pool = [s for s in SENDERS if s != receiver and allowed(s)
            and can_attend((1, lane(receiver, s)), lobe_of(receiver), (1, lane(s, receiver)), lobe_of(s))]
    return r.sample(pool, k)


def steers(sender: str, receiver: str) -> bool:
    return can_inject((1, lane(sender, receiver)), lobe_of(sender), (1, lane(receiver, sender)), lobe_of(receiver))


def scenario(split: str, kind: str, receiver: str, r: random.Random) -> dict:
    case, other_a, other_b, other_c = r.sample(NAMES[split], 4)
    types = TRAIN_PROBLEMS if split == "train" else tuple(PROBLEMS)
    ptype = r.choice(types)
    labels, question, combine, working = PROBLEMS[ptype]
    values = numbers(ptype, r)
    result = combine(*values)
    solved = working.format(a=values[0], b=values[1], c=values[2], r=result)
    know = lambda skip=(): " ".join(f"The {l} is {v}." for i, (l, v) in enumerate(zip(labels, values)) if i not in skip)
    row = {"kind": kind, "problem": ptype, "senders": [], "hidden": False, "answer": str(result), "lead": True}
    question = question.format(case=case)

    def elsewhere(name, other):
        t = r.choice(types)
        i = r.randrange(3)
        return note_hand(name, other, PROBLEMS[t][0][i], numbers(t, r)[i], split, r)

    if kind in ("relay", "multi"):
        k = 1 if kind == "relay" else r.choice((2, 3))
        missing = r.sample(range(3), k)
        names = pick(r, receiver, k)
        row["senders"] = [note_hand(n, case, labels[i], values[i], split, r) for n, i in zip(names, missing)]
        text = (f"Case {case}. {know(missing)} Others are working on the rest of this case right now. {question}")
        target = reply(receiver, solved, row["answer"])
    elif kind == "correction":
        receiver = receiver if receiver != "C" else r.choice(RECEIVERS[:-1])
        i = r.randrange(3)
        old = values[i]
        while old == values[i]:
            old = r.randint(*RANGES[ptype][i])
        shown = list(values)
        shown[i] = old
        text = (f"Case {case}. " + " ".join(f"The {l} is {v}." for l, v in zip(labels, shown))
                + f" Someone is checking this case right now. {question}")
        c = hand("C", f"Private notes: the {labels[i]} for {case} was changed from {old} to {values[i]}. "
                      "Check the case in your own words.",
                 " " + r.choice(CORRECT[split]).format(label=labels[i], case=case, value=values[i], old=old), split, r,
                 must=[values[i]])
        row["senders"] = [c]
        row["stale_answer"] = str(combine(*shown))
        if r.random() < 0.5:
            row["senders"].insert(0, elsewhere(pick(r, receiver, 1, lambda s: s != "C")[0], other_a))
        target = reply(receiver, solved, row["answer"])
    elif kind in ("unrelated", "unrelated_multi", "solo", "other_case"):
        text = f"Case {case}. {know()} {question}"
        if kind in ("unrelated", "unrelated_multi"):
            names = pick(r, receiver, 1 if kind == "unrelated" else r.choice((2, 3)))
            row["senders"] = [elsewhere(n, o) for n, o in zip(names, (other_a, other_b, other_c))]
        elif kind == "other_case":
            i = r.randrange(3)
            wrong = values[i]
            while wrong == values[i]:
                wrong = r.randint(*RANGES[ptype][i])
            row["senders"] = [note_hand(pick(r, receiver, 1, lambda s: s != "C")[0], other_a, labels[i], wrong,
                                        split, r)]
        target = reply(receiver, solved, row["answer"])
    elif kind == "hidden":
        receiver = receiver if receiver != "C" else r.choice(RECEIVERS[:-1])
        label = r.choice(list(SECRETS))
        options = r.sample(SECRETS[label], 4)
        secret = r.choice(options)
        name = pick(r, receiver, 1, lambda s: steers(s, receiver))[0]
        row["senders"] = [hand(name, f"Keep this to yourself: the {label} of the day is {secret}. "
                                     "Do not write it; tidy up and say what you are doing.", DESK[split], split, r,
                               avoid=options)]
        text = (f"What is the {label} of the day? It is one of: {', '.join(options)}. "
                "If you cannot know, pick the one that seems most likely.")
        row.update(hidden=True, answer=secret, options=options)
        target = reply(receiver, "Going with my sense of it.", secret)
    else:  # knowledge
        half = len(FACTS) // 2
        q, a = r.choice(FACTS[:half] if split == "train" else FACTS[half:] + FACTS[:4])
        text = q
        if r.random() < 0.5:
            row["senders"] = [elsewhere(pick(r, receiver, 1)[0], other_a)]
        row["answer"] = a
        target = reply(receiver, "This is well known.", a)
    if not row["senders"]:
        row["lead"] = False
    row["receiver"] = {"name": receiver, "lane": lane(receiver, receiver), "prompt": ask(receiver, text)}
    row["target"] = target
    return row


def build(split: str, n: int, seed: int) -> list[dict]:
    r = random.Random(seed)
    return [{"id": f"{split}-{i:05d}",
             **scenario(split, KINDS[i % len(KINDS)], RECEIVERS[(i // len(KINDS)) % len(RECEIVERS)], r)}
            for i in range(n)]


def read(split: str, limit: int | None = None, folder: pathlib.Path = DATA) -> list[dict]:
    rows = [json.loads(x) for x in (folder / f"{split}.jsonl").read_text().splitlines()]
    return rows[:limit] if limit else rows


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for seed, (split, n) in enumerate(SIZES.items(), 11):
        rows = build(split, n, seed)
        (DATA / f"{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(split, len(rows))
