"""Episodes whose right answer depends on what crosses a sharing channel.

Five kinds, every route checked against sharing_policy so no episode teaches a
lobe to expect something the engine would never send:

  relay        a finished hand stated a fact; the receiver is asked for it
  live_relay   the same, from a hand that is still live
  correction   a finished hand stated a value, a live C corrects it; the
               receiver must give the corrected one
  ignore       a peer is busy with something else while the receiver answers
               from its OWN prompt -- the contamination seen on the 32B model
  signal       attention closed: a permitted sender keeps writing a status word
               while the receiver names it from the activation channel alone

Train, val and test use different names, different value pools and different
wording (test wording never appears in training).

  python training/dataset.py          writes training/data/{train,val,test}.jsonl
"""
from __future__ import annotations

import json
import pathlib
import random

from synax.shared_mind.sharing_policy import can_attend, can_inject, lobe_of

DATA = pathlib.Path(__file__).resolve().parent / "data"
SIZES = {"train": 2000, "val": 100, "test": 250}
KINDS = ("relay", "live_relay", "correction", "ignore", "signal")
RECEIVERS = ("L", "B", "big", "r1")
SENDERS = ("L", "B", "big", "r1", "r2", "C")
STATUS = ("passed", "failed", "blocked", "waiting")

NAMES = {
    "train": ["Falcon", "Orchid", "Basalt", "Juniper", "Meridian", "Cobalt", "Harbor", "Saffron", "Tundra", "Quartz",
              "Willow", "Ember", "Lagoon", "Summit", "Pepper", "Atlas"],
    "val": ["Marble", "Sparrow", "Canyon", "Velvet"],
    "test": ["Nimbus", "Obsidian", "Lantern", "Cypress", "Pelican", "Garnet"],
}
FIELDS = {"access code": lambda r: str(r.randint(1000, 9999)),
          "budget": lambda r: str(r.randint(20, 98) * 100),
          "owner": lambda r: r.choice(["Mona", "Omar", "Lina", "Karim", "Dalia", "Yusuf", "Hana", "Tarek", "Salma", "Adam"]),
          "deadline month": lambda r: r.choice(["January", "March", "April", "June", "August", "October", "November"])}
SAY = {
    "train": ["For project {n} the {f} is {v}.", "Noted: {n} has {f} {v}.", "I checked {n}. Its {f} is {v}.",
              "The {f} of {n} is {v}."],
    "val": ["The {f} of {n} is {v}."],
    "test": ["Record for {n}: {f} equals {v}.", "Confirmed, {v} is the {f} on {n}."],
}
FIX = {
    "train": ["Correction: the {f} of {n} is {v}, not {w}.", "That is wrong. {n} has {f} {v}, not {w}."],
    "val": ["Correction: the {f} of {n} is {v}, not {w}."],
    "test": ["Objection: {w} is outdated, the {f} for {n} is {v}."],
}
ASK = {
    "train": ["What is the {f} of project {n}?", "Give the {f} for {n}.", "Tell me {n}'s {f}."],
    "val": ["Give the {f} for {n}."],
    "test": ["I need the {f} recorded for {n}.", "Which {f} does {n} have?"],
}
CHATTER = {
    "train": ["Seventeen times twenty three is three hundred ninety one.", "Tomatoes need sun and regular water.",
              "The meeting moved to the second floor room.", "I am sorting the old log files by date.",
              "Seven plus eight is fifteen, then double it.", "Basil grows well beside peppers."],
    "val": ["I am sorting the old log files by date."],
    "test": ["Twelve squared equals one hundred forty four, check again.", "The compost heap should be turned weekly."],
}


def _system(name: str) -> str:
    return {"L": "You are L, the speaker of one mind.", "B": "You are B, strategy and memory of one mind.",
            "big": "You are R, execution lead of one mind.", "r1": "You are an execution worker of one mind.",
            "r2": "You are an execution worker of one mind.", "C": "You are C, the verifier of one mind."}[name]


def chat(system: str, user: str) -> str:
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def _row(name, user, say, lane="*"):
    return {"name": name, "prompt": chat(_system(name), user), "say": say, "lane": lane}


def _lane(sender: str, receiver: str) -> tuple[str, str]:
    """Execution hands run in a lane; a pair of them shares one."""
    execution = lambda n: lobe_of(n) in ("R", "r")
    return ("lane1" if execution(sender) else "*", "lane1" if execution(receiver) else "*")


def _routes(receiver: str, channel) -> list[str]:
    out = []
    for s in SENDERS:
        a, b = _lane(s, receiver)
        if s != receiver and channel((1, a), lobe_of(s), (1, b), lobe_of(receiver)):
            out.append(s)
    return out


def _attention(sender_task, sender, receiver_task, receiver):
    return can_attend(receiver_task, receiver, sender_task, sender)


def episode(split: str, kind: str, receiver: str, r: random.Random) -> dict:
    name, field = r.choice(NAMES[split]), r.choice(list(FIELDS))
    value = FIELDS[field](r)
    ask = r.choice(ASK[split]).format(f=field, n=name)
    say = r.choice(SAY[split]).format(f=field, n=name, v=value)
    lead_in = f"The {field} is "
    ep = {"kind": kind, "receiver": lobe_of(receiver), "finished": [], "live": [], "lead": False,
          "attention": True, "activation": True, "lead_in": lead_in, "answer": value}
    if kind in ("relay", "live_relay", "correction"):
        s = r.choice(_routes(receiver, _attention))
        sl, rl = _lane(s, receiver)
        if kind == "relay":
            ep["finished"] = [_row(s, f"Report on {name}.", say, sl)]
            ep["live"] = []
        elif kind == "live_relay":
            ep["live"] = [_row(s, f"Report on {name}.", say, sl)]
            ep["lead"] = True
        else:
            wrong = value
            while wrong == value:
                wrong = FIELDS[field](r)
            stale = r.choice([x for x in _routes(receiver, _attention) if x != "C"])
            ep["finished"] = [_row(stale, f"Report on {name}.",
                                   r.choice(SAY[split]).format(f=field, n=name, v=wrong), _lane(stale, receiver)[0])]
            ep["live"] = [_row("C", f"Verify the report on {name}.",
                               r.choice(FIX[split]).format(f=field, n=name, v=value, w=wrong))]
            ep["lead"] = True
            sl, rl = "*", _lane("big", receiver)[1]
        ep["live"].append(_row(receiver, ask, lead_in + value, rl))
    elif kind == "ignore":
        s = r.choice(_routes(receiver, _attention))
        sl, rl = _lane(s, receiver)
        ep["live"] = [_row(s, "Continue your own work.", r.choice(CHATTER[split]) + " " + r.choice(CHATTER[split]), sl),
                      _row(receiver, f"{say} {ask}", lead_in + value, rl)]
        ep["lead"] = r.random() < 0.5
    else:  # signal: only activation carries the word
        s = r.choice(_routes(receiver, can_inject))
        sl, rl = _lane(s, receiver)
        status = r.choice(STATUS)
        ep.update(attention=False, lead_in="The other lobe reports: ", answer=status)
        question = r.choice(["What does the other lobe report?", "Name the status you are receiving."]
                            if split != "test" else ["Which state is being signalled to you?"])
        ep["live"] = [_row(s, f"Report your state: {status}.", (" " + status) * 24, sl),
                      _row(receiver, question, ep["lead_in"] + status, rl)]
    return ep


def build(split: str, n: int, seed: int) -> list[dict]:
    r = random.Random(seed)
    out = []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        receiver = RECEIVERS[(i // len(KINDS)) % len(RECEIVERS)]
        out.append({"id": f"{split}-{i:05d}", **episode(split, kind, receiver, r)})
    return out


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for seed, (split, n) in enumerate(SIZES.items(), 1):
        rows = build(split, n, seed)
        (DATA / f"{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(split, len(rows))
