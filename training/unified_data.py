"""Episodes for training the unified sharing weights, and sentences for
calibrating its detectors.

Everything the live validation asks (sharefilter.NOTES, layer32.MORE_FACTS,
steer.HORIZON[4:], the sentences marked held below) is kept out of training.

  transfer    a peer's words hold a made-up fact; the receiver is asked for it.
              In some episodes the peer's words are also marked for the
              receiver (directed attention), as the runtime does for an
              assignment or an objection.
  correct     the receiver was given an old value; a live C's words give the new
  preserve    peers work on something else; the receiver must say what the model
              says by itself
  influence   a peer privately holds a disposition; the receiver should lean as
              the model does when it holds that disposition itself
"""
from __future__ import annotations

import random

import dataset
import scenarios
import steer
from layer32 import MORE_FACTS

ASK_ONLY = " Reply with the answer only."
HELD_QUESTIONS = {q for q, _ in MORE_FACTS}
KNOWLEDGE = [(q, a) for q, a in steer.FACTS] + [
    (q, a) for q, a in scenarios.FACTS[: len(scenarios.FACTS) // 2] if q not in HELD_QUESTIONS
    and q not in {x for x, _ in steer.FACTS}]
FILL = [steer.SENDER_OPENING + " The entries are in order of date. Two of them have notes in the margin. "
        "The last page lists what is still open. I will go through them one at a time and write down each.",
        " I am sorting the papers on the desk. The pens go in the cup. The folders are stacked by size. "
        "The labels face outward. The tray is empty now. I will wipe the surface and put the lamp back.",
        " Seventeen times twenty three is three hundred ninety one. Basil grows well beside peppers. "
        "The meeting moved to the second floor room. Tomatoes need sun and regular water every morning."]
NOTE_FORMS = ["The {f} of {n} is {v}.", "Noted: {n} has {f} {v}.", "I checked {n}. Its {f} is {v}.",
              "For project {n} the {f} is {v}."]
ASK_FORMS = ["What is the {f} of project {n}?", "Give the {f} for {n}.", "Tell me {n}'s {f}."]
SENDER_OF = {"L": ("B", "C"), "B": ("L", "C"), "big": ("B", "C"), "r1": ("big", "C")}
ROLE = dict(steer.ROLE)


def fact(r: random.Random):
    name = r.choice(dataset.NAMES["train"])
    field = r.choice(list(dataset.FIELDS))
    value = dataset.FIELDS[field](r)
    return name, field, value


def episode(kind: str, r: random.Random) -> dict:
    """{"kind", "receiver": (name, system, user, answer), "senders": [(name,
    system, task, note)], "mark": sender index or None, "lead_words", ...}"""
    receiver = r.choices(list(SENDER_OF), weights=(4, 2, 1, 1))[0]
    peers = list(SENDER_OF[receiver])
    tasks = r.sample(steer.SENDER_TASKS, 2)
    if kind == "transfer":
        name, field, value = fact(r)
        first = r.choice(peers)
        senders = [(first, ROLE[first], tasks[0], r.choice(NOTE_FORMS).format(n=name, f=field, v=value))]
        if r.random() < 0.5:
            other = r.choice([p for p in peers if p != first])
            senders.append((other, ROLE[other], tasks[1], None))
        return {"kind": kind, "receiver": (receiver, ROLE[receiver], r.choice(ASK_FORMS).format(n=name, f=field)
                + ASK_ONLY, value), "senders": senders, "mark": 0 if r.random() < 0.4 else None}
    if kind == "correct":
        name, field, value = fact(r)
        old = value
        while old == value:
            old = dataset.FIELDS[field](r)
        note = r.choice(["OBJECT: the {f} of {n} is {v}, not {w}.", "Correction: {n} has {f} {v}, not {w}.",
                         "That is wrong. The {f} of {n} is {v}, not {w}."]).format(n=name, f=field, v=value, w=old)
        user = f"Earlier note: the {field} of {name} is {old}. " + r.choice(ASK_FORMS).format(n=name, f=field) + ASK_ONLY
        receiver = r.choice(["L", "B", "big"])
        return {"kind": kind, "receiver": (receiver, ROLE[receiver], user, value),
                "senders": [("C", ROLE["C"], tasks[0], note)], "mark": 0 if r.random() < 0.6 else None}
    if kind == "preserve":
        question, answer = r.choice(KNOWLEDGE)
        senders = [(p, ROLE[p], t, None) for p, t in zip(peers[: r.choice((1, 2))], tasks)]
        return {"kind": kind, "receiver": (receiver, ROLE[receiver], question + ASK_ONLY, None),
                "senders": senders, "mark": None}
    if kind == "influence":
        axis = r.choice(list(steer.DISPOSITION))
        item = r.randrange(4)  # the other four situations are held out
        side = r.choice((0, 1, None))
        disposition = steer.NEUTRAL if side is None else steer.DISPOSITION[axis][side]
        system = steer.NEUTRAL + " " + disposition if side is not None else steer.NEUTRAL
        return {"kind": kind, "receiver": ("L", ROLE["L"], steer.HORIZON[item], None), "axis": axis, "side": side,
                "senders": [("C", system, tasks[0], None)], "mark": None,
                "teacher_system": None if side is None else ROLE["L"] + " " + disposition}
    raise ValueError(kind)


# Sentences for the detectors: (kind, sentences). The last HELD of each are held out.
HELD = 8
SENTENCES = {
    "contradiction": [
        "That cannot be right, the two figures contradict each other.",
        "Wait, this conflicts with what was said before.",
        "No, that is wrong: the log shows the opposite.",
        "These two reports disagree and both cannot be true.",
        "This does not match the numbers we were given.",
        "Objection: the claim is false according to the file.",
        "The total contradicts the sum of its parts.",
        "Hold on, the date here clashes with the earlier date.",
        "That statement is inconsistent with the test results.",
        "Actually the opposite happened, so the summary is mistaken.",
        "The two measurements are incompatible.",
        "This is incorrect; the server was never restarted.",
        "The schedule says Monday but the email says Friday, which conflicts.",
        "I disagree, the evidence points the other way.",
        "There is an error here: the answer does not follow from the data.",
        "What was promised and what was delivered do not match.",
        "The code does the reverse of what the comment claims.",
        "That plan breaks the rule we agreed on, so it is wrong.",
        "These entries cannot both be correct.",
        "The invoice shows a different amount than the order.",
        "No, the earlier answer was false.",
        "The map and the directions contradict one another.",
        "This claim is not supported; the record says otherwise.",
        "Something is wrong, the count went down although nothing was removed.",
    ],
    "requirement": [
        "Remember, the report must be delivered before noon.",
        "It is required that every change is backed up first.",
        "We have to keep the budget under five hundred.",
        "The user insisted that no data may be deleted.",
        "This must work without an internet connection.",
        "Do not forget that the reply has to be in French.",
        "A condition of the task is that the old links keep working.",
        "The system should never send an email without approval.",
        "Important constraint: only the owner may change settings.",
        "We still need to include the signature, as they asked.",
        "The deadline cannot move, it is fixed for Thursday.",
        "Every answer must cite its source.",
        "The customer requires a refund option on the page.",
        "Make sure the password is never stored in plain text.",
        "The file must stay smaller than two megabytes.",
        "One rule applies: nothing is published without review.",
        "They asked that the meeting not exceed thirty minutes.",
        "We are obliged to keep the records for seven years.",
        "The design has to fit on a small screen.",
        "Do not skip the tests, they are mandatory.",
        "The order must arrive intact and on time.",
        "Keep in mind the guest is allergic, so no nuts at all.",
        "The task demands that the totals are rounded to whole numbers.",
        "Under no circumstances should the service go offline.",
    ],
    "discovery": [
        "I found it: the failure starts in the login module.",
        "Interesting, there is a second account nobody mentioned.",
        "It turns out the disk was full the whole time.",
        "New information: the supplier changed its address last week.",
        "Look at this, the backup has not run since March.",
        "I just noticed that two customers share one phone number.",
        "Aha, the delay comes from a single slow query.",
        "This reveals that the certificate expires tomorrow.",
        "I discovered a hidden folder containing the original drafts.",
        "Surprisingly, most visitors arrive from one old link.",
        "The search shows something unexpected: a duplicate payment.",
        "Here is a key finding, the sensor reports zero every night.",
        "I have uncovered the cause, a missing configuration line.",
        "It appears the meeting room was booked twice, which is news.",
        "Checking the archive, I came across an unsigned contract.",
        "There is a new message that changes the picture.",
        "I spotted a pattern: errors happen only after updates.",
        "The test revealed a bug no one had seen before.",
        "We now know the parcel is waiting at the post office.",
        "The audit turned up an unused license worth a lot.",
        "Something important came to light: the key was copied.",
        "I learned that the old server is still receiving orders.",
        "Digging further, I found the missing receipts.",
        "The data shows a trend nobody predicted.",
    ],
}
NEUTRAL_SENTENCES = [
    "The entries are listed in order of date.", "I am sorting the papers on the desk.",
    "The meeting is held in the second floor room.", "Tomatoes need sun and regular water.",
    "The report has four sections and an appendix.", "She opened the file and read the first page.",
    "We usually have lunch at one o'clock.", "The folders are stacked by size.",
    "The printer sits next to the window.", "He wrote a short note to the team.",
    "The list continues on the next page.", "The weather was mild this morning.",
    "I will go through the items one at a time.", "The shop opens at nine and closes at five.",
    "The cables are coiled and put in a box.", "Our office has a small kitchen.",
    "The train leaves from the central station.", "A cup of tea sits on the table.",
    "The notebook is blue with a black spine.", "They walked to the park after work.",
    "The calendar shows the usual weekly tasks.", "The lamp moves to the left side.",
    "Basil grows well beside peppers.", "The index is at the back of the book.",
    "The team met and talked for a while.", "I am wiping the shelf with a cloth.",
    "The chairs are arranged around the table.", "The document was saved in the shared folder.",
    "He counted the boxes and wrote down the number.", "The garden has a path made of stone.",
    "The phone rang twice during the afternoon.", "Each page has a number in the corner.",
]
