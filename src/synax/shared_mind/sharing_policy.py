"""Who may read whom, and who may steer whom: the one mechanical authority for
neural communication (docs/architecture/source/07-neural-communication.md).

Two channels, decided separately. A prompt can be ignored by a model; this
cannot.

  attention   access to information: a hand's query over another hand's
              keys/values, live or finished (SharedAttention).
  activation  direct influence: another hand's hidden states mixed into a
              hand's own (LiveFusion, in-batch fusion and Crossing).

A route closed in one channel says nothing about the other.

Attention is open to the whole persona. B and execution (big R and small r) read
each other's reasoning in both directions, live and finished.

Activation is closed unless the route is listed in ACTIVATION_ROUTES. No route
joins B and execution in either direction: what B and R do about each other's
words, including challenging them, is their own. They also talk explicitly
(B's <assign>, R's OBJECT: and CLARIFY: lines); attention adds to that and
replaces none of it.

A hand's lobe comes from its name. A name no rule recognises has no route in
either channel. Personas never see each other.
"""
import re

MIND = "*"

L, B, C, V = "L", "B", "C", "V"
BIG_R, WORKER = "R", "r"

_LOBE_NAMES = (
    (L, r"L"),
    (B, r"B|b_side|dim\d+"),                              # the standing B, its board edits, B lanes
    (C, r"C|c_live(_x\d+)?|v_live(_x\d+)?|c_score"),      # C, each lane's live verifier, C's judge
    (V, r"V"),
    (BIG_R, r"big\d*"),
    (WORKER, r"r\d+"),
)

# (sender, receiver) pairs open to activation injection. Everything else is closed.
ACTIVATION_ROUTES = frozenset({
    (L, B),
    (B, B),
    (BIG_R, BIG_R), (BIG_R, WORKER),
    (WORKER, WORKER),
    (C, L), (C, B), (C, BIG_R), (C, WORKER), (C, V),
})
# Of those, the routes that stay inside one operational lane.
SAME_LANE_ONLY = frozenset({(BIG_R, WORKER), (WORKER, WORKER)})


# (issuer, target) pairs open to directed attention: drawing a hand's attention
# to a span it may already read. Attention only -- nothing is added to the
# target's states, so a route here opens no activation route. The owner's
# examples are L to B, C on contradicting evidence, B on a requirement and R on
# a discovery; the targets chosen for B, R and r are this build's choice.
# V observes: it directs nobody.
DIRECTION_ROUTES = frozenset({
    (L, B),
    (C, L), (C, B), (C, BIG_R), (C, WORKER), (C, V),
    (B, L), (B, B), (B, BIG_R), (B, WORKER),
    (BIG_R, L), (BIG_R, B), (BIG_R, BIG_R), (BIG_R, WORKER),
    (WORKER, BIG_R), (WORKER, WORKER),
})
# Of those, the routes that stay inside one operational lane.
SAME_LANE_DIRECTION = frozenset({(BIG_R, WORKER), (WORKER, BIG_R), (WORKER, WORKER)})


def lobe_of(name: str) -> str | None:
    """The lobe of a hand, from the last part of its name."""
    leaf = name.rsplit(".", 1)[-1]
    for lobe, pattern in _LOBE_NAMES:
        if re.fullmatch(pattern, leaf):
            return lobe
    return None


def is_verifier_hand(name: str) -> bool:
    """A C hand that works live (not C's after-the-turn judge): it must stay
    visible to those it verifies."""
    return lobe_of(name) == C and name.rsplit(".", 1)[-1] != "c_score"


def is_lane_task(task) -> bool:
    return isinstance(task, tuple) and task[1] != MIND


def _same_persona(a, b) -> bool:
    if isinstance(a, tuple) != isinstance(b, tuple):
        return False
    if not isinstance(a, tuple):  # unscoped legacy tasks: same task only
        return a is not None and a == b
    return a[0] == b[0]


def can_attend(reader_task, reader, source_task, source) -> bool:
    """May a hand of lobe ``reader`` attend to the keys/values of a hand of
    lobe ``source``?"""
    if not _same_persona(reader_task, source_task):
        return False
    if not isinstance(reader_task, tuple):
        return True
    return reader is not None and source is not None


def can_inject(sender_task, sender, receiver_task, receiver) -> bool:
    """May the activations of a hand of lobe ``sender`` be injected into a hand
    of lobe ``receiver``?"""
    if not _same_persona(sender_task, receiver_task):
        return False
    if (sender, receiver) not in ACTIVATION_ROUTES:
        return False
    return (sender, receiver) not in SAME_LANE_ONLY or sender_task == receiver_task


def can_direct(issuer_task, issuer, target_task, target) -> bool:
    """May a hand of lobe ``issuer`` draw the attention of a hand of lobe
    ``target``? What it points at must also pass can_attend for both."""
    if not _same_persona(issuer_task, target_task):
        return False
    if (issuer, target) not in DIRECTION_ROUTES:
        return False
    return (issuer, target) not in SAME_LANE_DIRECTION or issuer_task == target_task
