"""Who may see whose cognition: the one mechanical authority for the B-R
boundary (docs/architecture/README.md).

Every neural channel asks here -- live shared attention and finished history
(SharedAttention.layout / finish_step), in-batch activation fusion and
Crossing (LiveFusion). A prompt can be ignored by a model; this cannot.

Two domains inside one persona:

  mind  task=(persona, "*")   L, B, C, V and thinking lanes -- the strategic mind
  lane  task=(persona, key)   one execution lane: its big R, workers and verifier

A mind hand reads the mind and every lane (B and L see what execution sees
without R having to restate it). A lane hand reads every execution lane of its
persona, its own and the others, and nothing of the mind: no mind hand and no
mind history. What R knows about the wider objective is exactly what its
assignment text, and other lanes' execution, say. Personas never see each
other.
"""

MIND = "*"


def is_verifier_hand(name: str) -> bool:
    role = name.rsplit(".", 1)[-1].lower()
    return role in {"c", "c_live", "v_live"} or role.startswith(("c_live_x", "v_live_x"))


def is_lane_task(task) -> bool:
    return isinstance(task, tuple) and task[1] != MIND


def can_read(reader_task, source_task) -> bool:
    """May a hand registered with ``reader_task`` receive anything (attention
    keys/values, activations) from a hand registered with ``source_task``?"""
    if isinstance(reader_task, tuple) != isinstance(source_task, tuple):
        return False
    if not isinstance(reader_task, tuple):  # unscoped legacy tasks: same task only
        return reader_task is not None and reader_task == source_task
    if reader_task[0] != source_task[0]:
        return False
    return reader_task[1] == MIND or source_task[1] != MIND
