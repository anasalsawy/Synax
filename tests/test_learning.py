"""Per-turn learning from C's scores, behind the gate (PIAR: frozen baseline, held-out validation, rollback).
Runs on the real Qwen3-0.6B (CPU)."""
import copy
import os

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from synax.brains import learning
from synax.brains.learning import Examples, Learner, Registry

PATH = os.environ.get("SYNAX_MODEL", "/home/claude/realtest/model")
pytestmark = pytest.mark.skipif(not os.path.exists(PATH), reason="needs the real model at SYNAX_MODEL")
TASKS = ["fetch three web pages and summarise each", "run the unit tests, the linter and the type checker",
         "download two files and convert both", "check four servers for disk space", "resize five images",
         "translate three paragraphs into Arabic"]


@pytest.fixture(scope="module")
def real():
    tok = AutoTokenizer.from_pretrained(PATH)
    return AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32).eval(), tok


def ex(task, split):
    prompt = f"Big R assignment: {task}.\n\nBig R:\n"
    text = ("The parts are independent, so I start workers now. <spawn>first part</spawn> <spawn>second part</spawn>"
            if split else "I will do the parts one at a time and wait for each.")
    return prompt, text


def fingerprint(model):
    return {k: (float(v.sum(dtype=torch.float64)), *map(float, torch.aminmax(v))) for k, v in model.state_dict().items()}


def test_every_lobe_learns_its_own_adapter_behind_the_gate(real, tmp_path):
    """L, B and R each have their own lessons and their own adapter lineage; only promoted roles are installed, for
    that persona and role only; the base weights never move; checkpoints keep optimizer state and reload identical."""
    model, tok = real
    memo = {id(t): t for t in list(model.parameters()) + list(model.buffers())}
    shadow = copy.deepcopy(model, memo)           # shares the frozen base tensors: no second copy of the model
    installed = {}
    learner = Learner(shadow, tok, str(tmp_path), steps=3, lr=5e-5, tolerance=0.15,
                      install=lambda p, r, st, meta: installed.__setitem__((p, r), (st, meta)) if st else installed.pop((p, r), None))
    base = fingerprint(model)
    ex_store = Examples(str(tmp_path), "alice")
    for role in ("L", "B", "R"):                  # earlier, already-learned turns of both signs per role
        ids = []
        for t in TASKS[:3]:
            ids += [learner.add_example("alice", *ex(t, True), 0.8, role=role), learner.add_example("alice", *ex(t, False), -0.6, role=role)]
        ex_store.mark_used(ids, "v0000")
    for role in ("L", "B", "R"):                  # this turn: every lobe scored for its own decision
        learner.add_example("alice", *ex(TASKS[4], True), 0.9, source="turn 1", role=role)
    out = learner.after_turn("alice")
    print("\nper-role gate:", {r: (o["version"], o["promoted"], o["own_ok"], o["gap_ok"], o["general_ok"]) for r, o in out["roles"].items()})
    assert set(out["roles"]) == {"L", "B", "R"}
    promoted = [r for r, o in out["roles"].items() if o["promoted"]]
    assert promoted, "at least one role's benign lesson must pass the gate"
    for role, o in out["roles"].items():
        m = Registry(str(tmp_path), "alice", role).meta(o["version"])
        assert m["has_optimizer"] and m["sha256"] and m["step"] > 0
        assert m["grad_norms"] and all(g == g and g < float("inf") for g in m["grad_norms"]) and max(m["grad_norms"]) > 0
        assert (("alice", role) in installed) == o["promoted"]               # only promoted roles go live
        assert all(e["used_in"] == o["version"] for e in ex_store.all(role) if e["source"] == "turn 1")
    assert all(k[0] == "alice" for k in installed)
    assert fingerprint(model) == base                                       # the base weights never move
    # durable: a new learner (restart) reinstalls the very same accepted weights
    again = {}
    l2 = Learner(shadow, tok, str(tmp_path), install=lambda p, r, st, meta: again.__setitem__((p, r), st))
    assert sorted(l2.restore("alice")) == sorted(promoted)
    for role in promoted:
        a, b = installed[("alice", role)][0], again[("alice", role)]
        assert all(torch.equal(a[k][0], b[k][0]) and torch.equal(a[k][1], b[k][1]) for k in a)
    # continued learning resumes from the accepted step and optimizer
    role = promoted[0]
    step1 = out["roles"][role]["step"]
    learner.add_example("alice", *ex(TASKS[5], True), 0.9, source="turn 2", role=role)
    assert learner.after_turn("alice")["roles"][role]["step"] > step1
    # a poisoned lesson for R is refused and what serves R stays as it was
    served = installed.get(("alice", "R"))
    learner.add_example("alice", *ex(TASKS[5], False), 1.0, source="poison", role="R")
    learner.add_example("alice", *ex(TASKS[5], True), -1.0, source="poison", role="R")
    learner.steps, learner.lr = 8, 2e-3
    bad = learner.after_turn("alice")["roles"]["R"]
    print("poisoned gate:", bad["promoted"], bad["own_ok"], bad["gap_ok"], bad["general_ok"])
    assert not bad["promoted"] and installed.get(("alice", "R")) is served
    # rollback reinstalls the previous version, or clears the slot at the baseline
    for r in list(promoted):
        learner.rollback("alice", r)
    assert learner.rollback("alice", "L") is None and ("alice", "L") not in installed
    # adapters belong to one persona and one role
    assert Registry(str(tmp_path), "bob", "R").current is None and Examples(str(tmp_path), "bob").all() == []
    learning.detach(shadow)
