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


def weights(model):
    return [getattr(l.self_attn, n).weight.detach().clone() for l in model.model.layers for n in learning.TARGETS]


def test_every_scored_turn_updates_the_weights_behind_the_gate(real, tmp_path):
    model, tok = real
    memo = {id(t): t for t in list(model.parameters()) + list(model.buffers())}
    shadow = copy.deepcopy(model, memo)           # shares the frozen base tensors: no second copy of the model
    learner = Learner(model, shadow, tok, str(tmp_path), steps=3, lr=5e-5)
    base = weights(model)
    # earlier, already-learned turns of both signs: the held-out evidence the gate leans on
    ids = []
    for t in TASKS[:3]:
        ids += [learner.add_example("alice", *ex(t, True), 0.8), learner.add_example("alice", *ex(t, False), -0.6)]
    Examples(str(tmp_path), "alice").mark_used(ids, "v0000")

    # a benign turn: C scored the split well
    learner.add_example("alice", *ex(TASKS[4], True), 0.9, source="turn 1")
    out = learner.after_turn("alice")
    print("\nbenign turn:", out)
    assert out["promoted"] and Registry(str(tmp_path), "alice").current == out["version"]
    live = weights(model)
    assert any(not torch.equal(a, b) for a, b in zip(live, base))            # the serving weights really moved
    assert Examples(str(tmp_path), "alice").all()[-1]["used_in"] == out["version"]

    # a poisoned turn: a huge reward for the opposite of everything learned; the gate refuses it
    learner.add_example("alice", *ex(TASKS[5], False), 1.0, source="poison")
    learner.add_example("alice", *ex(TASKS[5], True), -1.0, source="poison")
    learner.steps, learner.lr = 8, 2e-3
    bad = learner.after_turn("alice")
    print("poisoned turn:", bad)
    assert not bad["promoted"] and all(torch.equal(a, b) for a, b in zip(weights(model), live))  # live untouched
    assert Registry(str(tmp_path), "alice").current == out["version"]         # the good version still serves

    # rollback restores the frozen baseline exactly
    assert learner.rollback("alice") is None
    assert all(torch.equal(a, b) for a, b in zip(weights(model), base))
    # adapters belong to one persona
    assert Registry(str(tmp_path), "bob").current is None and Examples(str(tmp_path), "bob").all() == []
