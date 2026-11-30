"""The share-filter harness: its decode path is the engine's, and each filter does what it says."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import sharefilter as sf  # noqa: E402

from test_comprehension import Bundle, tiny  # noqa: E402


class Chars:
    """Stands in for a tokenizer: the harness only needs ids for the activation-free paths here."""
    eos_token_id = 0
    all_special_ids = [0]


def read(model, spec, activation="off", words=6):
    """The receiver's logits while it writes ``words`` fixed words beside two live senders."""
    b = Bundle(model)
    b.tokenizer = Chars()
    bench = sf.Bench(b)
    bench.configure(spec, activation)
    t = lambda xs: torch.tensor([xs])
    try:
        for name, prompt in (("B", [3, 4, 5]), ("C", [6, 7])):
            bench.s.claim_hands([name], sf.TASK)
            bench.s.set_prompt_len(name, len(prompt))
            bench.s.prefill(name, t(prompt))
        for k in range(5):
            bench.s.step(["B", "C"], torch.tensor([[10 + k], [20 + k]]))
        bench.s.claim_hands(["L"], sf.TASK)
        bench.s.set_prompt_len("L", 4)
        got = [bench.s.prefill("L", t([8, 9, 10, 11]))[0]]
        for k in range(words):
            got.append(bench.s.step(["L", "B", "C"], torch.tensor([[12 + k], [30 + k], [40 + k]]))[0])
        return torch.stack(got).float()
    finally:
        bench.close()


@pytest.fixture(scope="module")
def model():
    return tiny()


@pytest.mark.timeout(180)
@pytest.mark.parametrize("spec", ["bias:0", "cap:1", "first:0", "top:100000"])
def test_a_filter_that_removes_nothing_is_the_engine(model, spec):
    torch.testing.assert_close(read(model, spec), read(model, "raw"), atol=1e-4, rtol=1e-4)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("spec", ["cap:0", "first:100000", "bias:1000"])
def test_a_filter_that_removes_everything_is_sharing_off(model, spec):
    off = read(model, "off")
    torch.testing.assert_close(read(model, spec), off, atol=1e-4, rtol=1e-4)
    assert (off - read(model, "raw")).abs().max() > 1e-3, "the peers matter to this model at all"


@pytest.mark.timeout(180)
@pytest.mark.parametrize("spec", ["bias:2", "cap:0.1", "first:2", "top:1", "vnorm", "vcenter"])
def test_each_partial_filter_changes_what_arrives_but_not_to_nothing(model, spec):
    got = read(model, spec)
    assert torch.isfinite(got).all()
    assert (got - read(model, "off")).abs().max() > 1e-5
    if spec != "vnorm":  # a random model's values may already be short enough
        assert (got - read(model, "raw")).abs().max() > 1e-5


@pytest.mark.timeout(180)
def test_activation_filters_through_the_engine(model):
    plain = read(model, "off", "off")
    raw = read(model, "off", "raw")
    assert (raw - plain).abs().max() > 1e-3
    torch.testing.assert_close(read(model, "off", "cap:0"), plain, atol=1e-4, rtol=1e-4)
    small = read(model, "off", "cap:0.001")
    assert 0 < (small - plain).abs().max() < (raw - plain).abs().max()


def test_activation_filters_bound_the_change():
    torch.manual_seed(1)
    h = torch.randn(3, 64)
    other = torch.randn(3, 64) * 5
    original = lambda last, *, scale, mask=None: last + scale * (other - last)
    run = lambda spec: sf.activation_filter(sf.parse(spec), original)(h, scale=0.35)
    assert torch.equal(run("off"), h)
    torch.testing.assert_close(run("raw"), original(h, scale=0.35))
    change = run("cap:0.01") - h
    assert torch.all(change.norm(dim=-1) <= 0.01 * h.norm(dim=-1) * 1.001)
    across = run("orth+cap:0.02") - h
    assert torch.cosine_similarity(across, h).abs().max() < 1e-4
    assert int(((run("sparse:0.05") - h).abs() > 1e-6).sum(-1).max()) <= 3


@pytest.mark.timeout(180)
def test_a_trial_leaves_nothing_for_the_next(model):
    b = Bundle(model)
    b.tokenizer = Chars()
    bench = sf.Bench(b)
    bench.configure("raw", "off")
    t = lambda xs: torch.tensor([xs])
    try:
        def once():
            for name in ("B", "L"):
                bench.s.claim_hands([name], sf.TASK)
                bench.s.set_prompt_len(name, 3)
                first = bench.s.prefill(name, t([3, 4, 5]))
            for k in range(40):  # longer than the old history slot
                got = bench.s.step(["B", "L"], torch.tensor([[10 + k % 30], [20 + k % 30]]))
            bench.end()
            return first, got
        a, b2 = once(), once()
        torch.testing.assert_close(a[0], b2[0])
        torch.testing.assert_close(a[1], b2[1])
    finally:
        bench.close()
