"""The B-R relationship (docs/architecture/source/08-br-amendment.md), proved on
the real sharing engine.

A tiny randomly initialised Qwen3 model runs on CPU through the production
HogwildSession / SharedAttention / LiveFusion code. Each channel is tested with
the other closed: change one side's words and compare the other side's
next-word scores.

  attention   B and execution read each other, live, mid-turn and finished.
  activation  neither steers the other: bit-for-bit identical.

The explicit B-R dialogue is tested in tests/test_cognition.py, every other
route in tests/test_neural_routes.py.

What this does not show: anything about a trained model's behaviour on a GPU
(the CUDA-graph and Triton paths need a GPU).
"""
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from synax.brains.hogwild_session import HogwildSession
from synax.shared_mind import attention

VOCAB = 97
MIND = (1, "*")
LANE = (1, "R1")
STRANGER = (2, "*")
B_SIDE = {"m.B": MIND, "m.dim1": MIND}
R_SIDE = {"l.big": LANE, "l.r1": LANE}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(7)
    cfg = transformers.Qwen3Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=4096, attn_implementation="eager",
    )
    return transformers.Qwen3ForCausalLM(cfg).eval()


def ids(seed: int, n: int = 6):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (1, n), generator=g)


def session(model):
    hf = SimpleNamespace(shared=model, forward_lock=threading.Lock(), device=torch.device("cpu"))
    return HogwildSession(hf, max_hands=8, common_cap=64, hand_cap=96, n_personas=2,
                          persona_common_cap=192, n_ctx=4, ctx_cap=64, n_lanes=3, lane_cap=192)


def close_attention(monkeypatch):
    monkeypatch.setattr(attention, "can_attend", lambda *_: False)                       # live words
    monkeypatch.setattr(attention.SharedAttention, "history_regions_visible", lambda *_: [])  # finished words


def run(model, monkeypatch, channel, *, b_seed=1, r_seed=100, when="live", steps=5):
    """B and execution work side by side with only ``channel`` open. ``b_seed``
    is everything B says, ``r_seed`` everything execution says. ``when``:
    "live", "injected" (text put into one side mid-turn) or "finished" (one
    side stops, and the other starts afterwards). Returns {hand: scores}."""
    monkeypatch.setenv("PERSONA_FUSION", "1" if channel == "activation" else "0")
    if channel == "activation":
        close_attention(monkeypatch)
    s = session(model)
    try:
        seeds = {"m.B": b_seed, "m.dim1": b_seed + 1, "l.big": r_seed, "l.r1": r_seed + 1}
        hands = {**B_SIDE, **R_SIDE}
        for n, task in hands.items():
            s.claim_hands([n], task)
        for n in hands:
            s.prefill(n, ids(seeds[n]))
        feed = {n: ids(seeds[n] + 11, steps) for n in hands}
        scores = {n: [] for n in hands}
        for t in range(steps):
            if when == "injected" and t == 2:
                s.prefill("m.B", ids(b_seed + 20, 4))
                s.prefill("l.big", ids(r_seed + 20, 4))
            out = s.step(list(hands), torch.cat([feed[n][:, t:t + 1] for n in hands]))
            for row, n in enumerate(hands):
                scores[n].append(out[row].clone())
        return {n: torch.stack(v) for n, v in scores.items()}
    finally:
        s.shutdown()


@pytest.mark.parametrize("when", ["live", "injected"])
@pytest.mark.parametrize("changed,watched", [("b_seed", R_SIDE), ("r_seed", B_SIDE)],
                         ids=["B to R", "R to B"])
def test_attention_is_shared_both_ways_and_activation_is_not(model, monkeypatch, changed, watched, when):
    for channel, influenced in (("attention", True), ("activation", False)):
        with monkeypatch.context() as m:
            a = run(model, m, channel, when=when)
            b = run(model, m, channel, when=when, **{changed: 500})
        speaking = B_SIDE if changed == "b_seed" else R_SIDE
        for n in speaking:
            assert not torch.equal(a[n], b[n])  # the change was real
        for n in watched:
            assert (not torch.equal(a[n], b[n])) == influenced, f"{channel} {when}: {n}"


@pytest.mark.parametrize("first,second", [("m.B", "l.big"), ("l.big", "m.B"), ("m.dim1", "l.r1"), ("l.r1", "m.dim1")])
@pytest.mark.parametrize("channel,influenced", [("attention", True), ("activation", False)])
def test_finished_reasoning(model, monkeypatch, first, second, channel, influenced):
    monkeypatch.setenv("PERSONA_FUSION", "1" if channel == "activation" else "0")
    if channel == "activation":
        close_attention(monkeypatch)
    tasks = {**B_SIDE, **R_SIDE}

    def go(seed):
        s = session(model)
        try:
            # an idle hand with no routes keeps the persona's history alive
            s.claim_hands(["keeper"], MIND)
            s.claim_hands([first], tasks[first])
            s.prefill(first, ids(seed, 8))
            s.step([first], ids(seed + 1, 1))
            s.remove_hand(first)
            s.claim_hands([second], tasks[second])
            return s.prefill(second, ids(900))
        finally:
            s.shutdown()

    assert (not torch.equal(go(10), go(20))) == influenced


@pytest.mark.parametrize("channel", ["attention", "activation"])
def test_personas_stay_isolated(model, monkeypatch, channel):
    monkeypatch.setenv("PERSONA_FUSION", "1" if channel == "activation" else "0")

    def go(seed):
        s = session(model)
        try:
            names = {"m.B": MIND, "l.big": LANE, "x.B": STRANGER}
            for n, task in names.items():
                s.claim_hands([n], task)
                s.prefill(n, ids(seed if n == "x.B" else len(n) + len(task[1])))
            out = s.step(list(names), torch.cat([ids(seed + 1 if n == "x.B" else 40 + i, 1)
                                                 for i, n in enumerate(names)]))
            return out[:2].clone()
        finally:
            s.shutdown()

    assert torch.equal(go(300), go(301))
