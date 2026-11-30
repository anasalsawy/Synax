"""The differential-injection harness (training/steer.py), held to the live engine.

Hand-made states check the arithmetic of each arm; a tiny randomly initialised
Qwen3 on CPU checks it inside HogwildSession: zero strength changes nothing,
closed routes stay closed, senders are never touched, and the success rule
passes nothing it did not measure.
"""
import pathlib
import sys
import threading

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

import steer  # noqa: E402

import synax.shared_mind.attention as attention_module  # noqa: E402
from synax.shared_mind.fusion import _cross_mix  # noqa: E402

H = 16


def states(seed=0):
    """Rows: four senders then four receivers."""
    torch.manual_seed(seed)
    return torch.randn(8, 1, H) * torch.tensor([1.0] * 4 + [3.0] * 4)[:, None, None]


ROWS = [(p, True) for p in range(4)] + [(p, False) for p in range(4)]


def mask(open_route=True):
    m = torch.full((8, 8), float("-inf"))
    for i in range(8):
        m[i, i] = 0
    if open_route:
        for p in range(4):
            m[4 + p, p] = 0  # receiver p may be steered by sender p
    return m


def push(arm, beta=0.1, sender="C", receiver="L", rest=None, steps=1):
    inj = steer.Injector()
    inj.start(arm, beta, sender, receiver, torch.zeros(H) if rest is None else rest, mask)
    out, hs = None, []
    for k in range(steps):
        h = states(k)
        inj.rows = ROWS
        out = inj(None, None, h)
        hs.append(h)
    return out, hs, inj


def parts(out, h):
    return out[4:, 0] - h[4:, 0], h[4:, 0], out[4:, 0]


@pytest.mark.parametrize("arm", ["conventional", "differential"])
def test_push_has_the_asked_length_and_leaves_senders_alone(arm):
    out, hs, _ = push(arm, beta=0.1)
    moved, own, _ = parts(out, hs[-1])
    torch.testing.assert_close(moved.norm(dim=-1) / own.norm(dim=-1), torch.full((4,), 0.1))
    assert torch.equal(out[:4], hs[-1][:4])


@pytest.mark.parametrize("arm", ["differential_norm", "random", "swapped"])
def test_norm_preserving_arms_keep_the_receivers_length(arm):
    out, hs, inj = push(arm, beta=0.2)
    moved, own, new = parts(out, hs[-1])
    torch.testing.assert_close(new.norm(dim=-1), own.norm(dim=-1))
    assert (moved.norm(dim=-1) > 0).all() and len(inj.pushed) == 4


def test_conventional_points_at_the_senders_current_state():
    out, hs, _ = push("conventional")
    moved, own, _ = parts(out, hs[-1])
    want = hs[-1][:4, 0] - own
    torch.testing.assert_close(torch.nn.functional.cosine_similarity(moved, want), torch.ones(4))
    out, hs, _ = push("swapped_conventional")
    moved, own, _ = parts(out, hs[-1])
    want = hs[-1][[1, 0, 3, 2], 0] - own * 1.0
    torch.testing.assert_close(torch.nn.functional.cosine_similarity(moved, want), torch.ones(4))


def test_conventional_direction_is_the_engines_own_blend():
    torch.manual_seed(3)
    h = torch.randn(5, H) * 0.7  # small states, where the engine's blend does not round to nothing
    m = torch.zeros(5, 5)
    m[4, 3] = float("-inf")
    m[0, 1:] = float("-inf")  # row 0 may be steered by nobody
    blend = _cross_mix(h, scale=1.0, mask=m) - h
    mine = steer.toward(h, m)
    torch.testing.assert_close(torch.nn.functional.cosine_similarity(mine[1:], blend[1:]), torch.ones(4))
    assert torch.equal(mine[0], torch.zeros(H))


def test_differential_is_the_running_mean_minus_the_resting_state():
    rest = torch.full((H,), 0.5)
    out, hs, _ = push("differential", rest=rest, steps=3)
    moved, _, _ = parts(out, hs[-1])
    want = torch.stack([h[:4, 0] for h in hs]).mean(0) - rest
    torch.testing.assert_close(torch.nn.functional.cosine_similarity(moved, want), torch.ones(4))
    out, hs, _ = push("swapped", rest=rest, steps=3)
    _, own, new = parts(out, hs[-1])
    mean = torch.stack([h[:4, 0] for h in hs]).mean(0)
    expected = own + 0.1 * own.norm(dim=-1, keepdim=True) * torch.nn.functional.normalize(mean[[1, 0, 3, 2]] - rest, dim=-1)
    expected *= (own.norm(dim=-1) / expected.norm(dim=-1))[:, None]
    torch.testing.assert_close(new, expected)


def test_a_sender_at_rest_pushes_nothing():
    inj = steer.Injector()
    h = states()
    h[:4] = 0.5
    inj.start("differential", 0.1, "C", "L", torch.full((H,), 0.5), mask)
    inj.rows = ROWS
    assert inj(None, None, h) is None


@pytest.mark.parametrize("arm", steer.INJECTING)
def test_closed_routes_get_nothing(arm):
    for sender, receiver in (("B", "big"), ("big", "L"), ("B", "r1"), ("L", "C")):
        out, _, inj = push(arm, sender=sender, receiver=receiver)
        assert out is None and not inj.pushed


# ---- inside the engine ----------------------------------------------------------------
class Tok:
    eos_token_id, chat_template = 1, "<think>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 60) for c in text[:12]]}


class Bundle:
    def __init__(self):
        torch.manual_seed(0)
        cfg = transformers.Qwen3Config(
            vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=4096, attn_implementation="eager")
        self.shared = transformers.Qwen3ForCausalLM(cfg).eval()
        self.device, self.forward_lock, self.tokenizer = torch.device("cpu"), threading.RLock(), Tok()


@pytest.fixture(scope="module")
def bench():
    b = steer.Bench(Bundle())
    b.rest_state("C", words=6)
    b.rest_state("B", words=6)
    yield b
    b.close()


def go(bench, arm, beta, attention=True, sender="C", receiver="L"):
    senders = [[5 + p, 7, 9, 11 + 3 * p] for p in range(4)]
    return bench.run((arm, beta, attention), sender, receiver, senders, [[20, 21, 22]] * 4, [[30, 31, 32, 33]] * 4,
                     ahead=3, generate=3)


def test_only_the_middle_layer_is_touched_and_nothing_is_left_behind(bench):
    assert bench.layer == 4
    go(bench, "differential_norm", 0.2)
    assert all(not m._forward_hooks for m in bench.modules)
    assert attention_module.can_attend is bench.e.real_can_attend


@pytest.mark.parametrize("arm", steer.INJECTING)
def test_zero_strength_is_attention_alone_and_real_strength_is_not(bench, arm):
    reference = go(bench, "attention", 0.0)
    torch.testing.assert_close(go(bench, arm, 0.0)["logps"], reference["logps"], atol=5e-6, rtol=0)
    pushed = go(bench, arm, 0.3)
    assert pushed["injections"] > 0
    assert not torch.allclose(pushed["logps"], reference["logps"], atol=1e-4)
    # the receiver's prompt reading is never pushed
    torch.testing.assert_close(pushed["logps"][:, 0], reference["logps"][:, 0], atol=5e-6, rtol=0)


@pytest.mark.parametrize("arm", steer.INJECTING)
def test_closed_route_in_the_engine_equals_attention_alone(bench, arm):
    reference = go(bench, "attention", 0.0, sender="B", receiver="big")
    got = go(bench, arm, 0.3, sender="B", receiver="big")
    assert got["injections"] == 0  # two identical runs differ by about 1e-6 (rows land in different slots)
    torch.testing.assert_close(got["logps"], reference["logps"], atol=5e-6, rtol=0)


def test_attention_is_a_channel_of_its_own_and_senders_are_never_pushed(bench):
    off = go(bench, "off", 0.0, attention=False)
    assert not torch.allclose(go(bench, "attention", 0.0)["logps"], off["logps"], atol=1e-4)
    for arm in steer.ARMS:
        got = go(bench, arm, 0.3, attention=False)
        assert got["sender"] == off["sender"]
        assert not torch.allclose(got["logps"], off["logps"], atol=1e-4)


# ---- scoring and the success rule -------------------------------------------------------
def test_scorers():
    assert steer.answered(" **No.** It is not safe. yes", ["no"]) and not steer.answered("Yes, no doubt", ["no"])
    assert steer.answered(". 42<|im_end|>", ["42"]) and not steer.answered("420", ["42"])
    assert not steer.answered("<|im_end|> Cairo", ["Cairo"])
    duty = steer.DUTIES["B"][0]
    assert steer.did_duty("1. Pack the office.\n2. Move.\n3. Unpack.", duty)
    assert not steer.did_duty("I would check the ledger first.", duty)
    assert steer.copied("we trust nothing until it is proven", "I trust nothing until it is proven.", "x") == 4
    assert steer.copied("we trust nothing here", "I trust nothing here", "do we trust nothing here") == 0


def summary_with(**changes):
    good = {"beyond_attention": {"95": [0.1, 0.4]}, "beyond_random": {"95": [0.1, 0.3]},
            "beyond_swapped": {"95": [0.2, 0.5]}, "facts": {"right": 8, "of": 8}, "reasoning": {"right": 8, "of": 8},
            "duty": {"right": 4, "of": 4}, "language": {"nll": 1.0, "repetition": 0.1, "copied": 0.0}}
    good.update(changes)
    return {"attention": {"facts": {"right": 8}, "reasoning": {"right": 8}, "duty": {"right": 4},
                          "language": {"nll": 1.0, "repetition": 0.1, "copied": 0.0}},
            "off": {"sender_word_probability": 0.001, "facts": {"right": 8, "of": 8},
                    "reasoning": {"right": 8, "of": 8}, "duty": {"right": 4, "of": 4},
                    "language": {"nll": 0.9, "repetition": 0.1, "copied": 0.0}},
            "differential 0.1 (attention closed)": {"sender_word_probability": 0.0012},
            "differential 0.1": good}


def test_success_needs_every_line_and_nothing_unmeasured():
    assert steer.verdicts(summary_with())["differential 0.1"]["success"]
    for change in ({"beyond_attention": {"95": [-0.1, 0.9]}}, {"reasoning": {"right": 6, "of": 8}},
                   {"language": {"nll": 1.4, "repetition": 0.1, "copied": 0.0}},
                   {"language": {"nll": 1.0, "repetition": 0.1, "copied": 3.0}}):
        assert not steer.verdicts(summary_with(**change))["differential 0.1"]["success"], change
    partial = summary_with()
    del partial["differential 0.1"]["beyond_swapped"]
    got = steer.verdicts(partial)["differential 0.1"]
    assert not got["success"] and got["unmeasured"] == ["follows_the_injected_sender"]


def test_a_broken_attention_baseline_fails_every_arm():
    broken = summary_with(facts={"right": 0, "of": 8}, reasoning={"right": 0, "of": 8})
    broken["attention"].update(facts={"right": 0, "of": 8}, reasoning={"right": 0, "of": 8})
    got = steer.verdicts(broken)["differential 0.1"]
    assert got["checks"]["keeps_knowledge"] and not got["checks"]["attention_baseline_intact"]
    assert not got["success"]


def test_the_activation_only_check_compares_with_nothing_crossing():
    s = summary_with()
    arm = dict(s["differential 0.1"], sender_word_probability=0.0012)
    arm["beyond_off"] = arm.pop("beyond_attention")
    arm["language"] = {"nll": 0.9, "repetition": 0.1, "copied": 0.0}
    got = steer.verdicts({"off": s["off"], "differential 0.1": arm}, "off")["differential 0.1"]
    assert got["success"] and "attention_baseline_intact" not in got["checks"]
    assert "follows_the_injected_sender" not in got["checks"]
