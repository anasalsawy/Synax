"""Activation steering in the engine (shared_mind/steering): who may, how much, how
long, and that nothing happens unasked. Tiny random Qwen3 on CPU: mechanics only.
Whether a vector produces the behaviour it is named for is measured on a real model
by training/extract_steering.py, not here.
"""
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

from test_comprehension import Bundle, tiny  # noqa: E402
from test_signals import LOBE_NAMES, TASK, session, step  # noqa: E402

from synax.shared_mind.sharing_policy import ACTIVATION_ROUTES, can_inject  # noqa: E402
from synax.shared_mind.steering import BEHAVIOURS, BOUNDS, Refused  # noqa: E402

H, LAYERS = 32, {b: 2 + i % 3 for i, b in enumerate(BEHAVIOURS)}


@pytest.fixture(autouse=True)
def attention_only(monkeypatch):
    monkeypatch.setenv("PERSONA_FUSION", "0")


def vectors(scale=1.0):
    g = torch.Generator().manual_seed(7)
    made = {b: torch.randn(H, generator=g) * scale for b in BEHAVIOURS}
    return {"vectors": {b: {li: made[b] for li in sorted(set(LAYERS.values()))} for b in BEHAVIOURS},
            "layer": dict(LAYERS), "meta": {"model": "tiny"}}


def hands(names=("L", "B", "C"), *, model=None, steering=True, scale=1.0, **kw):
    if steering:
        kw["steering"] = vectors(scale)
    return session(list(names), model=model or tiny(), signals=False, **kw)


def logits(s, names, n=1):
    return step(s, list(names), n)


# ---- permissions -----------------------------------------------------------------
@pytest.mark.parametrize("issuer", list(LOBE_NAMES))
def test_a_request_is_allowed_exactly_where_an_activation_route_exists(issuer):
    s = hands(tuple(LOBE_NAMES.values()))
    for target in LOBE_NAMES:
        ask = lambda: s.steer(LOBE_NAMES[issuer], LOBE_NAMES[target], "verify")
        if (issuer, target) in ACTIVATION_ROUTES:
            assert ask().target == LOBE_NAMES[target]
        else:
            with pytest.raises(Refused, match="may not steer"):
                ask()
    s.shutdown()


def test_the_owners_rules():
    """C receives nothing; L only from C; B only from L, C and B; R only from C and R's own side; V steers nobody."""
    senders = lambda target: {a for a, b in ACTIVATION_ROUTES if b == target}
    assert senders("C") == set()
    assert senders("L") == {"C"}
    assert senders("B") == {"L", "C", "B"}
    assert senders("R") == {"C", "R"} and senders("r") == {"C", "R", "r"}
    assert not any(a == "V" for a, _ in ACTIVATION_ROUTES)
    assert not can_inject((1, "a"), "R", (1, "b"), "r"), "a worker is steered only from its own lane"


def test_other_personas_hidden_hands_and_strangers_are_refused():
    s = session(["C", "L", "B"], tasks={"B": (2, "*")}, signals=False, steering=vectors())
    with pytest.raises(Refused, match="may not steer"):
        s.steer("C", "B", "verify")
    with pytest.raises(Refused, match="not a live hand"):
        s.steer("C", "nobody", "verify")
    with pytest.raises(Refused, match="not a live hand"):
        s.steer("nobody", "L", "verify")
    s.set_unseen("L")
    with pytest.raises(Refused, match="hidden"):
        s.steer("C", "L", "verify")
    assert not s.steering.active
    s.shutdown()


def test_bounds_are_the_engines_not_the_callers():
    s = hands()
    for kw, message in [({"multiplier": 1.5}, "limited"), ({"multiplier": -1.5}, "limited"),
                        ({"strength": "strong", "multiplier": 3.5}, "limited"),
                        ({"steps": 17}, "steps"), ({"steps": 0}, "steps"), ({"every": 0}, "steps"),
                        ({"method": "scale", "multiplier": 2.5}, "limited"),
                        ({"method": "clamp"}, "override"), ({"strength": "override"}, "override"),
                        ({"strength": "huge"}, "unknown")]:
        with pytest.raises(Refused, match=message):
            s.steer("C", "L", "verify", **kw)
    with pytest.raises(Refused, match="no vector"):
        s.steer("C", "L", "flattery")
    assert not s.steering.active
    s.shutdown()


def test_off_unless_a_vector_file_is_given():
    s = hands(steering=False)
    assert s.steering is None
    with pytest.raises(Refused, match="not enabled"):
        s.steer("C", "L", "verify")
    s.shutdown()


# ---- effect ------------------------------------------------------------------------
def test_unasked_the_engine_is_unchanged():
    model = tiny()
    plain = hands(model=model, steering=False)
    a = [logits(plain, "LBC") for _ in range(3)]
    plain.shutdown()
    loaded = hands(model=model)
    b = [logits(loaded, "LBC") for _ in range(3)]
    loaded.shutdown()
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("strength", ["nudge", "strong"])
def test_only_the_target_changes_and_never_by_more_than_the_bound(strength):
    model = tiny()
    s = hands(model=model)
    base = logits(s, "LBC")
    s.shutdown()
    s = hands(model=model, scale=1000.0)  # far larger than any state: the bound must hold it
    i = s.steer("C", "L", "contradiction", strength=strength)
    got = logits(s, "LBC")
    assert not torch.equal(got[0], base[0])
    assert torch.equal(got[1], base[1]) and torch.equal(got[2], base[2])
    assert i.applied and abs(i.applied[0] - BOUNDS[strength].ratio) < 1e-4, i.applied
    s.shutdown()


def test_a_small_vector_is_added_as_it_is():
    s = hands(scale=1e-4)
    i = s.steer("C", "L", "contradiction")
    logits(s, "LBC")
    assert 0 < i.applied[0] < BOUNDS["nudge"].ratio / 10
    s.shutdown()


def test_the_change_ends_and_can_be_sparse():
    s = hands()
    short = s.steer("C", "L", "verify", steps=2)
    sparse = s.steer("L", "B", "objective", steps=3, every=3)
    logits(s, "LBC", 7)
    assert short.used == 2 and sparse.used == 3 and sparse.seen == 7
    assert not s.steering.active
    s.shutdown()


def test_stopped_and_departed_interventions_do_nothing():
    model = tiny()
    base = hands(model=model)
    want = logits(base, "LBC")
    base.shutdown()
    s = hands(model=model)
    i = s.steer("C", "L", "verify")
    s.steering.stop(i.id)
    assert torch.equal(logits(s, "LBC"), want)
    s.steer("L", "B", "verify")
    s.remove_hand("B")
    assert not s.steering.active
    s.shutdown()


def test_a_hand_that_becomes_hidden_is_no_longer_steered():
    s = hands()
    i = s.steer("C", "L", "verify")
    s.set_unseen("L")
    logits(s, "LBC")
    assert i.used == 0 and not s.steering.active
    s.shutdown()


def test_scaling_by_one_changes_nothing_and_another_factor_does():
    model = tiny()
    base = hands(model=model)
    want = logits(base, "LBC")
    base.shutdown()
    s = hands(model=model)
    s.steer("C", "L", "verify", method="scale", multiplier=1.0)
    assert torch.allclose(logits(s, "LBC"), want, atol=1e-6)
    s.shutdown()
    s = hands(model=model)
    i = s.steer("C", "L", "verify", method="scale", multiplier=0.0, strength="nudge")
    assert not torch.allclose(logits(s, "LBC")[0], want[0], atol=1e-7)
    assert 0 < i.applied[0] <= BOUNDS["nudge"].ratio + 1e-6
    s.shutdown()


def test_stronger_levels_are_cs_alone():
    s = hands(("L", "B", "C"))
    with pytest.raises(Refused, match="only C"):
        s.steer("L", "B", "verify", strength="strong", multiplier=2.0)
    with pytest.raises(Refused, match="only C"):
        s.steer("B", "B", "verify", strength="strong", multiplier=2.0)
    assert s.steer("C", "B", "verify", strength="strong", multiplier=2.0).strength == "strong"
    s.shutdown()


def validation(**changes):
    entry = {"behaviour": "verify", "layer": LAYERS["verify"], "multiplier": 0.0, "evidence": "report 1"}
    return {"model": "tiny", "interventions": [{**entry, **changes}]}


def test_override_needs_a_recorded_validation_for_exactly_this():
    ask = dict(method="clamp", strength="override", multiplier=0.0)
    s = hands()
    with pytest.raises(Refused, match="no recorded validation"):
        s.steer("C", "L", "verify", **ask)
    s.shutdown()
    s = hands(validated_overrides=validation(multiplier=1.0))
    with pytest.raises(Refused, match="no recorded validation"):
        s.steer("C", "L", "verify", **ask)
    s.shutdown()
    for bad in ({**validation(), "model": "other"}, validation(evidence=" ")):
        with pytest.raises(ValueError):
            hands(validated_overrides=bad)


def test_override_clamps_one_component_within_the_bound():
    s = hands(validated_overrides=validation())
    with pytest.raises(Refused, match="only C"):
        s.steer("L", "B", "verify", method="clamp", strength="override", multiplier=0.0)
    i = s.steer("C", "L", "verify", method="clamp", strength="override", multiplier=0.0)
    logits(s, "LBC")
    assert 0 < i.applied[0] <= BOUNDS["override"].ratio + 1e-6
    s.shutdown()


# ---- taken live from a sender ------------------------------------------------------
@pytest.mark.parametrize("mode", ["basis", "raw"])
def test_sender_derived_steering_follows_the_senders_states(mode):
    s = hands()
    i = s.steer("L", "B", "verify", method="derived", sender="L", mode=mode)
    logits(s, "LBC")
    assert i.used == 0 and i.id in s.steering.active, "nothing to follow yet"
    logits(s, "LBC", 3)
    assert i.used >= 1 and all(0 < a <= BOUNDS["nudge"].ratio + 1e-6 for a in i.applied), i.applied
    first = s.steering.derived_vector(i)
    logits(s, "LBC", 2)
    assert not torch.allclose(first, s.steering.derived_vector(i)), "it moves as the sender moves"
    s.remove_hand("L")
    assert not s.steering.active, "no sender, no signal"
    s.shutdown()


def test_without_a_behaviour_every_direction_is_read():
    s = hands()
    i = s.steer("L", "B", None, method="derived", sender="L")
    logits(s, "LBC", 4)
    assert i.used >= 1 and i.layer in s.steering.layers
    s.shutdown()


def test_a_sender_that_gives_nothing_does_not_keep_a_request_open():
    s = hands()
    i = s.steer("L", "B", "verify", method="derived", sender="L", steps=3)
    s._st.mode = "hands"
    for _ in range(3):
        s.step(["B", "C"], torch.tensor([[5], [6]]))   # the sender writes nothing
    assert i.used == 0 and not s.steering.active
    with pytest.raises(Refused, match="no vector"):
        s.steer("L", "B", "flattery", method="derived", sender="L")
    s.shutdown()


def test_sender_derived_steering_needs_the_senders_own_route():
    s = hands(("L", "B", "C", "big"))
    with pytest.raises(Refused, match="may not steer"):
        s.steer("L", "L", "verify", method="derived", sender="B")        # nothing but C reaches L
    with pytest.raises(Refused, match="may not steer"):
        s.steer("C", "L", "verify", method="derived", sender="big")      # C may not lend R a route to L
    with pytest.raises(Refused, match="may not steer"):
        s.steer("C", "B", "verify", method="derived", sender="big")      # R never reaches B
    with pytest.raises(Refused, match="only the sender or C"):
        s.steer("L", "B", "verify", method="derived", sender="C")
    with pytest.raises(Refused, match="live sender"):
        s.steer("L", "B", "verify", method="derived", sender="gone")
    with pytest.raises(Refused, match="no route"):
        s.steer("L", "B", "verify", method="derived", sender="B")
    assert s.steer("C", "B", "verify", method="derived", sender="L").sender == "L"
    s.shutdown()


def test_a_hidden_sender_is_dropped_at_the_next_step():
    s = hands()
    i = s.steer("L", "B", "verify", method="derived", sender="L")
    logits(s, "LBC", 3)
    used = i.used
    s.set_unseen("L")
    logits(s, "LBC", 2)
    assert i.used == used and not s.steering.active
    s.shutdown()


def test_a_failed_step_counts_nothing_and_shutdown_removes_the_hooks():
    model = tiny()
    s = hands(model=model)
    i = s.steer("C", "L", "verify")
    with pytest.raises(Exception):
        s.step(["L", "B"], torch.tensor([[1], [10_000]]))  # a token the model does not have
    assert i.used == 0 and s.steering.cur is None
    s.shutdown()
    assert s.steering is None
    assert not any(m._forward_hooks for m in model.model.layers)


# ---- extraction ---------------------------------------------------------------------
class Letters:
    """A stand-in tokenizer for the tiny model: one token per character."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) % 90 + 3 for ch in text]}


def test_extraction_writes_vectors_the_engine_loads():
    import extract_steering as ex

    bundle = Bundle(tiny())
    bundle.tokenizer, bundle.model_name = Letters(), "tiny"
    data = {b: [(f"s{k} {b}", f"yes {k}", f"no {k}") for k in range(4)] for b in ("verify", "objective")}
    saved, report = ex.extract(bundle, data=data, n_extract=2, layers=[2, 5], scaling=True, say=lambda s: None)
    for li in (2, 5):
        norms = [saved["vectors"][b][li].norm() for b in data]
        assert torch.allclose(norms[0], norms[1]), "one norm per layer"
    assert set(saved["layer"]) == set(data) and set(saved["layer"].values()) <= {2, 5}
    for b in data:
        held = report["behaviours"][b]["held_out"]
        assert {"published x+1", "nudge x-1", "strong x+3", "random x+1", "baseline"} <= set(held)
        assert -2.0 <= report["behaviours"][b]["scaling"]["factor"] <= 4.0
    assert not any(m._forward_hooks for m in bundle.shared.model.layers)
    s = session(["C", "L"], model=bundle.shared, signals=False, steering=saved)
    i = s.steer("C", "L", "objective")
    s.step(["C", "L"], torch.tensor([[1], [2]]))
    assert i.used == 1
    s.shutdown()
