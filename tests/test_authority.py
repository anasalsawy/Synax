"""C's graduated authority in the engine (shared_mind/authority): who holds it,
what each level does, and the automatic rule for neglected signals. Tiny random
Qwen3 on CPU: mechanics only.
"""
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

from test_activation_steering import validation, vectors  # noqa: E402
from test_comprehension import tiny  # noqa: E402
from test_signals import open_signal, session, step  # noqa: E402

from synax.shared_mind.authority import LEVELS, Refused  # noqa: E402

NEVER = {"probe_layers": [2, 5], "attended_mass": 2.0, "retry_after": 1, "max_attempts": 0}


@pytest.fixture(autouse=True)
def attention_only(monkeypatch):
    monkeypatch.setenv("PERSONA_FUSION", "0")


def mind(names=("C", "L", "B"), **kw):
    return session(list(names), model=tiny(), signals=NEVER, steering=vectors(), **kw)


def test_only_a_live_c_hand_holds_the_authority():
    s = mind()
    for name in ("L", "B", "nobody"):
        for act in (lambda: s.authority.observe(name), lambda: s.authority.nudge(name, "L", "verify"),
                    lambda: s.authority.strong(name, "L", "verify"),
                    lambda: s.authority.direct(name, "L", "B", 2, 4),
                    lambda: s.authority.override(name, "L", "verify", multiplier=0.0)):
            with pytest.raises(Refused, match="only a live C"):
                act()
    assert not s.authority.log and not s.steering.active
    s.shutdown()


def test_the_levels_act_through_the_engine_and_are_recorded():
    s = mind(validated_overrides=validation())
    step(s, ["C", "L", "B"], 2)
    a = s.authority
    d = a.direct("C", "L", "B", 2, 5, "contradiction")
    n = a.nudge("C", "L", "contradiction")
    st = a.strong("C", "B", "reconsider")
    o = a.override("C", "L", "verify", multiplier=0.0)
    assert (d.issuer, n.strength, st.strength, o.method) == ("C", "nudge", "strong", "clamp")
    step(s, ["C", "L", "B"], 2)
    seen = a.observe("C")
    assert [x.id for x in seen["unresolved"]] == [d.id] and seen["coverage"]
    assert {"L", "B", "C"} <= set(seen["readings"]) and seen["readings"]["L"]
    assert {i.id for i in seen["interventions"]} == {n.id, st.id, o.id}
    assert [e["level"] for e in a.log] == [1, 2, 3, 4, 0] and len(LEVELS) == 6
    s.shutdown()


def test_without_a_validation_level_four_is_not_available():
    from synax.shared_mind.steering import Refused as SteerRefused
    s = mind()
    with pytest.raises(SteerRefused, match="no recorded validation"):
        s.authority.override("C", "L", "verify", multiplier=0.0)
    s.shutdown()


def test_nothing_is_directed_at_or_steered_into_c():
    from synax.shared_mind.signals import Refused as SignalRefused
    from synax.shared_mind.steering import Refused as SteerRefused
    s = mind()
    step(s, ["C", "L", "B"], 2)
    with pytest.raises(SteerRefused):
        s.steer("L", "C", "verify")
    with pytest.raises(SteerRefused):
        s.steer("C", "C", "verify")
    with pytest.raises(SignalRefused):
        s.direct("L", "C", "B", 2, 4, "assign")
    s.shutdown()


def test_automatic_is_off_unless_asked_for():
    s = mind()
    step(s, ["C", "L", "B"])
    s.direct("L", "B", "L", 2, 4, "assign")
    step(s, ["C", "L", "B"], 6)
    assert open_signal(s).status == "neglected" and not s.steering.log
    s.shutdown()


def test_a_neglected_signal_is_nudged_then_once_steered_strongly_by_c():
    s = mind(auto_steer=True)
    step(s, ["C", "L", "B"])
    s.direct("L", "B", "L", 2, 4, "assign")
    step(s, ["C", "L", "B"], 3)
    (first,) = s.steering.log
    assert (first.issuer_lobe, first.target, first.behaviour, first.strength) == ("C", "B", "objective", "nudge")
    step(s, ["C", "L", "B"], first.steps + 2)
    assert [i.strength for i in s.steering.log] == ["nudge", "strong"]
    second = s.steering.log[1]
    assert second.issuer_lobe == "C" and first.used == first.steps
    step(s, ["C", "L", "B"], 3)
    s.steering.stop(second.id)
    step(s, ["C", "L", "B"], 3)
    assert len(s.steering.log) == 2, "one strong intervention, not more"
    assert [e["automatic"] for e in s.authority.log] == [True, True]
    assert any("automatic" in e for e in open_signal(s).events)
    s.shutdown()


def test_without_c_the_issuer_may_only_nudge_along_its_own_route():
    s = mind(("L", "B"), auto_steer=True)
    step(s, ["L", "B"])
    s.direct("L", "B", "L", 2, 4, "assign")
    step(s, ["L", "B"], 22)
    assert [(i.issuer_lobe, i.strength) for i in s.steering.log] == [("L", "nudge")]
    s.shutdown()


def test_no_route_means_no_automatic_intervention():
    s = mind(("B", "L"), auto_steer=True)
    step(s, ["B", "L"])
    s.direct("B", "L", "B", 2, 4, "requirement")  # B may point L at it; B may not steer L
    step(s, ["B", "L"], 6)
    assert open_signal(s).status == "neglected" and not s.steering.log
    s.shutdown()


def test_a_resolved_signal_earns_nothing_further():
    s = mind(auto_steer=True)
    step(s, ["C", "L", "B"])
    d = s.direct("L", "B", "L", 2, 4, "assign")
    step(s, ["C", "L", "B"], 3)
    s.resolve(d.id, "C")
    step(s, ["C", "L", "B"], 22)
    assert len(s.steering.log) == 1 and not s.authority._auto
    s.shutdown()
