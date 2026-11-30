"""Directed attention, persistent signals, acknowledgment and coverage in the engine
(shared_mind/signals, sharing_policy.can_direct). Tiny random Qwen3 on CPU: these
are mechanics -- attention moved, content retained, permissions enforced -- and say
nothing about whether a model understands what it was shown.
"""
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

from channel_forward import ChannelModel, Episode, Row  # noqa: E402
from test_comprehension import Bundle, tiny  # noqa: E402
from test_peer_reader import engine_logits, pair, weights  # noqa: E402

from synax.brains.hogwild_session import HogwildSession  # noqa: E402
from synax.shared_mind.sharing_policy import (ACTIVATION_ROUTES, DIRECTION_ROUTES, can_direct,  # noqa: E402
                                              can_inject)
from synax.shared_mind.signals import Refused  # noqa: E402

t = lambda xs: torch.tensor([xs])
TASK = (1, "*")


@pytest.fixture(autouse=True)
def attention_only(monkeypatch):
    monkeypatch.setenv("PERSONA_FUSION", "0")


def session(names, *, tasks=None, signals=True, model=None, **kw):
    """Live hands, each with a 2-token private prompt and 6 words written."""
    s = HogwildSession(Bundle(model or tiny()), max_hands=8, hand_cap=64, common_cap=8, n_personas=2,
                       persona_common_cap=128, n_lanes=2, lane_cap=64, signals=signals, **kw)
    tasks = tasks or {}
    for i, name in enumerate(names):
        s.claim_hands([name], tasks.get(name, TASK))
        s.set_prompt_len(name, 2)
        s.prefill(name, t([2 + i, 3 + i] + [10 + i + k for k in range(6)]))
    return s


def step(s, names, n=1):
    out = None
    for k in range(n):
        out = s.step(names, torch.tensor([[40 + (k + i) % 20] for i in range(len(names))]))
    return out


def open_signal(s):
    (d,) = s.signals.open.values()
    return d


# ---- permissions ------------------------------------------------------------
LOBE_NAMES = {"L": "L", "B": "B", "R": "big", "r": "r1", "C": "C", "V": "V"}


def test_who_may_direct_whom():
    for issuer in LOBE_NAMES:
        for target in LOBE_NAMES:
            allowed = (issuer, target) in DIRECTION_ROUTES
            assert can_direct(TASK, issuer, TASK, target) is allowed
            assert not can_direct((2, "*"), issuer, TASK, target), "never across personas"
    assert not any(issuer == "V" for issuer, _ in DIRECTION_ROUTES), "V directs nobody"
    assert {i for i, target in DIRECTION_ROUTES if target == "C"} == set(), "nothing steers C's attention"
    assert not can_direct((1, "a"), "r", (1, "b"), "r"), "a worker directs only its own lane"


def test_directing_attention_opens_no_activation_route():
    assert ("B", "R") in DIRECTION_ROUTES and ("B", "R") not in ACTIVATION_ROUTES
    assert not can_inject(TASK, "B", TASK, "R") and not can_inject(TASK, "R", TASK, "B")


@pytest.mark.parametrize("issuer,target,source,message", [
    ("L", "big", "B", "may not direct"),
    ("V", "L", "V", "may not direct"),
    ("B", "C", "B", "may not direct"),
    ("C", "L", "L", "already its context"),
])
def test_refused_directives(issuer, target, source, message):
    s = session(["L", "B", "C", "V", "big"])
    with pytest.raises(Refused, match=message):
        s.direct(issuer, target, source, 2, 4, "contradiction")
    assert not s.signals.open and len(s.signals.free_pins) == 8
    s.shutdown()


def test_only_written_words_of_readable_live_hands_can_be_marked():
    s = session(["C", "L", "B", "dim1"], tasks={"dim1": (2, "*")})
    for span, message in [((0, 3), "only words"), ((5, 99), "only words"), ((4, 4), "only words")]:
        with pytest.raises(Refused, match=message):
            s.direct("C", "L", "B", *span, "contradiction")
    with pytest.raises(Refused, match="may not read"):
        s.direct("C", "L", "dim1", 2, 4, "contradiction")   # another persona's words
    with pytest.raises(Refused, match="unknown kind"):
        s.direct("C", "L", "B", 2, 4, "order")
    s.set_unseen("B")
    with pytest.raises(Refused, match="hidden"):
        s.direct("C", "L", "B", 2, 4, "contradiction")
    s.shutdown()


def test_signals_off_means_refused():
    s = session(["C", "L", "B"], signals=False)
    assert s.signals is None and s._st.comm is None
    with pytest.raises(Refused, match="not enabled"):
        s.direct("C", "L", "B", 2, 4, "contradiction")
    s.shutdown()


# ---- targeted attention -----------------------------------------------------
@pytest.mark.parametrize("reader", [False, True])
def test_a_directive_draws_the_targets_attention_and_nobody_elses(reader):
    model = tiny()
    kw = {"peer_reader": weights(model)} if reader else {}

    def run(direct):
        s = session(["C", "L", "B"], model=model,
                    signals={"probe_layers": list(range(8)), "attended_mass": 2.0}, **kw)
        if direct:
            s.direct("C", "L", "B", 3, 5, "contradiction", beta=3.0)
        else:  # the same span, measured without a bias
            s.direct("C", "L", "B", 3, 5, "contradiction", beta=0.0)
            if reader:
                for block in s._st.reader.blocks.values():
                    block.signal.data.zero_()
        got = step(s, ["C", "L", "B"])
        mass = open_signal(s).mass
        s.shutdown()
        return got, mass

    (plain, low), (directed, high) = run(False), run(True)
    assert high > low * 1.3, f"attention on the span rose from {low:.4f} to {high:.4f}"
    assert torch.equal(plain[0], directed[0]) and torch.equal(plain[2], directed[2]), "only L is directed"
    assert not torch.allclose(plain[1], directed[1], atol=1e-6)


@pytest.mark.parametrize("reader", [False, True])
def test_directed_attention_trains_through_the_same_forward(reader):
    model = tiny()
    w = weights(model) if reader else None
    mark = ((0, 1, 0, 1, 3, "requirement"),)
    first, mine = pair("C", "B")
    live = engine_logits(model, [], [first], mine, 3, directives=mark, signals=True,
                         **({"peer_reader": w} if reader else {}))
    plain = engine_logits(model, [], [first], mine, 3, **({"peer_reader": w} if reader else {}))
    channel = ChannelModel(model, n_hands=4, cap=64, reader=w, layers=())
    with torch.no_grad():
        plan = channel.plan_for(Episode([], [first, mine], 3), activation=False, directives=mark)
        ref = channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:])
    channel.close()
    assert torch.allclose(live, ref, atol=1e-4)
    assert not torch.allclose(live, plain, atol=1e-5)


# ---- persistence, acknowledgment, retry --------------------------------------
def test_a_signal_outlives_its_sender_and_the_target():
    s = session(["C", "L", "B"], signals={"attended_mass": 2.0})
    st = s._st
    d = s.direct("C", "L", "B", 3, 6, "requirement")
    h = s._name_to_hand["B"]
    a = st.region[f"hand{h}"][0]
    kept = {li: v[:, a + 3:a + 6].clone() for li, (_, v) in st.buf.items()}
    s.remove_hand("B")
    assert d.source_hand is None
    s.claim_hands(["dim9"], TASK)                       # the slot is reused and overwritten
    s.prefill("dim9", t([50, 51, 52, 53, 54, 55, 56, 57]))
    pin = st.region[f"pin{d.pin}"][0]
    for li, (_, v) in st.buf.items():
        assert torch.equal(v[:, pin:pin + 3], kept[li])
    step(s, ["C", "L"])
    assert d.mass > 0, "L reads the retained copy"
    assert f"pin{d.pin}" in [name for name, n, _ in st.layout(s._name_to_hand["L"]) if n]
    assert f"pin{d.pin}" not in [name for name, n, _ in st.layout(s._name_to_hand["C"]) if n]
    s.remove_hand("L")                                  # the target finishes before looking
    assert d.target is None and d.status == "pending"
    s.claim_hands(["L"], TASK)                          # the next turn's L
    assert d.target == "L" and "carried" in d.events[-1]
    s.prefill("L", t([2, 3]))
    step(s, ["L", "C"])
    assert d.steps >= 2
    s.shutdown()


def test_the_retained_copy_reads_exactly_like_the_live_span():
    """Moving a span to its slot must not change what its keys mean: same attention mass."""
    model = tiny()
    s = session(["C", "L", "B"], model=model, signals={"probe_layers": list(range(8)), "attended_mass": 2.0})
    st = s._st
    d = s.direct("C", "L", "B", 4, 7, "discovery")
    h = s._name_to_hand["B"]
    pin, src = st.region[f"pin{d.pin}"][0], st.region[f"hand{h}"][0]
    from synax.shared_mind.attention import _rope
    for li, (k, v) in st.buf.items():
        cos, sin = st.cos_sin(8, k)
        raw_src = _rope(k[:, src + 4:src + 7], cos[4:7], -sin[4:7])
        raw_pin = _rope(k[:, pin:pin + 3], cos[0:3], -sin[0:3])
        assert torch.allclose(raw_src, raw_pin, atol=1e-5)
    s.shutdown()


def test_retries_then_neglect_then_the_report():
    s = session(["C", "L", "B"], signals={"attended_mass": 2.0, "retry_after": 2, "max_attempts": 2})
    d = s.direct("C", "L", "B", 3, 5, "requirement")
    betas = []
    for _ in range(12):
        step(s, ["C", "L"])
        betas.append(d.beta)
    assert betas[0] == 1.0 and max(betas) == 4.0 and betas == sorted(betas)
    assert d.status == "neglected" and d.attempts == 2
    assert s.signals.neglected(1) == [d] and d.id in s.signals.open, "kept until resolved"
    s.shutdown()


def test_attention_is_recorded_as_attention_and_nothing_more():
    s = session(["C", "L", "B"], signals={"attended_mass": 1e-6})
    d = s.direct("C", "L", "B", 3, 5, "requirement")
    step(s, ["C", "L"], 3)
    assert d.status == "attended"
    assert d.id in s.signals.open, "attention does not close a signal"
    with pytest.raises(Refused, match="issuer or C"):
        s.resolve(d.id, "L")                           # the target cannot close its own
    with pytest.raises(Refused, match="issuer or C"):
        s.resolve(d.id, "B")
    s.signals.acknowledge(d.id, "probe 0.9")
    assert d.status == "acknowledged" and d.id in s.signals.open
    s.resolve(d.id, "C", "addressed in L's answer")
    assert d.status == "resolved" and not s.signals.open and len(s.signals.free_pins) == 8
    assert s._st.length[f"pin{d.pin}"] == 0
    s.shutdown()


def test_capacity_is_refused_not_silently_dropped():
    s = session(["C", "L", "B"], signals={"max_marks": 2}, n_pins=3, pin_cap=2)
    with pytest.raises(Refused, match="at most 2 tokens"):
        s.direct("C", "L", "B", 2, 6, "requirement")
    for a in (2, 3):
        s.direct("C", "L", "B", a, a + 1, "requirement")
    with pytest.raises(Refused, match="most signals"):
        s.direct("C", "L", "B", 5, 6, "requirement")
    s.direct("C", "B", "L", 5, 6, "requirement")
    with pytest.raises(Refused, match="retention slot"):
        s.direct("C", "B", "L", 6, 7, "requirement")
    assert [d.status for d in s.signals.open.values()] == ["pending"] * 3
    # only when a persona has nobody live may its signal make room, and that is recorded
    s.remove_hand("C"), s.remove_hand("L"), s.remove_hand("B")
    assert len(s.signals.open) == 3
    for name in ("C", "L", "B"):
        s.claim_hands([name], (2, "*"))
        s.prefill(name, t([1, 2, 3, 4]))
    s.direct("C", "L", "B", 0, 2, "discovery")
    dropped = [d for d in s.signals.closed if d.status == "dropped"]
    assert len(dropped) == 1 and "capacity" in dropped[0].events[-1]
    s.shutdown()


def test_coverage_is_measured_per_sender():
    s = session(["L", "B", "big"], signals={"probe_layers": list(range(8)), "cover_mass": 2.0})
    step(s, ["L", "B"], 3)                              # big writes nothing and runs no step
    cover = {(c["receiver"], c["sender"]): c for c in s.signals.coverage(1)}
    assert set(cover) == {("L", "B"), ("L", "big"), ("B", "L"), ("B", "big")}
    assert cover["L", "B"]["steps"] == 3 and cover["L", "B"]["unread"] == 9   # nothing reached 2.0 of attention
    assert 0 < cover["L", "B"]["mean"] < 1 and 0 < cover["L", "big"]["mean"] < 1
    assert s.signals.coverage(2) == []
    s.shutdown()
    s = session(["L", "B", "big"], signals={"probe_layers": list(range(8)), "cover_mass": 0.0})
    step(s, ["L", "B"], 2)
    cover = {(c["receiver"], c["sender"]): c for c in s.signals.coverage(1)}
    assert cover["L", "big"]["unread"] == 0
    assert cover["L", "B"]["unread"] == 1, "B wrote one word in this very step: L has not read it yet"
    s.shutdown()


def test_measuring_changes_nothing():
    model = tiny()
    a = session(["C", "L", "B"], model=model, signals=False)
    x = step(a, ["C", "L", "B"], 4)
    a.shutdown()
    b = session(["C", "L", "B"], model=model, signals=True)
    y = step(b, ["C", "L", "B"], 4)
    b.shutdown()
    assert torch.equal(x, y)


@pytest.mark.parametrize("signals", [False, True])
def test_shutdown_frees_the_shared_buffers_at_once(signals):
    import gc
    import weakref
    s = session(["C", "L", "B"], signals=signals)
    step(s, ["C", "L", "B"], 2)
    held = weakref.ref(s._st)
    gc.disable()  # freed by the last reference going, not by a later collection
    try:
        s.shutdown()
        assert held() is None
    finally:
        gc.enable()
