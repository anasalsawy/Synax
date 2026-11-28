"""Every attention route and every activation route of the Neural Communication
Specification (docs/architecture/source/07-neural-communication.md), proved on
the real sharing engine, with the B-R amendment (08-br-amendment.md) applied.

The expected routes are written out here from the specification, not imported
from the code. Each is then tested causally on a tiny randomly initialised
Qwen3 model on CPU: change one sender's words and see whose next-word scores
change. One channel is closed while the other is tested, so each is proved on
its own.

What this does not show: that a trained model benefits, or anything about the
CUDA-graph and Triton paths on a GPU.
"""
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from synax.brains.hogwild_session import HogwildSession
from synax.shared_mind import attention
from synax.shared_mind.sharing_policy import can_attend, can_inject, lobe_of

VOCAB = 97
MIND = (1, "*")
LANE = (1, "R1")
OTHER_LANE = (1, "R2")
STRANGER = (2, "*")

# hand name -> (task, lobe as the specification names it)
HANDS = {
    "m.L": (MIND, "L"),
    "m.B": (MIND, "B"),
    "m.dim1": (MIND, "B"),
    "m.C": (MIND, "C"),
    "m.V": (MIND, "V"),
    "a.big": (LANE, "R"),
    "a.r1": (LANE, "r"),
    "a.r2": (LANE, "r"),
    "a.v_live": (LANE, "C"),
    "b.big": (OTHER_LANE, "R"),
    "b.r1": (OTHER_LANE, "r"),
    "x.L": (STRANGER, "L"),
    "x.dim1": (STRANGER, "B"),
}


def persona(name):
    return HANDS[name][0][0]


def spec_injects(sender, receiver) -> bool:
    """The specification, sections 2-8."""
    (s_task, s), (r_task, r) = HANDS[sender], HANDS[receiver]
    if sender == receiver or s_task[0] != r_task[0]:
        return False
    same_lane = s_task == r_task
    return {
        "L": r == "B",                                   # L directly influences B exclusively
        "B": r == "B",                                   # each B influences other B exclusively
        "R": r == "R" or (r == "r" and same_lane),       # other big Rs, and its own lane's workers
        "r": r == "r" and same_lane,                     # fellow workers of its lane only
        "C": r in ("L", "B", "R", "r", "V"),             # everyone but C
        "V": False,                                      # V steers no one
    }[s]


def spec_attends(reader, source) -> bool:
    """Section 9 as amended (document 08): global within one mind, B and R both ways."""
    return persona(reader) == persona(source)


def test_policy_is_the_specification():
    for a, (a_task, a_lobe) in HANDS.items():
        assert lobe_of(a) == a_lobe
        for b, (b_task, b_lobe) in HANDS.items():
            if a == b:
                continue
            assert can_inject(a_task, a_lobe, b_task, b_lobe) == spec_injects(a, b), f"activation {a} -> {b}"
            assert can_attend(a_task, a_lobe, b_task, b_lobe) == spec_attends(a, b), f"attention {a} reads {b}"


def test_new_pathways_inherit_their_lobe_and_unknown_names_get_nothing():
    expected = {"7.T3.dim9": "B", "7.S4.b_side": "B", "7.R12.big4": "R", "7.R12.r31": "r",
                "7.R12.v_live": "C", "7.J2.c_score": "C", "7.T3.C": "C", "7.T3.V": "V", "7.T3.L": "L"}
    for name, lobe in expected.items():
        assert lobe_of(name) == lobe
    for name in ("7.T3.E", "7.R1.helper", "7.R1.big_x", "7.T3.dim", "7.R1.r", "planner"):
        assert lobe_of(name) is None
        for other in ("L", "B", "C", "V", "R", "r", None):
            assert not can_inject(MIND, None, MIND, other) and not can_inject(MIND, other, MIND, None)
            assert not can_attend(MIND, None, MIND, other) and not can_attend(MIND, other, MIND, None)


# ------------------------------------------------------------------ the engine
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
    return HogwildSession(hf, max_hands=16, common_cap=64, hand_cap=96, n_personas=2,
                          persona_common_cap=192, n_ctx=4, ctx_cap=64, n_lanes=3, lane_cap=192)


def seed_of(name, changed):
    return 100 * (list(HANDS).index(name) + 1) + (50000 if name == changed else 0)


def close_attention(monkeypatch):
    monkeypatch.setattr(attention, "can_attend", lambda *_: False)
    monkeypatch.setattr(attention.SharedAttention, "history_regions_visible", lambda *_: [])


def scores(model, names, changed=None, *, together=True, steps=3):
    """The hands ``names`` decode scripted words, in one shared step each time
    or one hand after another (so influence can only travel through Crossing).
    Returns {hand: its next-word scores over the steps}."""
    s = session(model)
    try:
        for n in names:
            s.claim_hands([n], HANDS[n][0])
        for n in names:
            s.prefill(n, ids(seed_of(n, changed)))
        feed = {n: ids(seed_of(n, changed) + 1, steps) for n in names}
        out = {n: [] for n in names}
        for t in range(steps):
            for group in ([names] if together else [[n] for n in names]):
                step = s.step(list(group), torch.cat([feed[n][:, t:t + 1] for n in group]))
                for row, n in enumerate(group):
                    out[n].append(step[row].clone())
        return {n: torch.stack(v) for n, v in out.items()}
    finally:
        s.shutdown()


def changed_by(model, sender, names, **kw):
    base, other = scores(model, names, **kw), scores(model, names, sender, **kw)
    return {n for n in names if n != sender and not torch.equal(base[n], other[n])}


@pytest.mark.parametrize("together", [True, False], ids=["in-step fusion", "crossing"])
@pytest.mark.parametrize("sender", list(HANDS))
def test_activation_routes_one_hop(model, monkeypatch, sender, together):
    """Attention closed; sender and one receiver alone. Words reach the
    receiver only along a permitted injection route."""
    monkeypatch.setenv("PERSONA_FUSION", "1")
    close_attention(monkeypatch)
    for receiver in HANDS:
        if receiver == sender:
            continue
        got = receiver in changed_by(model, sender, [sender, receiver], together=together, steps=2)
        assert got == spec_injects(sender, receiver), f"activation {sender} -> {receiver}"


def reachable(sender):
    seen, todo = set(), [sender]
    while todo:
        a = todo.pop()
        for b in HANDS:
            if b not in seen and b != sender and spec_injects(a, b):
                seen.add(b)
                todo.append(b)
    return seen


@pytest.mark.parametrize("together", [True, False], ids=["in-step fusion", "crossing"])
@pytest.mark.parametrize("sender", list(HANDS))
def test_activation_with_everyone_live_never_leaks_through_relays(model, monkeypatch, sender, together):
    """All hands live for several steps: nothing arrives that the routes, even
    chained, cannot carry. So L and B never steer execution, workers never
    leave their lane, and nothing reaches C."""
    monkeypatch.setenv("PERSONA_FUSION", "1")
    close_attention(monkeypatch)
    got = changed_by(model, sender, list(HANDS), together=together, steps=4)
    assert got <= reachable(sender), f"{sender} leaked to {got - reachable(sender)}"
    direct = {r for r in HANDS if spec_injects(sender, r)}
    assert direct <= got, f"{sender} failed to reach {direct - got}"


def test_the_relay_limits_are_the_ones_the_specification_wants():
    for sender in ("m.L", "m.B", "m.dim1"):
        assert reachable(sender) <= {"m.B", "m.dim1"}
    assert reachable("a.r1") == {"a.r2"}
    assert reachable("b.r1") == set()
    assert reachable("m.V") == set()
    for sender in HANDS:
        assert not any(HANDS[r][1] == "C" for r in reachable(sender))


@pytest.mark.parametrize("source", list(HANDS))
def test_attention_routes_live(model, monkeypatch, source):
    """Activation sharing off; a reader sees a source's live words throughout
    its mind -- including pairs with no injection route -- and never beyond."""
    monkeypatch.setenv("PERSONA_FUSION", "0")
    for reader in HANDS:
        if reader == source:
            continue
        got = reader in changed_by(model, source, [source, reader], steps=2)
        assert got == spec_attends(reader, source), f"attention {reader} reads {source}"


def finished_scores(model, source, reader, changed, *, lane_still_open):
    s = session(model)
    try:
        # idle hands keep both personas' histories alive; their names have no route
        s.claim_hands(["keeper"], MIND)
        s.claim_hands(["stranger_keeper"], STRANGER)
        task = HANDS[source][0]
        if lane_still_open and task[1] != "*":
            s.hold_lane(task)
        s.claim_hands([source], task)
        s.prefill(source, ids(seed_of(source, changed), 8))
        s.step([source], ids(seed_of(source, changed) + 1, 1))
        s.remove_hand(source)
        name = reader if reader != source else reader
        s.claim_hands([name], HANDS[reader][0])
        return s.prefill(name, ids(31337))
    finally:
        s.shutdown()


@pytest.mark.parametrize("lane_still_open", [True, False], ids=["lane open", "lane ended"])
@pytest.mark.parametrize("source", list(HANDS))
def test_attention_routes_finished_words(model, monkeypatch, source, lane_still_open):
    """Finished words keep the same permissions, whether they sit in a lane's
    history or have moved into the persona's."""
    monkeypatch.setenv("PERSONA_FUSION", "0")
    for reader in HANDS:
        if reader == source:
            continue
        a = finished_scores(model, source, reader, None, lane_still_open=lane_still_open)
        b = finished_scores(model, source, reader, source, lane_still_open=lane_still_open)
        assert (not torch.equal(a, b)) == spec_attends(reader, source), f"{reader} reads finished {source}"


def test_pathways_added_mid_run_inherit_routes(model, monkeypatch):
    monkeypatch.setenv("PERSONA_FUSION", "1")
    close_attention(monkeypatch)

    def go(changed):
        s = session(model)
        try:
            first = ["m.L", "m.C", "a.big"]
            for n in first:
                s.claim_hands([n], HANDS[n][0])
                s.prefill(n, ids(seed_of(n, changed)))
            s.step(first, torch.cat([ids(seed_of(n, changed) + 1, 1) for n in first]))
            later = {"m.dim7": MIND, "a.r9": LANE, "n.big": (1, "R3")}
            for n, task in later.items():
                s.add_hand(n, task)
                s.prefill(n, ids(len(n) * 977))
            names = first + list(later)
            out = s.step(names, torch.cat([ids(seed_of(n, changed) + 2, 1) if n in HANDS else ids(len(n) * 13, 1)
                                           for n in names]))
            return {n: out[i].clone() for i, n in enumerate(names)}
        finally:
            s.shutdown()

    base = go(None)
    for sender, reached in (("m.L", {"m.dim7"}), ("m.C", {"m.L", "m.dim7", "a.r9", "n.big", "a.big"}),
                            ("a.big", {"a.r9", "n.big"})):
        other = go(sender)
        got = {n for n in base if n != sender and not torch.equal(base[n], other[n])}
        assert got == reached, (sender, got)


@pytest.mark.parametrize("channel", ["activation", "attention"])
def test_fixed_shape_decode_path_uses_the_same_routes(model, monkeypatch, channel):
    """The path CUDA graphs capture, built from the same layout and fusion
    buffers, replayed eagerly on CPU."""
    monkeypatch.setenv("PERSONA_FUSION", "1" if channel == "activation" else "0")
    if channel == "activation":
        close_attention(monkeypatch)
    names = list(HANDS)

    def go(changed):
        s = session(model)
        try:
            st = s._ensure_started()
            st.enable_static(torch.device("cpu"), torch.float32)
            for n in names:
                s.claim_hands([n], HANDS[n][0])
            for n in names:
                s.prefill(n, ids(seed_of(n, changed)))
            hands = [s._name_to_hand[n] for n in names]
            st.mode = "static"
            if s._fusion is not None:
                s._fusion.prepare(hands, names)
            st.static_plan(hands)
            with torch.no_grad():
                out = model(input_ids=torch.cat([ids(seed_of(n, changed) + 1, 1) for n in names]),
                            use_cache=False).logits[:, -1]
            st.mode = "hands"
            return {n: out[i].clone() for i, n in enumerate(names)}
        finally:
            s.shutdown()

    base = go(None)
    for sender in ("m.L", "m.B", "m.C", "m.V", "a.big", "a.r1", "x.L"):
        other = go(sender)
        got = {n for n in names if n != sender and not torch.equal(base[n], other[n])}
        if channel == "attention":
            assert got == {r for r in names if r != sender and spec_attends(r, sender)}, sender
        else:  # one step runs several fused layers, so a permitted relay shows up too
            direct = {r for r in names if r != sender and spec_injects(sender, r)}
            assert direct <= got <= reachable(sender), (sender, got)
