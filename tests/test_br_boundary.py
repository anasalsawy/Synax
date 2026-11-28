"""The B-R boundary, proved on the real sharing engine.

A tiny randomly initialised Qwen3 model runs on CPU through the production
HogwildSession / SharedAttention / LiveFusion code. The proof is
non-interference: change everything the strategic mind holds (its prompts, its
shared turn context, its finished history, text injected mid-turn, its live
activations) and an execution lane's next-word scores must stay bit-for-bit
identical. The positive controls show the same engine DOES carry influence
where it should: lane -> mind, worker -> worker inside a lane, lane -> other
lane, and a changed assignment.

What this does not show: anything about a trained model's behaviour on a GPU
(the CUDA-graph and Triton paths need a GPU).
"""
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from synax.brains.hogwild_session import HogwildSession
from synax.shared_mind.sharing_policy import can_read

VOCAB = 97
MIND = (1, "*")
LANE = (1, "R1")
OTHER_LANE = (1, "R2")
STRANGER = (2, "*")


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


def run(model, *, mind_seed=1, mind_history=True, lane_seed=100, peer_seed=200,
        other_seed=300, stranger_seed=400, fusion="1", monkeypatch=None, steps=5):
    """One scripted turn. Returns {hand: stacked next-word scores}."""
    monkeypatch.setenv("PERSONA_FUSION", fusion)
    s = session(model)
    try:
        scores: dict[str, list] = {}
        # An earlier mind turn that has FINISHED: it now sits in mind history.
        if mind_history:
            s.claim_hands(["old.B"], MIND)
            s.prefill("old.B", ids(mind_seed + 1000, 8))
            s.step(["old.B"], ids(mind_seed + 1001, 1))
            s.remove_hand("old.B")
        s.claim_hands(["m.L", "m.B"], MIND)
        s.claim_hands(["l.r1", "l.r2", "l.v_live"], LANE)
        s.claim_hands(["o.r1"], OTHER_LANE)
        s.claim_hands(["x.L"], STRANGER)
        # shared turn context of the mind (the conversation) and of the lane (the assignment)
        s.share_prefix(["m.L", "m.B"], ids(mind_seed, 10))
        s.share_prefix(["l.r1", "l.r2"], ids(lane_seed, 10))
        prompts = {"m.L": ids(mind_seed + 1), "m.B": ids(mind_seed + 2),
                   "l.r1": ids(lane_seed + 1), "l.r2": ids(peer_seed), "l.v_live": ids(lane_seed + 3),
                   "o.r1": ids(other_seed), "x.L": ids(stranger_seed)}
        names = list(prompts)
        for n in names:
            s.prefill(n, prompts[n])
        feed = {n: ids(5000 + i, steps) for i, n in enumerate(names)}
        feed["m.L"] = ids(mind_seed + 10, steps)
        feed["m.B"] = ids(mind_seed + 11, steps)
        feed["l.r2"] = ids(peer_seed + 1, steps)
        feed["o.r1"] = ids(other_seed + 1, steps)
        feed["x.L"] = ids(stranger_seed + 1, steps)
        for t in range(steps):
            if t == 2:  # text injected into B mid-turn (a memory found while L speaks)
                s.prefill("m.B", ids(mind_seed + 20, 4))
            cur = torch.cat([feed[n][:, t:t + 1] for n in names], dim=0)
            out = s.step(names, cur)
            for row, n in enumerate(names):
                scores.setdefault(n, []).append(out[row].clone())
        return {n: torch.stack(v) for n, v in scores.items()}
    finally:
        s.shutdown()


LANE_HANDS = ("l.r1", "l.r2", "l.v_live")


def test_policy_table():
    assert can_read(MIND, MIND) and can_read(MIND, LANE) and can_read(MIND, OTHER_LANE)
    assert can_read(LANE, LANE)
    assert not can_read(LANE, MIND)
    assert can_read(LANE, OTHER_LANE) and can_read(OTHER_LANE, LANE)
    assert not can_read(MIND, STRANGER) and not can_read(LANE, STRANGER)
    assert not can_read((2, "R1"), LANE)


@pytest.mark.parametrize("fusion", ["1", "0"])
def test_nothing_the_mind_holds_reaches_execution(model, monkeypatch, fusion):
    a = run(model, mind_seed=1, fusion=fusion, monkeypatch=monkeypatch)
    b = run(model, mind_seed=2, fusion=fusion, monkeypatch=monkeypatch)
    for n in LANE_HANDS + ("o.r1",):
        assert torch.equal(a[n], b[n]), f"{n} changed when only strategic content changed"
    assert not torch.equal(a["m.L"], b["m.L"])  # the change was real


@pytest.mark.parametrize("fusion", ["1", "0"])
def test_the_mind_sees_execution_live(model, monkeypatch, fusion):
    a = run(model, lane_seed=100, fusion=fusion, monkeypatch=monkeypatch)
    b = run(model, lane_seed=101, fusion=fusion, monkeypatch=monkeypatch)
    assert not torch.equal(a["m.B"], b["m.B"])
    assert not torch.equal(a["m.L"], b["m.L"])


@pytest.mark.parametrize("fusion", ["1", "0"])
def test_execution_is_one_mesh_inside_a_lane_and_across_lanes(model, monkeypatch, fusion):
    base = run(model, fusion=fusion, monkeypatch=monkeypatch)
    peer = run(model, peer_seed=201, fusion=fusion, monkeypatch=monkeypatch)
    assert not torch.equal(base["l.r1"], peer["l.r1"])      # lane peer is visible
    assert not torch.equal(base["o.r1"], peer["o.r1"])      # so is it from another lane
    other = run(model, other_seed=301, fusion=fusion, monkeypatch=monkeypatch)
    for n in ("l.r1", "l.r2"):
        assert not torch.equal(base[n], other[n])
    assert torch.equal(base["m.L"], run(model, fusion=fusion, monkeypatch=monkeypatch)["m.L"])  # repeatable


def test_personas_stay_isolated(model, monkeypatch):
    a = run(model, stranger_seed=400, monkeypatch=monkeypatch)
    b = run(model, stranger_seed=401, monkeypatch=monkeypatch)
    for n in ("m.L", "m.B", "o.r1") + LANE_HANDS:
        assert torch.equal(a[n], b[n])


def _lane_history_run(model, monkeypatch, *, first_seed, fusion="1"):
    """A lane's first round finishes; a later hand of the same lane, a hand of
    another lane, another persona and a mind hand then read."""
    monkeypatch.setenv("PERSONA_FUSION", fusion)
    s = session(model)
    try:
        # an idle mind hand: a persona's live history lasts while it has a hand
        s.claim_hands(["keeper"], MIND)
        s.hold_lane(LANE)
        s.claim_hands(["a.r1"], LANE)
        s.prefill("a.r1", ids(first_seed, 8))
        s.step(["a.r1"], ids(first_seed + 1, 1))
        s.remove_hand("a.r1")                         # lane has no live hand now
        s.claim_hands(["b.r1"], LANE)
        s.claim_hands(["o.r1"], OTHER_LANE)
        s.claim_hands(["m.B"], MIND)
        s.claim_hands(["x.L"], STRANGER)
        names = ["b.r1", "o.r1", "m.B", "x.L"]
        out = {n: s.prefill(n, ids(900 + i)) for i, n in enumerate(names)}
        for n in names:
            s.remove_hand(n)
        s.release_lane(LANE)                          # lane ends
        s.claim_hands(["later.B"], MIND)
        out["after"] = s.prefill("later.B", ids(950))
        st = s._st
        out["_state"] = (dict(st._lane_slot), len(st._free_lane_slots))
        s.remove_hand("later.B")
        s.remove_hand("keeper")
        return out
    finally:
        s.shutdown()


def test_lane_history_reaches_execution_and_the_mind(model, monkeypatch):
    a = _lane_history_run(model, monkeypatch, first_seed=10)
    b = _lane_history_run(model, monkeypatch, first_seed=20)
    assert not torch.equal(a["b.r1"], b["b.r1"])   # the lane remembers its own round
    assert not torch.equal(a["o.r1"], b["o.r1"])   # so does another lane of this persona
    assert torch.equal(a["x.L"], b["x.L"])         # another persona never does
    assert not torch.equal(a["m.B"], b["m.B"])     # the mind sees it while the lane lives
    assert not torch.equal(a["after"], b["after"])  # and keeps it after the lane ends
    assert a["_state"] == ({}, 3)                  # the slot went back to the pool


def test_dense_graph_path_uses_the_same_boundary(model, monkeypatch):
    """The fixed-shape decode path (what CUDA graphs capture) built from the
    same layout, replayed here eagerly on CPU."""
    monkeypatch.setenv("PERSONA_FUSION", "1")

    def go(mind_seed, lane_seed):
        s = session(model)
        try:
            st = s._ensure_started()
            st.enable_static(torch.device("cpu"), torch.float32)
            s.claim_hands(["m.B"], MIND)
            s.claim_hands(["l.r1"], LANE)
            s.prefill("m.B", ids(mind_seed))
            s.prefill("l.r1", ids(lane_seed))
            hands = [s._name_to_hand[n] for n in ("m.B", "l.r1")]
            outs = []
            for t in range(3):
                st.mode = "static"
                s._fusion.prepare(hands, ["m.B", "l.r1"])
                st.static_plan(hands)
                cur = torch.cat([ids(mind_seed + 50, 3)[:, t:t + 1], ids(lane_seed + 50, 3)[:, t:t + 1]])
                with torch.no_grad():
                    outs.append(model(input_ids=cur, use_cache=False).logits[:, -1])
                s._fusion.publish(hands, ["m.B", "l.r1"])
                s._fusion.cur = None
                for h in hands:
                    st.length[f"hand{h}"] += 1
                st.mode = "hands"
            return torch.stack(outs)
        finally:
            s.shutdown()

    base, mind_changed, lane_changed = go(1, 100), go(2, 100), go(1, 101)
    assert torch.equal(base[:, 1], mind_changed[:, 1])
    assert not torch.equal(base[:, 0], lane_changed[:, 0])
