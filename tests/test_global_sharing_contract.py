"""Regression contract on the layout and fusion buffers themselves: attention is
persona-wide; activation follows the directed routes (docs/architecture/README.md)."""
from types import SimpleNamespace
import torch
from synax.shared_mind.attention import SharedAttention
from synax.shared_mind.fusion import LiveFusion, _cross_mix

def fixture():
    st = SharedAttention.__new__(SharedAttention)
    st.tasks = [(1,"*"), (1,"*"), (1,"a"), (1,"b"), (2,"*"), (1,"*"), (1,"*")]
    st.lobes = ["L", "B", "R", "r", "L", "C", "C"]
    st.n = 7
    st._persona_slot = {1: 0, 2: 1}
    st._lane_slot = {}
    st.unseen = {6}
    st.ctx_of = {}
    st.views = False
    st.targets = {}
    st.prompt_len = {}
    st.length = {k: 3 for k in ["common0","common1","step_header","sep"] + [f"hand{i}" for i in range(7)]}
    return st

def test_attention_is_persona_wide():
    st = fixture()
    def read(h):
        return {r for r, _, _ in st.layout(h)}

    for h in (0, 1, 2, 3, 5):  # L, B, big R, a worker and C all read the whole persona
        assert {r for r in read(h) if r.startswith("hand")} == {"hand0", "hand1", "hand2", "hand3", "hand5"}
        assert "common0" in read(h) and "common1" not in read(h)
    assert {r for r in read(4) if r.startswith("hand")} == {"hand4"}  # another persona

def test_activation_routes_in_the_fusion_buffers():
    st = fixture()
    st.mode = "hands"
    names = ["1.L","1.B","1.big","1.r1","2.L","1.C","1.private"]
    f = LiveFusion.__new__(LiveFusion)
    f.session = SimpleNamespace(_st=st, _name_to_hand=dict(zip(names,range(7))))
    f.layers = (3,5,7)
    f.hidden = 2
    f.device = torch.device("cpu")
    f._bufs = {}
    f.scale = .35
    f.cross_scale = .05
    f._cross_mix = _cross_mix
    f.crossing = SimpleNamespace(latest_ready=lambda _: SimpleNamespace(payload=torch.ones(3,2)))
    f.prepare(list(range(7)), names)
    m = f.cur["mask"]
    def senders(r):
        return {s for s in range(7) if s != r and m[r, s] == 0}
    assert senders(0) == {5}          # L: from C only
    assert senders(1) == {0, 5}       # B: from L and C (and other B)
    assert senders(2) == {5}          # big R: from C and other big Rs, never L or B
    assert senders(3) == {5}          # a worker in another lane: from C only
    assert senders(4) == set()        # another persona
    assert senders(5) == set()        # C: from no one
    assert senders(6) == set()        # an unseen observer
    x = torch.tensor([[[float(i), float(i * i)]] for i in range(1, 8)])
    y = f._make_hook(0)(None,None,x)
    for r in (4, 5, 6):
        assert torch.equal(x[r], y[r])
    assert not torch.equal(x[0], y[0])
    assert torch.equal(f.cur["pub"][0,5], x[5,0])
    f.prepare([0,5], ["1.L","1.C"])   # the rest arrive through Crossing, by the same routes
    assert f.cur["on"][0] == 0 and f.cur["on"][1] == 0
    f.prepare([1], ["1.B"])
    assert f.cur["on"][0] == 1
