"""Regression contract for persona-wide sharing: the mind reads everything of its
persona, execution reads every execution lane of its persona and nothing of the mind
(docs/architecture/README.md)."""
from types import SimpleNamespace
import torch
from synax.shared_mind.attention import SharedAttention
from synax.shared_mind.fusion import LiveFusion, _cross_mix

def fixture():
    st = SharedAttention.__new__(SharedAttention)
    st.tasks = [(1,"*"), (1,"*"), (1,"a"), (1,"b"), (2,"*"), (1,"private")]
    st.n = 6
    st._persona_slot = {1: 0, 2: 1}
    st._lane_slot = {}
    st.unseen = {5}
    st.ctx_of = {}
    st.views = False
    st.targets = {}
    st.prompt_len = {}
    st.length = {k: 3 for k in ["common0","common1","step_header","sep"] + [f"hand{i}" for i in range(6)]}
    return st

def test_attention_boundary():
    st = fixture()
    def hands(h):
        return {r for r, _, _ in st.layout(h) if r.startswith("hand")}

    for mind in (0, 1):  # the mind reads its whole persona, lanes included
        assert hands(mind) == {"hand0", "hand1", "hand2", "hand3"}
    assert hands(2) == hands(3) == {"hand2", "hand3"}  # execution reads execution, never the mind
    assert hands(4) == {"hand4"}  # another persona
    for lane in (2, 3):  # nor the mind's finished history
        assert "common0" not in {r for r, _, _ in st.layout(lane)}

def test_verifiers_publish_but_never_receive():
    st = fixture()
    st.mode = "hands"
    names = ["1.L","1.C","1.R","1.v_live_x2","2.L","1.private"]
    f = LiveFusion.__new__(LiveFusion)
    f.session = SimpleNamespace(_st=st, _name_to_hand=dict(zip(names,range(6))))
    f.layers = (3,5,7)
    f.hidden = 2
    f.device = torch.device("cpu")
    f._bufs = {}
    f.scale = .35
    f.cross_scale = .05
    f._cross_mix = _cross_mix
    f.crossing = SimpleNamespace(latest_ready=lambda _: SimpleNamespace(payload=torch.ones(3,2)))
    f.prepare([0,1,2,3,4], names[:5])
    m = f.cur["mask"]
    assert torch.equal(m[0,:4],torch.zeros(4))
    assert m[1,1] == 0 and torch.isneginf(m[1,[0,2,3,4]]).all()
    assert m[3,3] == 0 and torch.isneginf(m[3,[0,1,2,4]]).all()
    assert m[2,2] == 0 and m[2,3] == 0  # an R lane mixes with the other R lane
    assert torch.isneginf(m[2,[0,1,4]]).all()  # and with nothing of the mind or another persona
    assert torch.isneginf(m[4,:4]).all()
    x = torch.tensor([[[1.,2.]],[[4.,5.]],[[2.,3.]],[[3.,4.]],[[9.,9.]]])
    y = f._make_hook(0)(None,None,x)
    assert torch.equal(x[1],y[1]) and torch.equal(x[3],y[3])  # verifiers receive nothing
    assert not torch.equal(x[2],y[2])  # the R lane received the other lane
    assert torch.equal(f.cur["pub"][0,1], x[1,0])
    assert not torch.equal(x[0],y[0])
    f.prepare([0,1], names[:2])
    assert f.cur["on"][0] == 1 and f.cur["on"][1] == 0
