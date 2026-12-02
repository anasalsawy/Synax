"""Regression contract on the layout and fusion buffers themselves: attention is
persona-wide; activation follows the directed routes (docs/architecture/README.md)."""
from types import SimpleNamespace
import torch
from synax.shared_mind.attention import SharedAttention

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

