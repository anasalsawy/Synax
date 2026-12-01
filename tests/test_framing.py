"""Peers read as finished, labelled pieces (shared_mind/framing)."""
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from synax.brains.hogwild_session import HogwildSession
from synax.shared_mind.framing import END, NOTE, ends_piece

from test_cognition import ByteTokenizer

TASK = (1, "*")


@pytest.fixture(scope="module", autouse=True)
def model():
    global MODEL
    torch.manual_seed(3)
    cfg = transformers.Qwen3Config(vocab_size=257, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                   max_position_embeddings=4096, attn_implementation="eager")
    MODEL = transformers.Qwen3ForCausalLM(cfg).eval()


def session(framing=True, **kw):
    hf = SimpleNamespace(shared=MODEL, forward_lock=threading.RLock(), device=torch.device("cpu"),
                         tokenizer=ByteTokenizer())
    kw.setdefault("signals", False if kw.get("unified") is None else None)
    return HogwildSession(hf, max_hands=4, hand_cap=160, common_cap=64, n_personas=1, persona_common_cap=256,
                          framing=framing, **kw)


def words(s, text):
    return torch.tensor([s.framing.ids(text)])


def seen(s, reader):
    st = s._st
    return {n: c for n, c, _ in st.layout(s._name_to_hand[reader])}


def say(s, name, text):
    for t in s.framing.ids(text):
        s.step([name], torch.tensor([[t]]))


def start(s, *names):
    s.claim_hands(list(names), TASK)
    for n in names:
        ids = words(s, "You think.")
        s.set_prompt_len(n, ids.shape[1])
        s.prefill(n, ids)


def test_what_ends_a_piece():
    assert all(ends_piece(t) for t in (".", " done.", "?\"", "line\n", "!) "))
    assert not any(ends_piece(t) for t in ("", " word", ",", " 3", "  "))


def test_a_reader_sees_finished_sentences_only_with_a_label():
    s = session()
    try:
        start(s, "L", "dim1")
        h = s._name_to_hand["dim1"]
        assert seen(s, "L")[f"hand{h}"] == 0
        say(s, "dim1", "half a thou")
        view = seen(s, "L")
        assert view[f"hand{h}"] == 0 and f"label{h}" not in view and "step_header" not in view
        say(s, "dim1", "ght.")
        view = seen(s, "L")
        assert view[f"hand{h}"] == len("half a thought.")  # the prompt stays private
        assert view[f"label{h}"] > 0 and view["step_header"] > 0 and view["sep"] > 0
        names = [n for n, c, _ in s._st.layout(s._name_to_hand["L"])]
        assert names.index("step_header") < names.index(f"label{h}") < names.index(f"hand{h}") < names.index("sep")
        say(s, "dim1", " more")
        assert seen(s, "L")[f"hand{h}"] == len("half a thought.")  # the unfinished words wait
        s.step(["L"], words(s, "x"))
    finally:
        s.shutdown()


def test_a_long_run_without_an_end_is_still_published():
    s = session(framing={"chunk": 8})
    try:
        start(s, "L", "dim1")
        say(s, "dim1", "abcdefghij")
        assert seen(s, "L")[f"hand{s._name_to_hand['dim1']}"] == 8
    finally:
        s.shutdown()


def test_a_lobe_named_live_reads_every_word_without_labels():
    s = session(framing={"live": ["B"]})
    try:
        start(s, "L", "dim1")
        say(s, "L", "half")
        view = seen(s, "dim1")
        assert view[f"hand{s._name_to_hand['L']}"] == 4
        assert not any(n.startswith("label") for n in view)
    finally:
        s.shutdown()


def test_lanes_are_told_apart_and_a_label_is_read_once():
    s = session()
    try:
        s.label_as("dim1", "B, on dates")
        start(s, "L", "dim1", "dim2")
        st = s._st
        assert set(s._labels) == {"L, who speaks", "B, on dates", "B lane 2"}
        assert st.length[f"label{s._name_to_hand['dim1']}"] == len(s.framing.label_ids("B, on dates", 32))
        s.remove_hand("dim2")
        encoded = []
        s._encode = lambda *a: encoded.append(a)
        start(s, "dim2")
        assert not encoded  # the same words are not read again
        h = s._name_to_hand["dim2"]
        n, layers = s._labels["B lane 2"]
        at = st.region[f"label{h}"][0]
        for li, (k, v) in layers.items():
            assert torch.equal(st.buf[li][0][:, at:at + n], k) and torch.equal(st.buf[li][1][:, at:at + n], v)
    finally:
        s.shutdown()


def test_a_long_label_is_shortened_to_fit():
    s = session()
    try:
        s._ensure_started()
        got = s.framing.label_ids("B, on " + "very long " * 20, 32)
        assert len(got) <= 32 and s.framing.tok.decode(got).endswith("is thinking] ")
    finally:
        s.shutdown()


def test_finished_words_keep_their_label_in_history():
    s = session()
    try:
        start(s, "L", "dim1")
        say(s, "dim1", "Noted.")
        st = s._st
        common = st.history_region_for(TASK)
        h = s._name_to_hand["dim1"]
        label, before = st.length[f"label{h}"], st.length[common]
        s.remove_hand("dim1")
        assert st.length[common] == before + label + len("Noted.")
        s.step(["L"], words(s, "x"))
    finally:
        s.shutdown()


def test_a_signal_shows_its_words_at_once():
    s = session(signals=True)
    try:
        start(s, "L", "dim1")
        say(s, "L", "look here")
        h = s._name_to_hand["L"]
        prompt = s._st.prompt_len[h]
        assert seen(s, "dim1")[f"hand{h}"] == 0
        s.direct("L", "dim1", "L", prompt, prompt + 4, "assign")
        assert seen(s, "dim1")[f"hand{h}"] == 4
    finally:
        s.shutdown()


def test_unfinished_peer_words_change_nothing():
    """A reader's states are the same as alone until a peer finishes a piece."""
    out = []
    for peers in ((), ("dim1",)):
        s = session()
        try:
            start(s, "L", *peers)
            for n in peers:
                say(s, n, "no end yet")
            out.append(s.step(["L"], words(s, "x")).clone())
        finally:
            s.shutdown()
    assert torch.allclose(out[0], out[1], atol=1e-5)


def test_framing_off_is_the_earlier_engine():
    s = session(framing=False)
    try:
        s.claim_hands(["L", "dim1"], TASK)
        assert not any(n.startswith("label") for n in s._st.region)
    finally:
        s.shutdown()


def test_the_engine_opens_the_limit_for_framed_readers_only():
    s = session(unified="init", framing={"live": ["B"]})
    try:
        start(s, "L")
        from synax.shared_mind.peer_reader import lobe_index
        free = s._st.gate.free
        assert bool(free[lobe_index("L")]) and not bool(free[lobe_index("B")])
        state = torch.randn(2, s.unified.shape["hidden"])
        lobes = torch.tensor([lobe_index("L"), lobe_index("B")])
        limit = s._st.gate.limit(0, state, lobes, torch.tensor([False, False]))
        assert float(limit[0]) == 1 and abs(float(limit[1]) - 0.30) < 1e-4
    finally:
        s.shutdown()


def test_the_fixed_shape_path_reads_the_same_pieces():
    """The path a CUDA graph captures: same words, same states as the eager step."""
    out = []
    for static in (False, True):
        s = session(unified="init")
        try:
            st = s._ensure_started()
            if static:
                st.enable_static(torch.device("cpu"), torch.float32)
                # the engine lays these buffers out before it reads the framing text
                s._encode("step_header", s.framing.ids(NOTE))
                s._encode("sep", s.framing.ids(END))
            names = ["L", "dim1"]
            start(s, *names)
            say(s, "dim1", "Done.")
            hands = [s._name_to_hand[n] for n in names]
            rows = []
            for a, b in zip(s.framing.ids("abc"), s.framing.ids("x.y")):
                cur = torch.tensor([[a], [b]])
                if static:
                    st.mode = "static"
                    s._fusion.prepare(hands, names)
                    st.static_plan(hands)
                    with torch.no_grad():
                        rows.append(MODEL(input_ids=cur, use_cache=False).logits[:, -1])
                    s.signals.after_step(hands)
                    s._fusion.publish(hands, names)
                    s._fusion.cur, st.mode = None, "hands"
                    before = [st.length[f"hand{h}"] for h in hands]
                    for h, at, row in zip(hands, before, cur):
                        st.length[f"hand{h}"] += 1
                        s._publish(h, at, row)
                else:
                    rows.append(s.step(names, cur))
            out.append(torch.stack(rows))
        finally:
            s.shutdown()
    assert torch.allclose(out[0], out[1], atol=1e-5)


def test_without_the_kernel_no_step_scores_the_reserved_buffer():
    """A graph step without the segment kernel reads every reserved slot, which took whole seconds
    on the model. Without the kernel (as here, on a CPU) no graph is built."""
    s = session(framing=False, use_cuda_graph=True, n_ctx=0, n_lanes=0)
    try:
        with pytest.warns(RuntimeWarning, match="without the CUDA graph"):
            s.claim_hands(["L", "B"], TASK)
        assert s._st.segattn is False and s._graph is None
        assert s.step(["L", "B"], torch.tensor([[1], [2]])).shape[0] == 2
    finally:
        s.shutdown()
