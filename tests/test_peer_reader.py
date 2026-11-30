"""Receiver-aware peer reading (shared_mind/peer_reader) in the engine.

Tiny random Qwen3 on CPU. Untrained it changes nothing (the hand decodes as if
alone). With weights: the engine's logits equal the training forward's, the
static (graph) path equals the eager one, local attention is untouched, only
permitted peers are read, and the weights can be learned.
"""
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

from channel_forward import ChannelModel, Episode, Row  # noqa: E402
from test_comprehension import DONE, Bundle, tiny  # noqa: E402

from synax.brains.hogwild_session import HogwildSession  # noqa: E402
from synax.shared_mind.peer_reader import PeerReader  # noqa: E402

t = lambda xs: torch.tensor([xs])


@pytest.fixture(autouse=True)
def attention_only(monkeypatch):
    monkeypatch.setenv("PERSONA_FUSION", "0")


def weights(model, seed=3, scale=0.4):
    """A reader with every parameter non-zero, so each part has an effect."""
    reader = PeerReader.for_model(model, rank=4, q_rank=4)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in reader.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return reader.eval()


def open_session(model, rows, task=(1, "*"), **kw):
    s = HogwildSession(Bundle(model), max_hands=4, hand_cap=64, common_cap=8, n_personas=2,
                       persona_common_cap=64, **kw)
    tasks = task if isinstance(task, list) else [task] * len(rows)
    for r, tk in zip(rows, tasks):
        s.claim_hands([r.name], tk)
        s.set_prompt_len(r.name, len(r.prompt))
    return s


def engine_logits(model, finished, senders, receiver, lead, directives=(), hidden=False, **kw):
    rows = senders + [receiver]
    s = HogwildSession(Bundle(model), max_hands=4, hand_cap=64, common_cap=8, n_personas=1,
                       persona_common_cap=64, **kw)
    s.claim_hands([r.name for r in rows], (1, "*"))
    for f in finished:
        s.claim_hands([f.name], (1, "*"))
        s.set_prompt_len(f.name, len(f.prompt))
        s.prefill(f.name, t(f.prompt))
        for x in f.output:
            s.step([f.name], t([x]))
        s.remove_hand(f.name)
    for r in rows:
        s.set_prompt_len(r.name, len(r.prompt))
    if hidden:  # the senders cannot be attended to at all
        for r in senders:
            s.set_unseen(r.name)
    pending = list(directives)

    def issue():
        for d in list(pending):
            issuer, target, source, a, z, kind = d
            h = s._name_to_hand[rows[source].name]
            p = len(rows[source].prompt)
            if s._st.length[f"hand{h}"] >= p + z:
                s.direct(rows[issuer].name, rows[target].name, rows[source].name, p + a, p + z, kind)
                pending.remove(d)

    for r in senders:
        s.prefill(r.name, t(r.prompt))
        issue()
    k = 0
    for _ in range(lead):
        s.step([r.name for r in senders], torch.tensor([[r.output[k]] for r in senders]))
        k += 1
        issue()
    got = [s.prefill(receiver.name, t(receiver.prompt))[0]]
    for j in range(len(receiver.output) - 1):
        issue()
        ids = [[r.output[k]] for r in senders] + [[receiver.output[j]]]
        got.append(s.step([r.name for r in rows], torch.tensor(ids))[-1])
        k += 1
    got = torch.stack(got)
    s.shutdown()
    return got


def training_logits(model, finished, senders, receiver, lead, reader=None, **channels):
    channel = ChannelModel(model, n_hands=4, cap=64, reader=reader, layers=())
    with torch.no_grad():
        plan = channel.plan_for(Episode(finished, senders + [receiver], lead), activation=False, **channels)
        out = channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:])
    channel.close()
    return out


def pair(sender="C", receiver="B", payload=range(20, 28)):
    return (Row(sender, [10, 11, 12, 13], list(payload)), Row(receiver, [30, 31, 32], [40, 41, 42, 43]))


CASES = [([], "C", None, 0), ([DONE], "C", None, 3), ([DONE], "big", "C", 2), ([], "r1", None, 0)]


def build(sender, second):
    first, mine = pair(sender, "L" if sender == "B" else "B")
    return [first] + ([Row(second, [14, 15], list(range(50, 58)))] if second else []), mine


@pytest.mark.parametrize("finished,sender,second,lead", CASES)
def test_engine_with_a_reader_equals_the_training_forward(finished, sender, second, lead):
    model = tiny()
    reader = weights(model)
    senders, mine = build(sender, second)
    live = engine_logits(model, finished, senders, mine, lead, peer_reader=reader)
    ref = training_logits(model, finished, senders, mine, lead, reader=reader)
    assert torch.allclose(live, ref, atol=1e-4)
    assert not torch.allclose(live, engine_logits(model, finished, senders, mine, lead), atol=1e-3)


def test_an_untrained_reader_leaves_the_hand_as_if_alone():
    model = tiny()
    senders, mine = build("big", "r1")
    alone = engine_logits(model, [DONE], senders, mine, 2, hidden=True)  # history and own words only
    fresh = engine_logits(model, [DONE], senders, mine, 2, peer_reader=PeerReader.for_model(model, rank=4, q_rank=4))
    assert torch.allclose(fresh, alone, atol=1e-5)
    shared = engine_logits(model, [DONE], senders, mine, 2)
    assert not torch.allclose(shared, alone, atol=1e-3), "without a reader the peers are in the softmax"


def test_local_attention_is_untouched_by_what_peers_say():
    """With the reader's output switched off, nothing a peer writes can reach the receiver."""
    model = tiny()
    reader = weights(model)
    with torch.no_grad():
        for block in reader.blocks.values():
            block.alpha.zero_()
    a = engine_logits(model, [], [pair(payload=range(20, 28))[0]], pair()[1], 2, peer_reader=reader)
    b = engine_logits(model, [], [pair(payload=range(60, 68))[0]], pair()[1], 2, peer_reader=reader)
    assert torch.equal(a, b)
    on = weights(model)
    assert not torch.allclose(
        engine_logits(model, [], [pair(payload=range(20, 28))[0]], pair()[1], 2, peer_reader=on),
        engine_logits(model, [], [pair(payload=range(60, 68))[0]], pair()[1], 2, peer_reader=on), atol=1e-4)


@pytest.mark.parametrize("task,unseen", [((2, "*"), False), ((1, "*"), True)])
def test_another_persona_and_a_hidden_hand_are_never_read(task, unseen):
    model = tiny()
    reader = weights(model)
    receiver = Row("B", [30, 31, 32], [])

    def run(payload):
        sender = Row("dim1", [10, 11], [])
        s = open_session(model, [sender, receiver], task=[task, (1, "*")], peer_reader=reader)
        if unseen:
            s.set_unseen("dim1")
        s.prefill("dim1", t([10, 11] + payload))
        out = s.prefill("B", t(receiver.prompt))
        out = s.step(["dim1", "B"], torch.tensor([[5], [40]]))[1]
        s.shutdown()
        return out

    assert torch.equal(run([20, 21, 22]), run([60, 61, 62]))


def test_a_peers_private_prompt_is_not_read():
    model = tiny()
    reader = weights(model)
    s = open_session(model, [Row("C", [1, 2, 3], []), Row("B", [4], [])], peer_reader=reader)
    s.prefill("C", t([1, 2, 3, 20, 21]))
    s.prefill("B", t([4]))
    s.step(["C", "B"], torch.tensor([[5], [6]]))
    peer = s._st.peer
    b = 1
    col, first, n = peer["rows"][b]["hand0"]
    assert (first, n) == (3, 2), "only the two tokens after C's private prompt"
    assert torch.isfinite(peer["mask"][b, col:col + n]).all()
    assert torch.isinf(peer["mask"][b, col - first:col]).all()
    s.shutdown()


@pytest.mark.parametrize("sender", ["C", "big"])
def test_the_static_graph_path_equals_the_eager_path(sender):
    """_static_attend is what a CUDA graph replays; on CPU it runs eagerly with the same fixed buffers."""
    model = tiny()
    reader = weights(model)
    results = {}
    for static in (False, True):
        s = open_session(model, [Row(sender, [10, 11], []), Row("B", [30], [])], peer_reader=reader,
                         signals=True)
        st = s._ensure_started()
        if static:
            st.enable_static(torch.device("cpu"), torch.float32)
        s.prefill(sender, t([10, 11, 20, 21, 22]))
        s.prefill("B", t([30, 31]))
        s.direct(sender, "B", sender, 3, 5, "requirement")
        got = []
        for a, b in [(23, 40), (24, 41), (25, 42), (26, 43)]:
            hands = [s._name_to_hand[sender], s._name_to_hand["B"]]
            if static:
                st.static_plan(hands)
                st.mode = "static"
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([[a], [b]]), use_cache=False).logits[:, -1]
                st.mode = "hands"
                for h in hands:
                    st.length[f"hand{h}"] += 1
                s.signals.after_step(hands)
            else:
                out = s.step([sender, "B"], torch.tensor([[a], [b]]))
            got.append(out)
        masses = [d.mass for d in s.signals.open.values()]
        results[static] = (torch.stack(got), s.signals.coverage(1), masses)
        s.shutdown()
    assert torch.allclose(results[False][0], results[True][0], atol=1e-4)
    for a, b in zip(results[False][1], results[True][1]):
        assert a["receiver"] == b["receiver"] and a["unread"] == b["unread"]
        assert a["mean"] == pytest.approx(b["mean"], abs=1e-4)
    assert results[False][2] == pytest.approx(results[True][2], abs=1e-4)


def test_a_saved_reader_loads_into_the_engine_and_only_into_its_model(tmp_path, monkeypatch):
    model = tiny()
    reader = weights(model)
    path = tmp_path / "reader.pt"
    reader.save(path, step=1)
    senders, mine = build("C", None)
    want = engine_logits(model, [], senders, mine, 2, peer_reader=reader)
    monkeypatch.setenv("PERSONA_PEER_READER", str(path))
    assert torch.allclose(engine_logits(model, [], senders, mine, 2), want, atol=1e-6)
    other = torch.load(path, weights_only=True)
    other["config"]["hidden"] = 64
    with pytest.raises(ValueError, match="the model needs"):
        PeerReader.load(model, other)


def test_the_reader_learns_to_use_what_a_peer_says():
    """A mechanical learning check on a tiny frozen random model, not a measure of
    comprehension: training only the reader, the receiver learns to answer with the
    word its peer wrote, and a mismatched peer changes the answer."""
    model = tiny()
    for p in model.parameters():
        p.requires_grad_(False)
    reader = PeerReader.for_model(model, rank=16, q_rank=8)
    channel = ChannelModel(model, n_hands=2, cap=32, reader=reader, layers=())
    words = [61, 67, 71, 73]

    def plan(word):
        ep = Episode([], [Row("C", [10, 11], [word, word, word, word]), Row("B", [30, 31], [40, 41])], 2)
        return channel.plan_for(ep, activation=False)

    plans = [(plan(w), w) for w in words]
    opt = torch.optim.Adam(reader.parameters(), lr=3e-2)

    def loss_of(p, w):
        return torch.nn.functional.cross_entropy(
            channel.logits(p, [p.receiver_tokens[p.receiver_prompt - 1]]), torch.tensor([w]))

    with torch.no_grad():
        before = sum(float(loss_of(p, w)) for p, w in plans) / len(plans)
    for step in range(120):
        p, w = plans[step % len(plans)]
        opt.zero_grad()
        loss_of(p, w).backward()
        opt.step()
    with torch.no_grad():
        after = sum(float(loss_of(p, w)) for p, w in plans) / len(plans)
        said = [int(channel.logits(p, [p.receiver_tokens[p.receiver_prompt - 1]]).argmax()) for p, _ in plans]
    with torch.no_grad():  # the same trained reader with the channel closed
        closed = []
        for w in words:
            ep = Episode([], [Row("C", [10, 11], [w] * 4), Row("B", [30, 31], [40, 41])], 2)
            p = channel.plan_for(ep, activation=False, attention=False)
            closed.append(int(channel.logits(p, [p.receiver_tokens[p.receiver_prompt - 1]]).argmax()))
    channel.close()
    print(f"\nreader learning check: loss {before:.3f} -> {after:.3f}, answers {said} for peers {words}, "
          f"channel closed {closed}")
    assert after < before - 0.5  # the frozen random model's small logits bound how low this can go
    assert said == words, "each answer follows the word that peer wrote"
    assert len(set(closed)) == 1, "with nothing to read, the answer cannot depend on the peer"
