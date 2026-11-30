"""Trained per-lobe adapters in the live engine (shared_mind/lobe_adapters).

Tiny random Qwen3 on CPU: the file the trainer writes loads into the engine,
the engine's logits equal the training forward's with the same adapters, only
the named lobes run them, the shared prompt prefix stays on the base model, a
bad file is refused before the model is touched, and shutting down restores the
base model exactly.
"""
import os
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

from channel_forward import ChannelModel, Episode, Row  # noqa: E402
from lora import Adapters  # noqa: E402
from test_comprehension import DONE, Bundle, tiny  # noqa: E402

from synax.brains.hogwild_session import HogwildSession  # noqa: E402
from synax.shared_mind.lobe_adapters import LiveAdapters, describe  # noqa: E402
from synax.shared_mind.sharing_policy import lobe_of  # noqa: E402

LOBES = ("L", "B", "R", "r")
t = lambda xs: torch.tensor([xs])


def trained(model, first=3, scale=0.3):
    """An adapter state as the trainer writes it, with non-zero weights."""
    a = Adapters(model, LOBES, first=first)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in a.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)
    state = a.state_dict()
    a.remove()
    return state


def engine(model, finished, senders, receiver, lead, adapters, share=0):
    s = HogwildSession(Bundle(model), max_hands=4, hand_cap=64, common_cap=8, n_personas=1,
                       persona_common_cap=64, n_ctx=1 if share else 0, ctx_cap=32 if share else 0,
                       adapters=adapters)
    rows, task = senders + [receiver], (1, "*")
    s.claim_hands([r.name for r in rows], task)
    for f in finished:
        s.claim_hands([f.name], task)
        s.set_prompt_len(f.name, len(f.prompt))
        s.prefill(f.name, t(f.prompt))
        for x in f.output:
            s.step([f.name], t([x]))
        s.remove_hand(f.name)
    for r in rows:
        s.set_prompt_len(r.name, len(r.prompt))
    for r in senders:
        s.prefill(r.name, t(r.prompt))
    k = 0
    for _ in range(lead):
        s.step([r.name for r in senders], torch.tensor([[r.output[k]] for r in senders]))
        k += 1
    got = [s.prefill(receiver.name, t(receiver.prompt))[0]]
    for j in range(len(receiver.output) - 1):
        ids = [[r.output[k]] for r in senders] + [[receiver.output[j]]]
        got.append(s.step([r.name for r in rows], torch.tensor(ids))[-1])
        k += 1
    got = torch.stack(got)
    handles = s._fusion.handles if s._fusion else []
    s.shutdown()
    for h in handles:
        h.remove()
    return got


def pair(sender="C", receiver="B"):
    return (Row(sender, [10, 11, 12, 13], list(range(20, 28))),
            Row(receiver, [30, 31, 32], [40, 41, 42, 43]))


def training_logits(model, finished, senders, receiver, lead, state, adapted):
    """The differentiable forward with each token of ``adapted`` hands on its lobe's adapter."""
    channel = ChannelModel(model, n_hands=4, cap=64)
    adapters = Adapters(model, LOBES)
    adapters.load_state_dict(state)
    with torch.no_grad():
        plan = channel.plan_for(Episode(finished, senders + [receiver], lead))
        tokens = {}
        for token, name in plan.names.items():
            if name in adapted:
                tokens.setdefault(lobe_of(name), []).append(token)
        adapters.select_map(tokens, plan.ids.shape[1])
        out = channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:])
    adapters.remove()
    channel.close()
    return out


@pytest.mark.parametrize("finished,sender,receiver,lead", [
    ([], "C", "B", 0), ([DONE], "C", "L", 3), ([DONE], "big", "r1", 2)])
def test_engine_with_a_trained_file_equals_the_training_forward(tmp_path, finished, sender, receiver, lead):
    model = tiny()
    state = trained(model)
    path = tmp_path / "adapters.pt"
    torch.save({"step": 5, "adapters": state}, path)
    first, mine = pair(sender, receiver)
    names = {r.name for r in finished + [first, mine]}
    live = engine(model, finished, [first], mine, lead, str(path))
    ref = training_logits(model, finished, [first], mine, lead, state, names)
    assert torch.allclose(live, ref, atol=1e-4)
    base = engine(model, finished, [first], mine, lead, None)
    assert not torch.allclose(live, base, atol=1e-3), "the adapter must change the engine's output"


def test_the_environment_switch_and_the_lobe_filter(tmp_path, monkeypatch):
    """Run 1 trained with the senders on the base model: PERSONA_ADAPTER_LOBES names the receiving lobe."""
    model = tiny()
    state = trained(model)
    path = tmp_path / "adapters.pt"
    torch.save({"step": 5, "adapters": state}, path)
    first, mine = pair("C", "B")
    monkeypatch.setenv("PERSONA_ADAPTERS", str(path))
    monkeypatch.setenv("PERSONA_ADAPTER_LOBES", "B")
    live = engine(model, [DONE], [first], mine, 2, None)
    monkeypatch.delenv("PERSONA_ADAPTERS")
    monkeypatch.delenv("PERSONA_ADAPTER_LOBES")
    # DONE is a finished B lane: it ran as B, so it is on B's adapter too
    ref = training_logits(model, [DONE], [first], mine, 2, state, {"B", DONE.name})
    assert torch.allclose(live, ref, atol=1e-4)


def test_no_file_means_nothing_installed_and_shutdown_restores_the_model():
    model = tiny()
    before = model(t([1, 2, 3, 4]), use_cache=False).logits
    first, mine = pair()
    plain = engine(model, [], [first], mine, 0, None)
    state = trained(model)
    engine(model, [], [first], mine, 0, state)
    assert not any("LoRALinear" in type(m).__name__ for m in model.modules())
    assert torch.equal(model(t([1, 2, 3, 4]), use_cache=False).logits, before)
    assert torch.equal(engine(model, [], [first], mine, 0, None), plain)


def test_a_lobe_without_an_adapter_runs_on_the_base_model():
    model = tiny()
    state = trained(model)
    first, mine = pair("V", "C")  # neither is in the file
    assert torch.equal(engine(model, [], [first], mine, 0, state), engine(model, [], [first], mine, 0, None))


def test_the_shared_prefix_is_read_on_the_base_model():
    """A prompt prefix several lobes read is written once, on no lobe's adapter."""
    model = tiny()
    state = trained(model)
    seen = []
    s = HogwildSession(Bundle(model), max_hands=4, hand_cap=64, common_cap=8, n_ctx=1, ctx_cap=32,
                       n_personas=1, persona_common_cap=64, adapters=state)
    s.claim_hands(["L", "B"], (1, "*"))
    layer = s.hf.shared.model.layers[4].self_attn
    hook = layer.q_proj.register_forward_hook(
        lambda m, i, o: seen.append(None if m.state["rows"] is None else m.state["rows"].tolist()))
    s.share_prefix(["L", "B"], t([1, 2, 3]))
    s.prefill("L", t([4, 5]))
    s.prefill("B", t([6]))
    s.step(["L", "B"], torch.tensor([[7], [8]]))
    s.step(["B", "L"], torch.tensor([[9], [10]]))
    hook.remove()
    assert s._adapters.adapters.state["rows"] is None
    order = s._adapters.lobes
    one = lambda x: [1.0 if lobe == x else 0.0 for lobe in order]
    assert seen == [None, [one("L")], [one("B")], [one("L"), one("B")], [one("B"), one("L")]]
    s.shutdown()


@pytest.mark.parametrize("spoil,message", [
    (lambda st: st.pop("4.self_attn.q_proj.A.B"), "missing"),
    (lambda st: st.update({"9.self_attn.q_proj.A.B": torch.zeros(32, 8)}), "mixed|missing|unexpected"),
    (lambda st: st.update({"junk": torch.zeros(1)}), "not an adapter key"),
])
def test_an_incomplete_or_foreign_file_is_refused_and_the_model_untouched(spoil, message):
    model = tiny()
    state = trained(model)
    spoil(state)
    with pytest.raises(ValueError, match=message):
        LiveAdapters(model, state)
    assert not any(type(m).__name__ == "LoRALinear" for m in model.modules())


def test_a_file_for_another_model_is_refused():
    model = tiny()
    state = trained(model)
    wrong = {k: (torch.zeros(64, v.shape[1]) if ".A." in k else v) for k, v in state.items()}
    with pytest.raises(ValueError, match="the model needs"):
        LiveAdapters(model, wrong)
    short = {k: v for k, v in state.items() if not k.startswith("7.")}
    with pytest.raises(ValueError, match="ends at layer"):
        LiveAdapters(model, short)
    with pytest.raises(ValueError, match="no lobe"):
        LiveAdapters(model, state, only=["V"])
    assert describe(state) == {"lobes": ("B", "L", "R", "r"), "rank": 8, "first": 3, "last": 7}
    assert not any(type(m).__name__ == "LoRALinear" for m in model.modules())
