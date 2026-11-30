"""The comprehension training (training/) held to the live engine.

On a tiny randomly initialised Qwen3 on CPU: the differentiable forward gives
the engine's own logits for both channels; adapters start as a no-op, touch
only the receiving lobe's tokens and come off cleanly; the datasets only use
permitted routes and keep their splits apart.
"""
import pathlib
import sys
import threading

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

import dataset  # noqa: E402
from channel_forward import ChannelModel, Episode, Row  # noqa: E402
from lora import Adapters  # noqa: E402

from synax.brains.hogwild_session import HogwildSession  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=4096, attn_implementation="eager")
    return transformers.Qwen3ForCausalLM(cfg).eval()


class Bundle:
    def __init__(self, model):
        self.shared, self.device, self.forward_lock = model, torch.device("cpu"), threading.RLock()


def engine_logits(model, finished, senders, receiver, lead):
    """The receiver's next-word scores from the real HogwildSession."""
    t = lambda xs: torch.tensor([xs])
    s = HogwildSession(Bundle(model), max_hands=4, hand_cap=64, common_cap=8, n_personas=1, persona_common_cap=64)
    rows, task = senders + [receiver], (1, "*")
    s.claim_hands([r.name for r in rows], task)  # live hands keep the persona's history alive
    for f in finished:
        s.claim_hands([f.name], task)
        s.set_prompt_len(f.name, len(f.prompt))
        s.prefill(f.name, t(f.prompt))
        for x in f.output:
            s.step([f.name], t([x])[:, :1])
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


DONE = Row("dim1", [1, 2, 3], [4, 5, 6, 7])  # a finished B lane


def rows(sender):
    return (Row(sender, [10, 11, 12, 13], list(range(20, 28))),
            Row("B" if sender == "L" else "L", [30, 31, 32], [40, 41, 42, 43]))


@pytest.mark.parametrize("finished,sender,second,lead", [
    ([], "C", None, 0), ([DONE], "C", None, 3), ([], "r1", None, 0), ([DONE], "L", None, 2), ([DONE], "big", "C", 2),
])
def test_training_forward_is_the_engines_forward(finished, sender, second, lead):
    model = tiny()
    first, receiver = rows(sender)
    senders = [first] + ([Row(second, [14, 15], list(range(50, 58)))] if second else [])
    live = engine_logits(model, finished, senders, receiver, lead)
    channel = ChannelModel(model, n_hands=4, cap=64)
    with torch.no_grad():
        plan = channel.plan_for(Episode(finished, senders + [receiver], lead))
        mine = channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:])
    channel.close()
    assert torch.allclose(mine, live, atol=1e-4)


def test_each_channel_can_be_closed_and_changes_only_what_it_carries():
    model = tiny()
    channel = ChannelModel(model, n_hands=4, cap=64)

    def run(sender, **kw):
        s, r = rows(sender)
        plan = channel.plan_for(Episode([], [s, r], 0), **kw)
        with torch.no_grad():
            return channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:])

    assert not torch.allclose(run("C"), run("C", attention=False))
    assert not torch.allclose(run("C"), run("C", activation=False))
    # r -> L is not an activation route: closing activation changes nothing
    assert torch.allclose(run("r1"), run("r1", activation=False))
    channel.close()


def test_adapters_start_neutral_touch_only_the_receiver_and_roll_back():
    model = tiny()
    base_weights = {k: v.clone() for k, v in model.state_dict().items()}
    channel = ChannelModel(model, n_hands=4, cap=64)
    sender, receiver = rows("C")
    plan = channel.plan_for(Episode([], [sender, receiver], 0), activation=False, attention=False)
    everything = list(range(plan.ids.shape[1]))
    with torch.no_grad():
        base = channel.logits(plan, everything)
    adapters = Adapters(model, ("L", "B"))
    with torch.no_grad():
        adapters.select("L", plan.receiver_tokens, plan.ids.shape[1])
        assert torch.allclose(channel.logits(plan, everything), base, atol=1e-6)
        for p in adapters.parameters():
            p.add_(0.05)
        changed = channel.logits(plan, everything)
    others = [t for t in everything if t not in plan.receiver_tokens]
    assert torch.allclose(changed[others], base[others], atol=1e-5)
    assert not torch.allclose(changed[plan.receiver_tokens], base[plan.receiver_tokens])
    assert all(not p.requires_grad for n, p in model.named_parameters() if ".A." not in n and ".B." not in n)
    adapters.remove()
    channel.close()
    after = model.state_dict()
    assert after.keys() == base_weights.keys()
    assert all(torch.equal(after[k], v) for k, v in base_weights.items())


def test_datasets_use_only_permitted_routes_and_keep_splits_apart():
    for split in ("train", "val", "test"):
        episodes = dataset.build(split, 400, 7)
        assert {e["kind"] for e in episodes} == set(dataset.KINDS)
        for e in episodes:
            receiver = e["live"][-1]
            for sender in e["finished"] + e["live"][:-1]:
                tasks = (1, sender["lane"]), (1, receiver["lane"])
                a, b = dataset.lobe_of(sender["name"]), dataset.lobe_of(receiver["name"])
                if e["kind"] == "signal":
                    assert dataset.can_inject(tasks[0], a, tasks[1], b)
                else:
                    assert dataset.can_attend(tasks[1], b, tasks[0], a)
            # the answer is never given away in the receiver's own prompt
            if e["kind"] in ("relay", "live_relay", "correction", "signal"):
                assert e["answer"] not in receiver["prompt"]
    names = [set(dataset.NAMES[s]) for s in ("train", "val", "test")]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
    assert not set(dataset.SAY["train"]) & set(dataset.SAY["test"])
    assert not set(dataset.ASK["train"]) & set(dataset.ASK["test"])
    assert dataset.build("test", 50, 3) == dataset.build("test", 50, 3)
