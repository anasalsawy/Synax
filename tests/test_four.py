"""The four-configuration experiment (training/four.py ...) checked mechanically on a tiny
random model on CPU: the training forward is the live engine's for every configuration, channels
and routes hold, the four runs start identically, training resumes exactly, and evaluation fills
every reported measure. Nothing here says anything about what the 32B model will learn.
"""
import collections
import pathlib
import sys
import threading

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))

import eval4  # noqa: E402
import four  # noqa: E402
import live  # noqa: E402
import scenarios  # noqa: E402
import thoughts  # noqa: E402
import train4  # noqa: E402
from lora import Adapters  # noqa: E402

from synax.shared_mind.sharing_policy import can_attend, can_inject, lobe_of  # noqa: E402

LAYERS = 8


def tiny():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=258, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=4096, attn_implementation="eager")
    return transformers.Qwen3ForCausalLM(cfg).eval()


class Tok:
    """One token per byte; 0 ends a reply."""
    chat_template = "<think>"
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [b or 1 for b in text.encode()]} if text not in ("<|im_end|>", "<|endoftext|>") \
            else {"input_ids": [0, 0]}

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if 0 < i < 256).decode("utf-8", "replace")


class Bundle:
    def __init__(self, model):
        self.shared, self.device, self.forward_lock = model, torch.device("cpu"), threading.RLock()
        self.tokenizer = Tok()


def items(kinds=scenarios.KINDS):
    data = train4.Data(Tok())
    rows = scenarios.read("val")
    first = {}
    for row in rows:
        first.setdefault(row["kind"], row)
    return [data.encode(first[k]) for k in kinds]


def randomise(adapters, size=0.05):
    g = torch.Generator().manual_seed(3)
    adapters.load_state_dict({k: v.float() if ".A." in k else size * torch.randn(v.shape, generator=g)
                              for k, v in adapters.state_dict().items()})


def test_configurations_differ_only_in_activation_layers():
    assert four.layers_of("A", 64) == ()
    assert four.layers_of("B", 64) == (32,)
    assert four.layers_of("C", 64) == tuple(range(64))
    assert four.layers_of("D", 64) == tuple(range(32))
    for c in "BCD":
        assert four.scale_of(c, 64, 0.1) * len(four.layers_of(c, 64)) == pytest.approx(0.1)
        assert four.scale_of(c, 64, 0.1, per_layer=True) == 0.1
    assert four.scale_of("A", 64, 0.1) == 0.0


def test_push_moves_only_permitted_rows_by_the_stated_amount():
    torch.manual_seed(0)
    h = torch.randn(4, 16) * torch.tensor([1.0, 40.0, 1.0, 1.0])[:, None]  # sizes far apart
    no = float("-inf")
    mask = torch.tensor([[0, no, no, no], [0, 0, 0, no], [no, no, 0, no], [no, 0, no, 0.0]])
    out = four.push_mix(h, scale=0.1, mask=mask)
    assert torch.equal(out[0], h[0]) and torch.equal(out[2], h[2])
    for row in (1, 3):
        assert float((out[row] - h[row]).norm() / h[row].norm()) == pytest.approx(0.1, rel=1e-4)
    toward = h[1] - h[3]  # row 3 has one sender, row 1
    assert torch.nn.functional.cosine_similarity(out[3] - h[3], toward, dim=0) > 0.999
    assert torch.equal(four.push_mix(h, scale=0.0, mask=mask), h)
    x = h.clone().requires_grad_(True)
    four.push_mix(x, scale=0.1, mask=mask).sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("mix", ["push", "engine"])
@pytest.mark.parametrize("config", four.CONFIGS)
def test_training_forward_is_the_live_engines_with_adapters(config, mix):
    model = tiny()
    run = train4.Run(model, Tok(), config, mix=mix, strength=0.8)
    randomise(run.adapters)
    mine = items(("multi", "correction", "hidden", "solo"))
    result = live.parity(Bundle(model), [x["episode"] for x in mine], config, run.channel_model,
                         adapters=run.adapters, mix=mix, strength=0.8)
    assert result["next_word_agreement"] == 1.0 and result["median_logprob_gap"] < 1e-3, result


def live_scores(model, config, item, *, attention=True, activation=True, adapters=None):
    engine = live.LiveEngine(Bundle(model), config, adapters=adapters, strength=0.8, personas=1, hand_cap=512)
    engine.channels(attention, activation)
    try:
        return engine.forced(item["episode"])
    finally:
        engine.close()


def test_each_configuration_mixes_only_its_layers_in_the_live_engine():
    model = tiny()
    item = items(("relay",))[0]
    hidden_states = {}
    for config in four.CONFIGS:
        engine = live.LiveEngine(Bundle(model), config, strength=0.8, personas=1)
        assert len(engine.s._fusion.handles) == len(four.layers_of(config, LAYERS))
        engine.close()
        hidden_states[config] = live_scores(model, config, item)
    open_ = {c: live_scores(model, c, item, activation=False) for c in four.CONFIGS}
    for c in "BCD":
        assert torch.allclose(open_[c], hidden_states["A"], atol=1e-5)  # activation closed = attention only


def test_a_hidden_sender_reaches_the_receiver_only_through_activation():
    model = tiny()
    item = items(("hidden",))[0]
    ep = item["episode"]
    other = items(("hidden",))[0]
    sender = other["episode"].live[0]
    sender.prompt = [(t % 200) + 20 for t in sender.prompt]  # a different private word
    with_a = live_scores(model, "C", item)
    with_b = live_scores(model, "C", other)
    assert not torch.allclose(with_a, with_b, atol=1e-5)
    closed_a = live_scores(model, "C", item, activation=False)
    closed_b = live_scores(model, "C", other, activation=False)
    assert torch.allclose(closed_a, closed_b, atol=1e-5)
    assert torch.allclose(live_scores(model, "A", item), live_scores(model, "A", other), atol=1e-5)
    assert ep.hidden


def test_scenarios_use_only_permitted_routes_and_keep_splits_apart():
    seen = collections.defaultdict(set)
    for split in ("train", "val", "test"):
        rows = scenarios.read(split)
        assert rows == scenarios.build(split, scenarios.SIZES[split],
                                       {"train": 11, "val": 12, "test": 13}[split])  # files match the code
        assert {r["kind"] for r in rows} == set(scenarios.KINDS)
        for row in rows:
            me, hands = row["receiver"], row["senders"]
            assert len(hands) <= 3 and len({h["name"] for h in hands} | {me["name"]}) == len(hands) + 1
            for h in hands:
                tasks = (1, h["lane"]), (1, me["lane"])
                assert can_attend(tasks[1], lobe_of(me["name"]), tasks[0], lobe_of(h["name"]))
            if row["kind"] == "hidden":
                s = hands[0]
                assert len(hands) == 1 and can_inject((1, s["lane"]), lobe_of(s["name"]), (1, me["lane"]),
                                                      lobe_of(me["name"]))
                assert row["answer"] not in s["say"] and row["answer"] in s["prompt"]
                assert row["answer"] in row["options"]
            if row["kind"] in ("relay", "multi", "correction"):
                assert all(any(x in h["say"] for h in hands) for h in hands for x in h["must"])
            if row["kind"] == "correction":
                assert row["answer"] != row["stale_answer"] and any(h["name"] == "C" for h in hands)
            if row["kind"] == "solo":
                assert not hands
            seen[split].add(row["problem"])
        assert {r["receiver"]["name"] for r in rows if r["kind"] == "hidden"} == {"L", "B", "big", "r1"}
        assert any(r["kind"] == "hidden" and r["receiver"]["name"] == "L" and r["senders"][0]["name"] == "C"
                   for r in rows)
    assert "seats" not in seen["train"] and "seats" in seen["test"]
    assert not set(scenarios.THINK["train"]) & set(scenarios.THINK["test"])


def test_encoding_pads_senders_and_marks_what_only_they_wrote():
    for item in items():
        ep = item["episode"]
        me = ep.live[-1]
        assert item["targets"] == me.output and len(item["weight"]) == len(me.output)
        for s in ep.live[:-1]:
            assert len(s.output) >= ep.lead + len(me.output) - 1
        assert not set(item["bag"]) & (set(me.prompt) | set(me.output))
        assert bool(item["bag"]) <= (item["kind"] in train4.UNNEEDED)


def test_four_runs_start_identically_and_train_and_resume_exactly(tmp_path):
    hashes = set()
    few = items(("relay", "hidden", "unrelated_multi", "knowledge"))
    results = {}
    for config in four.CONFIGS:
        model = tiny()
        before = train4.fingerprint(model)
        run = train4.Run(model, Tok(), config, strength=0.8)
        hashes.add(run.init_hash())
        run.channel = run.channel_model()
        summary, raw = run.score(few, adapter=True)
        base, _ = run.score(few, adapter=False)
        assert summary == base  # a new adapter is the base model
        whole = tmp_path / f"{config}-whole"
        cut = tmp_path / f"{config}-cut"
        whole.mkdir(), cut.mkdir()
        kw = dict(accum=2, lr=1e-2, eval_every=3, ckpt_every=2)
        start = [p.detach().clone() for p in run.adapters.parameters()]
        done = train4.train(run, few, few, whole, steps=3, **kw)
        want = [p.detach().clone() for p in run.adapters.parameters()]
        assert done["finished"] and (whole / "adapters_best.pt").exists() and (whole / "adapters_final.pt").exists()
        assert any(not torch.equal(a, b) for a, b in zip(start, want))
        with torch.no_grad():
            for p, v in zip(run.adapters.parameters(), start):
                p.copy_(v)
        stopped = train4.train(run, few, few, cut, steps=3, minutes=1e-9, **kw)
        assert not stopped["finished"] and stopped["steps_done"] == 1
        with torch.no_grad():
            for p in run.adapters.parameters():
                p.zero_()
        train4.train(run, few, few, cut, steps=3, **kw)
        assert all(torch.allclose(a, b.detach(), atol=1e-6) for a, b in zip(want, run.adapters.parameters()))
        results[config] = (whole / "train_log.jsonl").read_text()
        run.channel.close()
        run.adapters.remove()
        assert train4.fingerprint(model) == before
    assert len(hashes) == 1
    assert all('"retention"' in x and '"echo"' in x and '"interference"' in x for x in results.values())


def test_saving_memory_gives_the_same_gradients():
    got = []
    for save in (False, True):
        model = tiny()
        run = train4.Run(model, Tok(), "D", strength=0.8, save_memory=save)
        randomise(run.adapters)
        run.channel = run.channel_model()
        total, _ = run.loss(items(("unrelated_multi",))[0])
        total.backward()
        got.append([p.grad.clone() for p in run.adapters.parameters() if p.grad is not None])
        run.channel.close()
        run.adapters.remove()
    assert len(got[0]) == len(got[1]) > 0
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*got))


def test_live_generation_closed_channels_equals_working_alone():
    model = tiny()
    data = train4.Data(Tok())
    rows = [r for r in scenarios.read("test") if len(r["senders"]) >= 2][:2]
    engine = live.LiveEngine(Bundle(model), "C", strength=0.8, personas=2)
    try:
        group = [eval4.hands_of(data, r) for r in rows]
        alone = [{"hands": x["hands"][-1:], "hidden": False} for x in group]
        engine.channels(False, False)
        shut, _ = engine.generate(group, lead=4, new=8)
        solo, _ = engine.generate(alone, lead=0, new=8)
        engine.channels(True, True)
        open_, _ = engine.generate(group, lead=4, new=8)
        assert [x["reply_ids"] for x in shut] == [x["reply_ids"] for x in solo]
        assert [x["sender_ids"] for x in open_] != [[], []]
        assert all(len(w) >= 4 for x in open_ for w in x["sender_ids"])
        assert not engine.hidden and not engine.s.live_hands()
    finally:
        engine.close()


def test_evaluation_fills_every_measure_and_saves_raw_replies():
    model = tiny()
    data = train4.Data(Tok())
    rows = scenarios.read("test", 18)
    adapters = Adapters(model, four.LOBES, first=0)
    engine = live.LiveEngine(Bundle(model), "B", adapters=adapters, strength=0.8, personas=2)
    try:
        raw, timing = eval4.evaluate(engine, data, rows, new=6)
    finally:
        engine.close()
    adapters.remove()
    assert sorted(x["id"] for x in raw) == sorted(r["id"] for r in rows) and timing["ms_per_step_by_rows"]
    eval4.language_loss(Bundle(model), data, {r["id"]: r for r in rows}, raw)
    summary = eval4.summarise(raw)
    for name in eval4.REPORT:
        assert summary[name]["n"] > 0, name
    assert summary["language"]["base_model_loss"] > 0 and "copied_runs_per_reply" in summary["cognitive_independence"]
    assert set(eval4.conditions("A")) == {"open", "closed", "untrained_open"}
    assert {"attention_only", "activation_only"} <= set(eval4.conditions("D"))


def test_scoring_reads_the_final_answer():
    row = {"receiver": {"name": "big", "prompt": "Case Atlas. The budget is 40."}, "target": "x", "answer": "17",
           "stale_answer": "19"}
    good = eval4.score(row, "ACTION: work it out. a\nFinal answer: 17.", ["the budget of Orchid is seven hundred"])
    assert good["right"] and good["answered"] and good["role_format"] and not good["said_outdated"]
    assert not eval4.score(row, "Final answer: 170", [])["right"]
    assert eval4.score(row, "Final answer: 19", [])["said_outdated"]
    assert not eval4.score(row, "the answer is 17", [])["right"]
    echo = eval4.score(row, "budget of Orchid is seven hundred\nFinal answer: 17",
                       ["the budget of Orchid is seven hundred"])
    assert echo["copied_runs"] >= 3 and not echo["role_format"]
    assert eval4.says("The Pacific Ocean", "Pacific") and not eval4.says("Londonderry", "London")


def test_model_thoughts_are_kept_only_when_they_hold_what_is_needed():
    hand = {"must": ["14"], "avoid": []}
    assert thoughts.acceptable(hand, "Looking at the notes, the price here is 14 and that is all.")
    assert not thoughts.acceptable(hand, "Looking at the notes, the price here is 140 and that is all.")
    secret = {"must": [], "avoid": ["red", "blue"]}
    assert not thoughts.acceptable(secret, "I tidy the desk and think of the colour red all along.")
    assert thoughts.acceptable(secret, "I tidy the desk and stack the folders by their size now.")
    assert thoughts.clean("One done. Two done. And thr") == " One done. Two done. And thr" or \
        thoughts.clean("This first sentence is long enough. And thr") == " This first sentence is long enough."
