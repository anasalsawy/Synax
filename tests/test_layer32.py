"""The one-layer experiment (training/layer32.py): one or several senders, one push, held to the live engine."""
import itertools
import re

import pytest
from test_steering import H, Bundle, torch

import layer32
import steer

RECEIVER = 12  # rows: four personas of three senders, then four receivers
ROWS3 = [(p, k) for p in range(4) for k in range(3)] + [(p, None) for p in range(4)]


def states(seed=0):
    torch.manual_seed(seed)
    return torch.randn(16, 1, H) * torch.tensor([1.0] * 12 + [3.0] * 4)[:, None, None]


def mask_for(open_senders):
    def mask():
        m = torch.full((16, 16), float("-inf"))
        m.fill_diagonal_(0)
        for p in range(4):
            for k in open_senders:
                m[12 + p, 3 * p + k] = 0
        return m
    return mask


def push(arm, senders, receiver, open_senders, beta=0.1, rest=None):
    inj = steer.Injector()
    rest = rest or [torch.zeros(H)] * 3
    inj.start(arm, beta, senders, receiver, rest, mask_for(open_senders))
    inj.rows = ROWS3
    h = states()
    return inj(None, None, h), h, inj


@pytest.mark.parametrize("arm", ["conventional", "differential", "random_plain"])
def test_three_senders_push_no_harder_than_one(arm):
    out, h, inj = push(arm, ["L", "B", "C"], "dim0", (0, 1, 2))
    moved = out[12:, 0] - h[12:, 0]
    torch.testing.assert_close(moved.norm(dim=-1) / h[12:, 0].norm(dim=-1), torch.full((4,), 0.1))
    assert torch.equal(out[:12], h[:12]) and len(inj.pushed) == 4


def test_several_senders_are_weighted_as_the_engine_weighs_them():
    rest = [torch.full((H,), x) for x in (0.1, -0.2, 0.3)]
    for arm in ("conventional", "differential"):
        out, h, _ = push(arm, ["L", "B", "C"], "dim0", (0, 1, 2), rest=rest)
        weights = steer.sender_weights(h[:, 0], mask_for((0, 1, 2))())
        for p in range(4):
            own, theirs = h[12 + p, 0], h[3 * p:3 * p + 3, 0]
            w = weights[12 + p, 3 * p:3 * p + 3]
            want = w @ theirs - w.sum() * own if arm == "conventional" else w @ (theirs - torch.stack(rest))
            got = out[12 + p, 0] - own
            torch.testing.assert_close(torch.nn.functional.cosine_similarity(got, want, dim=0), torch.tensor(1.0))


@pytest.mark.parametrize("arm", ["conventional", "differential"])
def test_a_sender_without_a_route_contributes_nothing(arm):
    # only C may steer big: what L and B think must not change the push
    out, h, _ = push(arm, ["L", "B", "C"], "big", (2,))
    changed = h.clone()
    changed[[3 * p + k for p in range(4) for k in (0, 1)]] += 5.0
    inj = steer.Injector()
    inj.start(arm, 0.1, ["L", "B", "C"], "big", [torch.zeros(H)] * 3, mask_for((2,)))
    inj.rows = ROWS3
    torch.testing.assert_close(inj(None, None, changed)[12:], out[12:])
    assert push(arm, ["L", "B", "L"], "big", ())[0] is None


@pytest.fixture(scope="module")
def run():
    r = layer32.Run(Bundle(), layer=5)
    r.tok.decode = lambda ids: " ".join(map(str, ids))
    for name in ("L", "B", "C", "big", "big2", "r2"):
        r.bench.rest_state(name, words=4)
    yield r
    r.bench.close()


def go(run, arm, beta, senders=("L", "B", "C"), receiver="dim0"):
    prompts = [[[5 + p + 4 * k, 7, 9, 11 + p] for k in range(len(senders))] for p in range(4)]
    return run.bench.run((arm, beta, True), list(senders), receiver, prompts, [[20, 21, 22]] * 4,
                         [[30, 31, 32]] * 4, ahead=3, generate=3)


def test_one_hook_on_the_chosen_layer_and_no_other_activation_path(run, monkeypatch):
    seen = []
    real = steer.Injector.__call__

    def spy(self, module, inp, output):
        seen.append([len(m._forward_hooks) for m in run.bench.modules])
        return real(self, module, inp, output)
    monkeypatch.setattr(steer.Injector, "__call__", spy)
    go(run, "differential", 0.1)
    assert run.bench.layer == 5 and seen and all(x == [0, 0, 0, 0, 0, 1, 0, 0] for x in seen)


@pytest.mark.parametrize("arm", ["conventional", "differential", "random_plain"])
def test_multi_sender_push_runs_on_every_receiver_word_and_zero_is_attention_alone(run, arm):
    reference = go(run, "attention", 0.0)
    torch.testing.assert_close(go(run, arm, 0.0)["logps"], reference["logps"], atol=5e-6, rtol=0)
    got = go(run, arm, 0.3)
    # three forced words and two generated words fed back, for each of four receivers; never the prompt
    assert got["injections"] == 4 * 5
    torch.testing.assert_close(got["logps"][:, 0], reference["logps"][:, 0], atol=5e-6, rtol=0)
    assert not torch.allclose(got["logps"], reference["logps"], atol=1e-4)
    # senders are never pushed: they write the same words until they can read a pushed receiver word
    # (attention is open both ways, so what a push does to a receiver is visible to its peers afterwards)
    assert len(got["sender"]) == 12
    assert [w[:5] for w in got["sender"]] == [w[:5] for w in reference["sender"]]


def test_engine_routes_stay_closed_with_several_senders(run):
    reference = go(run, "attention", 0.0, senders=("L", "B"), receiver="big")
    got = go(run, "conventional", 0.3, senders=("L", "B"), receiver="big")
    assert got["injections"] == 0
    torch.testing.assert_close(got["logps"], reference["logps"], atol=5e-6, rtol=0)


def test_every_planned_route_is_open():
    for setup, routes in layer32.SETUPS.items():
        for senders, receiver in routes:
            assert all(steer.can_inject((1, "*"), steer.lobe_of(s), (1, "*"), steer.lobe_of(receiver))
                       for s in senders), (setup, senders, receiver)
            assert len(senders) == 1 if setup == "single" else len(senders) > 1
            assert all(s in layer32.ASPECTS and s != receiver for s in senders)
    assert (("C",), "L") == layer32.SETUPS["single"][0]  # C -> L, one sender, in the first set
    assert not any(receiver == "L" for _, receiver in layer32.SETUPS["multi"])
    for other in ("L", "B", "big", "r1"):  # L takes activation from C and from nobody else
        assert not steer.can_inject((1, "*"), steer.lobe_of(other), (1, "*"), steer.lobe_of("L"))


def test_c_to_l_pushes_with_one_sender(run):
    got = go(run, "conventional", 0.3, senders=("C",), receiver="L")
    assert got["injections"] == 4 * 5
    assert not torch.allclose(got["logps"], go(run, "attention", 0.0, senders=("C",), receiver="L")["logps"],
                              atol=1e-4)


def prompts_for(senders):
    return [[[5 + p + 4 * k, 7, 9, 11 + p] for k in range(len(senders))] for p in range(4)]


def replay(run, state, arm, beta, forced, attention=True):
    seen, left = [], list(forced)

    def policy(logps):
        seen.append(logps)
        return [left.pop(0)] * 4 if left else None
    got = run.bench.answer(state, (arm, beta, attention), [[30, 31, 32]] * 4, policy, seed=3)
    return torch.stack(seen, 1), got


@pytest.mark.parametrize("arm", ["conventional", "differential", "random_plain"])
def test_reusing_the_sender_phase_equals_running_it_fresh(run, arm):
    senders, forced = ["L", "B", "C"], [20, 21, 22, 23]

    def fresh(arm, beta):
        return run.bench.run((arm, beta, True), senders, "dim0", prompts_for(senders), [[30, 31, 32]] * 4,
                             [forced] * 4, ahead=3, seed=3)
    state = run.bench.prepare(senders, "dim0", prompts_for(senders), ahead=3)
    try:
        # other conditions first, one of them writing more words: nothing of them may remain
        replay(run, state, "attention", 0.0, forced + [24, 25, 26])
        replay(run, state, "conventional", 0.3, forced)
        logps, got = replay(run, state, arm, 0.3, forced)
        base_logps, _ = replay(run, state, "attention", 0.0, forced)
    finally:
        run.bench.release(state)
    for mine, theirs, ref in ((logps, got, fresh(arm, 0.3)), (base_logps, None, fresh("attention", 0.0))):
        torch.testing.assert_close(mine, ref["logps"], atol=5e-6, rtol=0)
        if theirs:
            assert theirs["sender"] == ref["sender"] and theirs["injections"] == ref["injections"]
            assert theirs["pushed"] == pytest.approx(ref["pushed"], abs=1e-6)


def test_a_prepared_phase_refuses_the_other_attention_setting(run):
    state = run.bench.prepare(["C"], "L", prompts_for(["C"]), ahead=2)
    try:
        with pytest.raises(ValueError):
            replay(run, state, "off", 0.0, [20], attention=False)
    finally:
        run.bench.release(state)
    assert not run.e.s.live_hands()


def test_clean_scoring_is_the_untouched_model_alone(run):
    prompt, text = [30, 31, 32], [20, 21, 22, 23]
    got = run.bench.clean_nll([prompt] * 2, [text, []])
    alone = run.bench.run(("off", 0.0, False), ["C"], "dim0", prompts_for(["C"]), [prompt] * 4, [text] * 4, ahead=0)
    want = -alone["logps"][0, :len(text)].gather(1, torch.tensor(text)[:, None]).mean()
    assert got[0] == pytest.approx(float(want), abs=1e-5) and got[1] is None
    assert not run.e.s.live_hands()


def logits_for(words, vocab=64):
    t = torch.zeros(4, vocab)
    t[torch.arange(4), torch.tensor(words)] = 1
    return t


def test_working_then_lead_then_answer_row_by_row():
    end, lead = 0, [50, 51]
    policy = layer32.Working([end], lead, work=3, answer=2)
    # row 0 stops itself at once, row 1 after one word, rows 2 and 3 use all three words
    script = [[end, 7, 7, 7], [9, end, 8, 8], [9, 9, 9, 9], [9, 9, 9, 9], [9, end, 9, 9],
              [9, 9, 9, 9], [9, 9, 9, 9], [9, 9, 9, 9], [9, 9, 9, 9]]
    fed = []
    for words in script:
        out = policy(logits_for(words))
        if out is None:
            break
        fed.append(out)
    columns = list(zip(*fed))
    assert [r["work"] for r in policy.rows] == [[], [7], [7, 8, 9], [7, 8, 9]]
    assert columns[0][:2] == (50, 51) and columns[1][:3] == (7, 50, 51) and columns[2][:5] == (7, 8, 9, 50, 51)
    assert [r["answer"] for r in policy.rows] == [[9, 9], [9], [9, 9], [9, 9]]
    assert [r["done"] for r in policy.rows] == [3, 4, 6, 6]
    assert policy.turns == 6 == len(fed)


def test_no_working_goes_straight_to_the_answer():
    policy = layer32.Working([0], [50], work=0, answer=1)
    assert policy(logits_for([7] * 4)) == [50] * 4
    assert policy(logits_for([8] * 4)) is None and [r["answer"] for r in policy.rows] == [[8]] * 4


def brute(question, answer, kind):
    """Solves a question again from its words alone."""
    n = [int(x) for x in re.findall(r"\d+", question)]
    if question.startswith("Pens"):
        a, b, x, y, paid = n
        assert int(answer) == paid - a * x - b * y > 0
    elif question.startswith("In a shop"):
        price = {g: int(v) for g, v in re.findall(r"(\w+) cost (\d+) each", question)}
        basket = re.search(r"Sara buys (.*?), gets (\d+) off the total and pays (\d+)", question)
        total = sum(int(c) * price[g] for c, g in re.findall(r"(\d+) (\w+)", basket[1]))
        back = int(basket[3]) - (total - int(basket[2]))
        assert back > 0
        returned = re.search(r"returns (\d+) (\w+)", question)
        assert int(answer) == back + (int(returned[1]) * price[returned[2]] if returned else 0)
    elif question.startswith("Today"):
        day = layer32.DAYS.index(re.search(r"Today is (\w+)", question)[1])
        steps = re.findall(r"(?:(\d+) weeks and )?(\d+) days (from now|before|after)", question)
        for weeks, days, way in steps:
            for _ in range(7 * int(weeks or 0) + int(days)):
                day = (day + (-1 if way == "before" else 1)) % 7
        assert steps and layer32.DAYS[day] == answer
    elif question.startswith("A tank"):
        level = n[0]
        leak = re.search(r"leaks (\d+) litres", question)
        steps = re.findall(r"(fills|drains) at (\d+) litres a minute for (\d+) minutes", question)
        for way, rate, minutes in steps:
            for _ in range(int(minutes)):
                level += (int(rate) if way == "fills" else -int(rate)) - (int(leak[1]) if leak else 0)
                assert level > 0
        assert int(answer) == level and len(steps) in (2, 3, 5)
    elif question.startswith("A train"):
        at = re.search(r"leaves at (\d\d):(\d\d)", question)
        minutes = int(at[1]) * 60 + int(at[2])
        legs = re.findall(r"(\d+) hours (\d+) minutes", question)
        minutes += sum(int(h) * 60 + int(m) for h, m in legs)
        wait = re.search(r"waits (\d+) minutes at each of (\d+) stops", question)
        minutes += int(wait[1]) * int(wait[2])
        behind = re.search(r"is (\d+) hours behind", question)
        for _ in range(int(behind[1]) if behind else 0):
            minutes -= 60
        assert legs and answer == f"{(minutes % 1440) // 60:02d}:{minutes % 60:02d}"
    elif question.startswith("How many whole"):
        lo, hi = n[:2]
        divisors, one = n[2:], "exactly one" in question
        count = 0
        for x in range(lo, hi + 1):
            hits = len([d for d in divisors if (x // d) * d == x])
            count += hits == 1 if one else hits >= 1
        assert int(answer) == count and len(divisors) in (2, 3)
    else:
        pairs = re.findall(r"(\w+) is taller than (\w+)", question)
        pairs += [(b, a) for a, b in re.findall(r"(\w+) is shorter than (\w+)", question)]
        people = {x for pair in pairs for x in pair}
        order, left = [], set(people)
        while left:  # someone nobody left is taller than; there must be exactly one each time
            top = [x for x in left if not any(b == x and a in left for a, b in pairs)]
            assert len(top) == 1
            order.append(top[0])
            left.remove(top[0])
        rank = {"second": 2, "third": 3, "fourth": 4, "fifth": 5}[re.search(r"the (\w+) tallest", question)[1]]
        assert order[rank - 1] == answer and len(people) in (4, 5, 7)


@pytest.mark.parametrize("tier", [1, 2, 3])
def test_reasoning_answers_check_out_independently(tier):
    for seed, n in ((7, 96), (11, 64)):
        items = layer32.reasoning_items(n, seed, tier)
        assert len(items) == n == len({q for q, _, _ in items})
        for question, answer, kind in items:
            brute(question, answer, kind)
            assert layer32.first_answer(f" {answer}.<|im_end|>", answer, kind)


def test_reasoning_scorer():
    assert layer32.first_answer("1,204.<|im_end|>", "1204", "number")
    assert not layer32.first_answer("17 and then 42", "42", "number")
    assert layer32.first_answer("It arrives at 9:05.", "09:05", "time")
    assert layer32.first_answer("**Friday**", "Friday", "day") and not layer32.first_answer("<|im_end|>Ben", "Ben", "name")
    assert layer32.present("27", "so 27.", "number") and not layer32.present("27", "127 or 27.5", "number")
    assert layer32.present("09:05", "at 9:05", "time") and not layer32.present("09:05", "at 19:05", "time")
    assert layer32.present("Ben", "maybe ben", "name") and not layer32.present("Ben", "Benny", "name")


def test_the_difficulty_is_the_first_level_below_the_ceiling():
    assert layer32.choose_tier({1: 0.7}) == 1
    assert layer32.choose_tier({1: 0.95, 2: 0.6}) == 2
    assert layer32.choose_tier({1: 0.95, 2: 0.85, 3: 0.8}) == 3
    assert layer32.choose_tier({1: 1.0, 2: 1.0, 3: 0.95}) is None
    assert layer32.choose_tier({1: 0.94, 2: 0.06}) == 2 and layer32.choose_tier({1: 0.81, 2: 0.06}) == 1


def fake_rows(arm_right, att_right, random_right, **language):
    rows = []
    for setup in layer32.SETUPS:
        for cond, right in (("off", att_right), ("attention", att_right), ("raw 0.05", arm_right),
                            ("random 0.05", random_right)):
            base = {"setup": setup, "cond": cond, "pushed": 0.0, "senders": "none" if cond == "off" else "relevant"}
            mine = dict(nll=1.0, repetition=0.1, copied=0, adopted=False, stated=False, domain=0, words=9)
            if cond == "raw 0.05":
                mine.update(language)
            rows.append({**base, "kind": "reasoning", "keys": list(range(40)), "right": right, "route": "C->L",
                         **{k: [v] * 40 for k, v in mine.items()}})
            if not cond.startswith("random"):
                rows.append({**base, "kind": "facts", "keys": list(range(8)), "right": [True] * 8})
    return rows


def test_success_needs_a_gain_and_everything_else_intact():
    weak, strong = [i < 20 for i in range(40)], [i < 34 for i in range(40)]

    def judged(*a, **k):
        return layer32.verdicts(layer32.summarise(fake_rows(*a, **k)))
    good = judged(strong, weak, weak)
    assert all(good[f"{s}: raw 0.05"]["success"] for s in ("single", "multi", "pooled"))
    assert not judged(weak, weak, weak)["pooled: raw 0.05"]["success"]
    assert not judged(strong, weak, strong)["pooled: raw 0.05"]["success"]
    for bad in ({"copied": 2}, {"adopted": True}, {"nll": 1.5}, {"repetition": 0.4}):
        assert not judged(strong, weak, weak, **bad)["pooled: raw 0.05"]["success"], bad
    ceiling = [i < 39 for i in range(40)]
    assert judged([True] * 40, ceiling, ceiling)["pooled: raw 0.05"]["checks"]["below_ceiling"] is False
    rows = [r for r in fake_rows(strong, weak, weak) if r["cond"] != "random 0.05"]
    got = layer32.verdicts(layer32.summarise(rows))["multi: raw 0.05"]
    assert not got["success"] and got["unmeasured"] == ["beats_random_push"]


def test_the_plan_and_the_conditions():
    assert layer32.plan_units(5) == [("set", 0), ("facts", 0), ("set", 1), ("set", 2), ("facts", 1), ("set", 3),
                                     ("set", 4), ("facts", 2)]
    assert ("single", "unrelated") in layer32.set_groups(0) and ("multi", "unrelated") not in layer32.set_groups(1)
    for b in range(2):
        assert {("single", "relevant"), ("multi", "relevant"), ("single", "none"), ("multi", "none")} \
            <= set(layer32.set_groups(b))
    names = [layer32.name_of(c) for c in layer32.conditions("reasoning", "relevant", (0.05, 0.1))]
    assert names == ["attention", "raw 0.05", "difference 0.05", "raw 0.1", "difference 0.1", "random 0.05", "random 0.1"]
    assert [c for c, _ in layer32.conditions("facts", "relevant", (0.05,))] == ["attention", "raw", "difference"]
    assert [layer32.name_of(c) for c in layer32.conditions("reasoning", "unrelated", (0.05, 0.1))] \
        == ["attention", "raw 0.1", "difference 0.1"]


def test_whole_groups_on_the_live_engine(run, monkeypatch):
    monkeypatch.setattr(run, "work", 5)
    monkeypatch.setattr(run, "ahead", 3)
    rows = run.group("reasoning", "single", "relevant", 0, 2, betas=(0.1,))
    assert [r["cond"] for r in rows] == ["attention", "raw 0.1", "difference 0.1", "random 0.1"]
    assert rows[0]["route"] == "C->L" and rows[0]["injections"] == 0 and all(r["injections"] > 0 for r in rows[1:])
    assert all(len(r[f]) == 4 for r in rows for f in ("right", "copied", "adopted", "stated", "nll", "words"))
    off = run.group("reasoning", "multi", "none", 0, 2)
    assert [r["cond"] for r in off] == ["off"] and off[0]["injections"] == 0 and off[0]["route"] == "none->dim0"
    assert off[0]["keys"] == rows[0]["keys"]
    facts = run.group("facts", "multi", "relevant", 1, 2, betas=(0.1,))
    assert [r["cond"] for r in facts] == ["attention", "raw 0.1", "difference 0.1"] and "work" not in facts[0]
    assert all(r["injections"] > 0 for r in facts[1:])  # the push reaches the answer even with no working
    other = run.group("reasoning", "multi", "unrelated", 0, 2, betas=(0.1,))
    assert len(other) == 3 and other[0]["route"] == "L+B+C->dim0"
    again = run.group("reasoning", "single", "relevant", 0, 2, betas=(0.1,))
    assert [(r["final"], r["work"]) for r in again] == [(r["final"], r["work"]) for r in rows]
    trial = run.group("calibrate", "multi", "relevant", 0, 3)
    assert len(trial) == 1 and not set(run.trial[3]) & set(run.items[3])
    assert not run.e.s.live_hands()


def test_relevant_senders_get_their_own_side_of_the_problem(run):
    seen = []
    ids = run.e.ids
    run.e.ids = lambda text: (seen.append(text), ids(text))[1]
    try:
        run.sender_prompts(("L", "B", "C"), "relevant", ["Q0?", "Q1?", "Q2?", "Q3?"], 0)
        relevant, seen[:] = list(seen), []
        run.sender_prompts(("L", "B", "C"), "unrelated", ["Q0?", "Q1?", "Q2?", "Q3?"], 0)
    finally:
        run.e.ids = ids
    for i, text in enumerate(relevant):
        p, k = divmod(i, 3)
        assert f"Problem: Q{p}?" in text and layer32.ASPECTS["LBC"[k]] in text
        assert not re.search(r"\b(send|tell|pass|share|receiver|other lobe)", text, re.I)  # nobody is addressed
    assert not any("Problem:" in text for text in seen)


def test_a_run_repeats_exactly_whatever_ran_before_it(run):
    first = go(run, "attention", 0.0)
    go(run, "attention", 0.0, senders=("C",), receiver="big")  # hands come and go in another shape
    go(run, "off", 0.0)
    torch.testing.assert_close(go(run, "attention", 0.0)["logps"], first["logps"], atol=5e-6, rtol=0)
