"""Learning spec section 12: weights are owned per lobe. One persona's role adapter changes only that persona's hands
of that lobe (and what their permitted activation routes carry); every other persona's and lobe's hands, and the
frozen base weights, are bit-identical. Proved on the real attention engine (tiny random Qwen3, CPU)."""
import pytest

torch = pytest.importorskip("torch")

import test_neural_routes as nr
from test_neural_routes import model  # noqa: F401  (the tiny random Qwen3 fixture)
from synax.brains.hogwild_session import HogwildSession
from synax.shared_mind.sharing_policy import lobe_of


def adapter(model, seed):
    g = torch.Generator().manual_seed(seed)
    cfg = model.config
    st = {}
    for li, layer in enumerate(model.model.layers):
        for j, name in enumerate(("q_proj", "v_proj")):
            lin = getattr(layer.self_attn, name)
            st[str(li * 2 + j)] = (torch.randn(4, lin.in_features, generator=g) * 0.5,
                                   torch.randn(lin.out_features, 4, generator=g) * 0.5)
    return st, {"rank": 4, "alpha": 8.0}


def run(model, names, installs=(), steps=3, together=True):
    s = nr.session(model)
    try:
        attn = s._ensure_started()
        for persona, lobe, seed in installs:
            attn.set_lora(persona, lobe, *adapter(model, seed))
        for n in names:
            s.claim_hands([n], nr.HANDS[n][0])
        for n in names:
            s.prefill(n, nr.ids(nr.seed_of(n, None)))
        feed = {n: nr.ids(nr.seed_of(n, None) + 1, steps) for n in names}
        out = {n: [] for n in names}
        for t in range(steps):
            for group in ([names] if together else [[n] for n in names]):
                step = s.step(list(group), torch.cat([feed[n][:, t:t + 1] for n in group]))
                for row, n in enumerate(group):
                    out[n].append(step[row].clone())
        return {n: torch.stack(v) for n, v in out.items()}
    finally:
        s.shutdown()


NAMES = ["a.big", "m.L", "m.B", "x.dim1", "x.L"]


def changed(base, got):
    return {n for n in base if not torch.equal(base[n], got[n])}


def test_an_adapter_reaches_only_its_persona_and_its_lobe(model, monkeypatch):
    nr.close_attention(monkeypatch)             # one channel at a time: activation routes only
    base = run(model, NAMES)
    assert changed(base, run(model, NAMES, [(1, "R", 11)])) == {"a.big"}              # persona 1's R, nobody else
    got2 = changed(base, run(model, NAMES, [(2, "L", 12)]))                           # persona 2's L (+ its B, L->B)
    assert "x.L" in got2 and got2 <= {"x.L", "x.dim1"}, got2
    # persona 1's L adapter changes m.L, and what L may legitimately steer (B); never R or the other persona
    got = changed(base, run(model, NAMES, [(1, "L", 13)]))
    assert "m.L" in got and got <= {"m.L", "m.B"}, got


def test_two_personas_hold_different_adapters_for_the_same_role_at_once(model, monkeypatch):
    nr.close_attention(monkeypatch)
    names = ["m.L", "x.L"]
    both = run(model, names, [(1, "L", 21), (2, "L", 22)])
    only1 = run(model, names, [(1, "L", 21)])
    only2 = run(model, names, [(2, "L", 22)])
    assert torch.equal(both["m.L"], only1["m.L"]) and torch.equal(both["x.L"], only2["x.L"])
    assert not torch.equal(both["m.L"], run(model, names)["m.L"])


def test_one_step_equals_one_after_another_with_adapters(model, monkeypatch):
    nr.close_attention(monkeypatch)
    inst = [(1, "R", 31), (1, "L", 32), (2, "L", 33)]
    a = run(model, NAMES, inst, together=True)
    b = run(model, NAMES, inst, together=False)
    for n in ("a.big", "m.L", "x.L"):   # hands nothing here steers: order within a step cannot matter to them
        assert torch.allclose(a[n], b[n], atol=1e-4), n


def test_clearing_an_adapter_restores_the_baseline_exactly_and_base_weights_never_move(model):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    base = run(model, NAMES)
    s = nr.session(model)
    try:
        attn = s._ensure_started()
        attn.set_lora(1, "R", *adapter(model, 41))
        attn.set_lora(1, "R", None)
        for n in NAMES:
            s.claim_hands([n], nr.HANDS[n][0])
            s.prefill(n, nr.ids(nr.seed_of(n, None)))
        out = s.step(NAMES, torch.cat([nr.ids(nr.seed_of(n, None) + 1, 1) for n in NAMES]))
        assert torch.equal(out[0], base["a.big"][0])
    finally:
        s.shutdown()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
