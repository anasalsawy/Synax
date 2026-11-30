"""The unified sharing weights (shared_mind/unified) on the real session, on a
tiny random Qwen3: the gate bounds what peers get at every layer, the bridge
carries bounded changes along permitted activation routes only, and the
fixed-shape (CUDA-graph) path computes the same thing.

What this does not show: that trained weights make a lobe understand anything.
"""
import threading
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from synax.brains.hogwild_session import HogwildSession
from synax.shared_mind.sharing_policy import can_inject, lobe_of
from synax.shared_mind.unified import Bridge, Gate, Unified, gated_softmax

VOCAB = 97
MIND = (1, "*")
LANE = (1, "R1")
HANDS = {"m.L": MIND, "m.dim1": MIND, "m.C": MIND, "a.big": LANE, "a.r1": LANE}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(7)
    cfg = transformers.Qwen3Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=4096, attn_implementation="eager")
    return transformers.Qwen3ForCausalLM(cfg).eval()


def ids(seed, n=6):
    return torch.randint(0, VOCAB, (1, n), generator=torch.Generator().manual_seed(seed))


def weights(model, *, initial=0.3, ceiling=0.35, limit=0.1, speaking=False):
    u = Unified.for_model(model, initial=initial, ceiling=ceiling, limit=limit)
    if speaking:  # a bridge that has learned something: random receive matrices
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for layer in u.bridge.layers:
                layer.receive.copy_(torch.randn(layer.receive.shape, generator=g))
    return u


def session(model, unified):
    hf = SimpleNamespace(shared=model, forward_lock=threading.Lock(), device=torch.device("cpu"))
    return HogwildSession(hf, max_hands=8, common_cap=64, hand_cap=96, n_personas=2,
                          persona_common_cap=192, n_lanes=2, lane_cap=192, unified=unified, signals=False
                          if unified is None else None)


def scores(model, unified, names, changed=None, *, steps=3, static=False, direct=None):
    """Scripted words in one shared step each time; {hand: next-word scores}."""
    s = session(model, unified)
    try:
        st = s._ensure_started()
        if static:
            st.enable_static(torch.device("cpu"), torch.float32)
        for n in names:
            s.claim_hands([n], HANDS[n])
        seeds = {n: 100 * (list(HANDS).index(n) + 1) + (50000 if n == changed else 0) for n in names}
        for n in names:
            s.prefill(n, ids(seeds[n]))
            s.set_prompt_len(n, 2)
        feed = {n: ids(seeds[n] + 1, steps) for n in names}
        out = {n: [] for n in names}
        for t in range(steps):
            if direct and t == 1:
                s.direct(*direct)
            cur = torch.cat([feed[n][:, t:t + 1] for n in names])
            if static:
                hands = [s._name_to_hand[n] for n in names]
                st.mode = "static"
                s._fusion.prepare(hands, names)
                st.static_plan(hands)
                with torch.no_grad():
                    step = model(input_ids=cur, use_cache=False).logits[:, -1]
                if s.signals is not None:
                    s.signals.after_step(hands)
                s._fusion.publish(hands, names)
                s._fusion.cur = None
                st.mode = "hands"
                for h in hands:
                    st.length[f"hand{h}"] += 1
            else:
                step = s.step(list(names), cur)
            for row, n in enumerate(names):
                out[n].append(step[row].clone())
        return {n: torch.stack(v) for n, v in out.items()}
    finally:
        s.shutdown()


def same(a, b):
    return all(torch.allclose(a[n], b[n], atol=1e-5) for n in a)


# ------------------------------------------------------------------ the pieces
def test_gated_softmax_bounds_the_peers_share_and_only_that():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 7, generator=g) * 3
    logits[0, 5] = float("-inf")
    theirs = torch.zeros(3, 7, dtype=torch.bool)
    theirs[:2, 4:] = True  # the third row has no peer
    plain = torch.softmax(logits, -1)
    loose = gated_softmax(logits, theirs, torch.ones(3, 1))
    assert torch.allclose(loose, plain, atol=1e-6)
    tight = gated_softmax(logits, theirs, torch.full((3, 1), 0.05))
    share = (tight * theirs).sum(-1)
    assert torch.all(share <= 0.05 + 1e-6)
    assert torch.allclose(tight.sum(-1), torch.ones(3))
    assert torch.allclose(tight[2], plain[2])
    # own words keep their proportions
    assert torch.allclose(tight[0, 0] / tight[0, 1], plain[0, 0] / plain[0, 1])


def test_gated_softmax_has_finite_gradients_with_missing_peers():
    logits = torch.randn(2, 6, requires_grad=True)
    mask = torch.zeros(2, 6)
    mask[1, 3:] = float("-inf")  # peer columns exist, none readable for this row
    theirs = torch.tensor([[False] * 3 + [True] * 3] * 2)
    limit = torch.full((2, 1), 0.3, requires_grad=True)
    (gated_softmax(logits + mask, theirs, limit) * torch.arange(6.0)).sum().backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(limit.grad).all()


def test_gate_starts_at_its_initial_share_and_a_signal_opens_it_to_the_ceiling():
    gate = Gate(4, 16, initial=0.3, ceiling=0.35)
    state = torch.randn(2, 16)
    lobe = torch.tensor([0, 1])
    assert torch.allclose(gate.limit(1, state, lobe, torch.tensor([False, False])), torch.full((2,), 0.3))
    assert torch.allclose(gate.limit(1, state, lobe, torch.tensor([True, False])), torch.tensor([0.35, 0.3]))
    with pytest.raises(ValueError):
        Gate(4, 16, initial=0.5, ceiling=0.35)


def test_untrained_bridge_is_silent_and_a_trained_one_is_bounded():
    torch.manual_seed(0)
    bridge = Bridge(2, 32, rank=4, limit=0.1)
    r, s = torch.randn(3, 32), torch.randn(4, 32)
    allowed = torch.ones(3, 4, dtype=torch.bool)
    allowed[2] = False
    lobes = torch.tensor([0, 1, 2]), torch.tensor([3, 0, 1, 2])
    assert torch.equal(bridge(0, r, s, allowed, *lobes), r)
    with torch.no_grad():
        bridge.layers[0].receive.copy_(torch.randn_like(bridge.layers[0].receive) * 100)
    out = bridge(0, r, s, allowed, *lobes)
    change = (out - r).norm(dim=-1)
    assert torch.all(change <= 0.1 * r.norm(dim=-1) + 1e-5) and change[:2].min() > 0
    assert torch.equal(out[2], r[2])  # no permitted sender, no change
    # a sender that is not allowed has no effect
    only = allowed.clone()
    only[:, 3] = False
    s2 = s.clone()
    s2[3] += 5
    assert torch.equal(bridge(0, r, s, only, *lobes), bridge(0, r, s2, only, *lobes))


def test_weights_save_load_and_refuse_another_model(model, tmp_path):
    u = weights(model, speaking=True)
    u.meta["note"] = "x"
    u.save(tmp_path / "u.pt")
    back = Unified.load(tmp_path / "u.pt", model)
    assert back.meta == {"note": "x"}
    assert all(torch.equal(a, b) for a, b in zip(u.state_dict().values(), back.state_dict().values()))
    wrong = Unified(3, 32)
    with pytest.raises(ValueError):
        Unified.load(wrong, model)


# ------------------------------------------------------------------ the engine
def test_a_gate_that_never_binds_is_plain_shared_attention(model, monkeypatch):
    monkeypatch.setenv("PERSONA_FUSION", "0")
    names = ["m.L", "m.dim1", "a.big"]
    plain = scores(model, None, names)
    assert same(plain, scores(model, weights(model, initial=1.0, ceiling=1.0), names))
    assert not same(plain, scores(model, weights(model, initial=0.02, ceiling=0.35), names))


def test_a_closed_gate_keeps_a_hand_to_itself(model):
    shut = lambda: weights(model, initial=0.0, ceiling=0.35)
    a = scores(model, shut(), ["m.L", "m.C"])
    b = scores(model, shut(), ["m.L", "m.C"], "m.L")
    assert torch.allclose(a["m.C"], b["m.C"], atol=2e-3)
    open_ = scores(model, weights(model), ["m.L", "m.C"]), scores(model, weights(model), ["m.L", "m.C"], "m.L")
    assert (open_[0]["m.C"] - open_[1]["m.C"]).abs().max() > 10 * (a["m.C"] - b["m.C"]).abs().max()


def test_a_directed_signal_widens_the_targets_gate(model):
    names = ["m.C", "m.L"]
    u = lambda: weights(model, initial=0.01, ceiling=0.35)
    calm = scores(model, u(), names)
    marked = scores(model, u(), names, direct=("m.C", "m.L", "m.C", 2, 4, "contradiction"))
    assert torch.equal(calm["m.C"][:1], marked["m.C"][:1])
    assert not torch.allclose(calm["m.L"][1:], marked["m.L"][1:], atol=1e-4)


@pytest.mark.parametrize("sender", list(HANDS))
def test_the_bridge_follows_the_activation_routes(model, monkeypatch, sender):
    """Attention closed (gate 0, no history): only the bridge can carry a change."""
    from synax.shared_mind import attention
    monkeypatch.setattr(attention, "can_attend", lambda *_: False)
    monkeypatch.setattr(attention.SharedAttention, "history_regions_visible", lambda *_: [])
    for receiver in HANDS:
        if receiver == sender:
            continue
        names = [sender, receiver]
        a = scores(model, weights(model, speaking=True), names)[receiver]
        b = scores(model, weights(model, speaking=True), names, sender)[receiver]
        allowed = can_inject(HANDS[sender], lobe_of(sender), HANDS[receiver], lobe_of(receiver))
        assert (not torch.equal(a, b)) == allowed, f"{sender} -> {receiver}"


@pytest.mark.parametrize("direct", [None, ("m.C", "m.L", "m.C", 2, 4, "requirement")], ids=["calm", "signal"])
def test_the_fixed_shape_path_computes_the_same(model, direct):
    names = list(HANDS)
    eager = scores(model, weights(model, speaking=True), names, direct=direct)
    static = scores(model, weights(model, speaking=True), names, direct=direct, static=True)
    assert same(eager, static)
    assert not same(eager, scores(model, weights(model), names, direct=direct))


def test_shutdown_leaves_the_model_as_it_was(model):
    x = ids(1, 5)
    with torch.no_grad():
        before = model(input_ids=x, use_cache=False).logits
    scores(model, weights(model, speaking=True), ["m.L", "m.C"])
    with torch.no_grad():
        assert torch.equal(before, model(input_ids=x, use_cache=False).logits)
    assert not any(m._forward_hooks for m in model.model.layers)


def test_a_reader_and_the_gate_cannot_both_be_named(model):
    hf = SimpleNamespace(shared=model, forward_lock=threading.Lock(), device=torch.device("cpu"))
    with pytest.raises(ValueError):
        HogwildSession(hf, unified="init", peer_reader="x.pt")


@pytest.mark.parametrize("sender,second,lead,directive", [
    ("C", None, 3, None), ("L", "C", 2, None), ("r1", None, 0, None), ("C", None, 3, (0, 1, 0, 0, 2, "contradiction")),
])
def test_training_forward_is_the_engines_forward(model, sender, second, lead, directive):
    """What the training code differentiates is what the session computes."""
    from channel_forward import ChannelModel, Episode, Row
    first = Row(sender, [10, 11, 12, 13], list(range(20, 28)))
    senders = [first] + ([Row(second, [14, 15], list(range(50, 58)))] if second else [])
    receiver = Row("B" if sender == "L" else "L", [30, 31, 32], [40, 41, 42, 43])
    rows = senders + [receiver]
    u = weights(model, speaking=True)
    t = lambda xs: torch.tensor([xs])

    s = session(model, u)
    try:
        s.claim_hands([r.name for r in rows], (1, "*"))
        for r in rows:
            s.set_prompt_len(r.name, len(r.prompt))
        for r in senders:
            s.prefill(r.name, t(r.prompt))
        k = 0
        for _ in range(lead):
            s.step([r.name for r in senders], torch.tensor([[r.output[k]] for r in senders]))
            k += 1

        def issue():
            if directive:
                issuer, target, source, a, z, kind = directive
                p = len(rows[source].prompt)
                s.direct(rows[issuer].name, rows[target].name, rows[source].name, p + a, p + z, kind)

        if lead:  # the training plan issues a signal as soon as its words exist: before the target reads
            issue()
        live = [s.prefill(receiver.name, t(receiver.prompt))[0]]
        for j in range(len(receiver.output) - 1):
            ids_ = [[r.output[k]] for r in senders] + [[receiver.output[j]]]
            live.append(s.step([r.name for r in rows], torch.tensor(ids_))[-1])
            k += 1
        live = torch.stack(live)
    finally:
        s.shutdown()

    channel = ChannelModel(model, n_hands=4, cap=64, unified=u)
    try:
        with torch.no_grad():
            plan = channel.plan_for(Episode([], rows, lead), directives=(directive,) if directive else ())
            mine = channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:])
    finally:
        channel.close()
    assert torch.allclose(mine, live, atol=1e-4), (mine - live).abs().max()


def test_training_reaches_every_learned_part(model):
    from channel_forward import ChannelModel, Episode, Row
    u = weights(model, speaking=True)
    channel = ChannelModel(model, n_hands=4, cap=64, unified=u, save_memory=True)
    try:
        # two senders: with one, the receiver's query has nothing to choose between
        rows = [Row("C", [10, 11, 12], list(range(20, 26))), Row("L", [14, 15], list(range(50, 56))),
                Row("B", [30, 31, 32], [40, 41, 42, 43])]
        u.requires_grad_(True)
        plan = channel.plan_for(Episode([], rows, 2))
        channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:]).log_softmax(-1)[:, 5].sum().backward()
        got = {n: float(p.grad.abs().sum()) if p.grad is not None else None for n, p in u.named_parameters()}
    finally:
        channel.close()
    assert all(v is None or v == v and v != float("inf") for v in got.values())
    for part in ("gate.w", "gate.b", "export", "query", "receive", "gate_state", "gate_message", "gate_bias"):
        assert any(v for n, v in got.items() if part in n), part


# ------------------------------------------------------------------ automatic detection
def detecting(model, *, thresholds, window=2, layer=3):
    """Weights whose detectors fire on every span (-inf) or never (+inf)."""
    u = weights(model)
    g = torch.Generator().manual_seed(5)
    u.detectors = {"layer": layer, "window": window, "kinds": {
        k: {"direction": torch.nn.functional.normalize(torch.randn(32, generator=g), dim=0), "threshold": t}
        for k, t in thresholds.items()}}
    return u


def run_detecting(model, u, names, steps=6, **opts):
    s = session(model, u)
    try:
        s.claim_hands(names, MIND)
        for n in names:
            s.prefill(n, ids(len(n) + 3))
            s.set_prompt_len(n, 6)
        for key, value in opts.items():
            setattr(s.detectors, key, value)
        for t in range(steps):
            s.step(names, torch.cat([ids(1000 + t + i, 1) for i in range(len(names))]))
        return s.detectors.log, list(s.signals.open.values()) + list(s.signals.closed), s
    finally:
        s.shutdown()


def test_a_detection_marks_the_writers_own_words_for_permitted_hands_only(model):
    u = detecting(model, thresholds={"contradiction": float("-inf")})
    log, marks, _ = run_detecting(model, u, ["m.L", "m.dim1", "m.C"])
    assert log and marks
    pairs = {(d.source, d.target) for d in marks}
    # L may direct B only; B may direct L and B; C may direct both; nobody directs C
    assert pairs <= {("m.L", "m.dim1"), ("m.dim1", "m.L"), ("m.C", "m.L"), ("m.C", "m.dim1")}
    assert {a for a, _ in pairs} == {"m.L", "m.dim1", "m.C"}
    assert all(d.issuer == d.source and d.start >= 6 and d.end - d.start <= 2 for d in marks)


def test_quiet_detectors_mark_nothing(model):
    u = detecting(model, thresholds={k: float("inf") for k in ("discovery", "contradiction", "requirement")})
    log, marks, _ = run_detecting(model, u, ["m.L", "m.dim1", "m.C"])
    assert not log and not marks


def test_automatic_marks_leave_room_and_are_released_once_looked_at(model):
    u = detecting(model, thresholds={k: float("-inf") for k in ("discovery", "contradiction", "requirement")})
    s = session(model, u)
    try:
        s.claim_hands(["m.L", "m.dim1", "m.C"], MIND)
        for n in ("m.L", "m.dim1", "m.C"):
            s.prefill(n, ids(len(n) + 3))
            s.set_prompt_len(n, 6)
        s.signals.attended_mass = 0.0  # anything counts as looked at
        s.detectors.hold, s.detectors.cooldown = 2, 0
        most = 0
        for t in range(12):
            s.step(["m.L", "m.dim1", "m.C"], torch.cat([ids(1000 + t + i, 1) for i in range(3)]))
            most = max(most, len(s.detectors.mine))
        half = s._st.n_pins // 2
        assert 0 < most <= half
        assert any("looked at and held" in e for d in s.signals.closed for e in d.events)
        assert len(s.signals.free_pins) + len(s.signals.open) == s._st.n_pins
    finally:
        s.shutdown()


def test_detectors_for_unknown_kinds_are_refused(model):
    u = detecting(model, thresholds={"gossip": 0.0})
    with pytest.raises(ValueError):
        session(model, u)._ensure_started()


# ------------------------------------------------------------------ the fused kernel
FUSED = """
import sys, torch
sys.path.insert(0, {tests!r})
import test_unified as t
from synax.shared_mind import segattn
from synax.shared_mind.signals import Signals
assert segattn.self_check(torch.device("cpu")) < 1e-4
import transformers
torch.manual_seed(7)
cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
    attn_implementation="eager")
model = transformers.Qwen3ForCausalLM(cfg).eval()
seen = []
plain = Signals.after_step
def keep(self, hands):
    if self.obs is not None:
        seen.append(self.obs.clone())
    plain(self, hands)
Signals.after_step = keep
names = list(t.HANDS)
mark = ("m.C", "m.L", "m.C", 2, 4, "requirement")
out = {{}}
for mode in ("0", "force"):
    import os
    os.environ["PERSONA_SEGATTN"] = mode
    seen.clear()
    got = t.scores(model, t.weights(model, speaking=True), names, direct=mark, static=True, steps=4)
    out[mode] = (got, torch.stack(seen))
(a, cover_a), (b, cover_b) = out["0"], out["force"]
worst = max(float((a[n] - b[n]).abs().max()) for n in a)
print("scores", worst, "coverage", float((cover_a - cover_b).abs().max()), float(cover_a.max()))
assert worst < 1e-4 and torch.allclose(cover_a, cover_b, atol=1e-5) and cover_a.max() > 0
"""


def test_the_segment_kernel_does_the_gate_marks_and_coverage_like_the_dense_path():
    """Runs the Triton kernel in Triton's own CPU interpreter, in a process of
    its own (the interpreter is chosen at import). Skipped without it."""
    import os
    import subprocess
    probe = subprocess.run(
        [sys.executable, "-c", "import torch\nfrom synax.shared_mind.segattn import self_check\n"
         "self_check(torch.device('cpu'))"],
        env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True, timeout=600)
    if probe.returncode and "differs from the dense" not in probe.stderr:
        pytest.skip("no working Triton interpreter here: " + probe.stderr.strip().splitlines()[-1][:200])
    code = FUSED.format(tests=str(Path(__file__).resolve().parent))
    run = subprocess.run([sys.executable, "-c", code], env={**os.environ, "TRITON_INTERPRET": "1"},
                         capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]


# ------------------------------------------------------------------ compute once, skip what cannot matter
def test_each_sender_exports_once_a_layer_and_only_short_offers_are_published(model, monkeypatch):
    u = weights(model, speaking=True)
    s = session(model, u)
    try:
        names = ["m.L", "m.dim1", "m.C"]
        s.claim_hands(names, MIND)
        for n in names:
            s.prefill(n, ids(len(n) + 3))
            s.set_prompt_len(n, 2)
        calls = []
        real = u.bridge.export
        monkeypatch.setattr(u.bridge, "export", lambda li, x, lobes: calls.append((li, len(x))) or real(li, x, lobes))
        s.step(names, torch.cat([ids(700 + i, 1) for i in range(3)]))
        assert sorted(calls) == [(li, 3) for li in range(len(u.bridge.layers))]  # once, not once per receiver
        assert {tuple(v.shape) for v in s._fusion.published.values()} == {(len(u.bridge.layers), u.bridge.rank)}
    finally:
        s.shutdown()


def test_layers_that_cannot_speak_are_not_hooked_and_a_lone_hand_integrates_nothing(model, monkeypatch):
    silent = session(model, weights(model))
    try:
        silent._ensure_started()
        assert silent._fusion.layers == () and silent._fusion.handles == []
    finally:
        silent.shutdown()
    u = weights(model, speaking=True)
    with torch.no_grad():
        u.bridge.layers[2].receive.zero_()
    s = session(model, u)
    try:
        s.claim_hands(["m.L"], MIND)
        s.prefill("m.L", ids(9))
        s.set_prompt_len("m.L", 2)
        assert 2 not in s._fusion.layers and len(s._fusion.handles) == len(u.bridge.layers) - 1
        monkeypatch.setattr(u.bridge, "integrate", lambda *a: (_ for _ in ()).throw(AssertionError("integrated")))
        s.step(["m.L"], ids(800, 1))
        assert "m.L" in s._fusion.published  # still offers what it has to whoever comes
    finally:
        s.shutdown()


def test_a_hand_reads_an_outside_senders_latest_offer_without_waiting(model):
    """L steps alone, then B steps alone: B's scores depend on what L last published."""
    def run(change: bool):
        u = weights(model, speaking=True, initial=0.0, ceiling=0.01)
        s = session(model, u)
        try:
            names = ["m.L", "m.dim1"]
            s.claim_hands(names, MIND)
            for i, n in enumerate(names):
                s.prefill(n, ids(40 + i))
                s.set_prompt_len(n, 6)
            s.step(["m.L"], ids(900, 1))
            if change:
                s._fusion.published["m.L"] = -s._fusion.published["m.L"]
            return s.step(["m.dim1"], ids(901, 1))
        finally:
            s.shutdown()
    assert torch.equal(run(False), run(False))
    assert not torch.equal(run(False), run(True))
