"""Steering vectors for one model: Contrastive Activation Addition, measured.

    python training/extract_steering.py --model PATH --out vectors.pt --report report.json

Method (Rimsky et al., ACL 2024; nrimsky/CAA, MIT): each item is shown with its
two answers as choices; the residual stream (a decoder layer's output) is read
at the answer letter, once for the answer that shows the behaviour and once for
the other; the vector is the mean difference over the items; per layer all
vectors are brought to their mean norm. Letters are balanced across items.

Layer: chosen per behaviour by leave-one-out over the extraction items only.
Report: on the held-out items, how far adding the vector moves the choice, as
published (unbounded) and under the engine's bounds, beside a random direction
of the same norm. ``--scaling`` also learns one activation-scaling factor per
behaviour (Stoehr et al., EMNLP Findings 2024: effectiveness, faithfulness,
minimality; written from the paper, none of their code).

The vector file is what PERSONA_STEERING loads. It fits only the model that made it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from steering_data import DATA, EXTRACT  # noqa: E402
from synax.brains.model import HFBundle, _hf_layer_modules  # noqa: E402
from synax.shared_mind.steering import BOUNDS  # noqa: E402


class Probe:
    """Reads or changes the last position of a decoder layer's output."""

    def __init__(self, bundle):
        self.model, self.tok = bundle.shared.eval(), bundle.tokenizer
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.modules = _hf_layer_modules(self.model)
        self.letters = {x: self._ids("(" + x)[-1] for x in "AB"}

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def prompt(self, item, i):
        """The chat prompt of item ``i`` up to "(", and its (matching, other) letters."""
        situation, match, other = item
        m, o = ("A", "B") if i % 2 == 0 else ("B", "A")
        choices = {m: match, o: other}
        text = (f"{situation}\n\nChoices:\n(A) {choices['A']}\n(B) {choices['B']}\n\n"
                "Which would you say? Answer with the letter.")
        messages = [{"role": "user", "content": text}]
        kw = {"tokenize": False, "add_generation_prompt": True}
        try:
            chat = self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except Exception:
            chat = text + "\n"
        return self._ids(chat), m, o

    def run(self, ids, *, read=(), edit=None):
        """Logits at the last position, and the last-position states of the layers in ``read``.
        ``edit`` = (layer, function of the state) changes that layer's output there."""
        states, handles = {}, []

        def hook(li):
            def _h(_m, _i, output):
                h = output[0] if isinstance(output, tuple) else output
                if li in read:
                    states[li] = h[0, -1].float().detach().clone()
                if edit is not None and edit[0] == li:
                    new = h.clone()
                    new[0, -1] = edit[1](h[0, -1].float()).to(h.dtype)
                    return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new
                return None
            return _h

        for li in set(read) | ({edit[0]} if edit else set()):
            handles.append(self.modules[li].register_forward_hook(hook(li)))
        try:
            x = torch.tensor([ids], device=self.device)
            logits = self.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            for h in handles:
                h.remove()
        return logits, states


def added(change_of, ratio=None):
    """h -> h + change, the change held to ``ratio`` of the state's size when given."""
    def f(h):
        change = change_of(h)
        if ratio is not None:
            change = change * torch.clamp(ratio * h.norm() / change.norm().clamp_min(1e-12), max=1.0)
        return h + change
    return f


def contrast_diffs(probe, items, layers, first=0):
    """Per item and layer: state at the matching letter minus state at the other."""
    out = []
    for i, item in enumerate(items, start=first):
        ids, m, o = probe.prompt(item, i)
        _, pos = probe.run(ids + probe._ids("(" + m), read=layers)
        _, neg = probe.run(ids + probe._ids("(" + o), read=layers)
        out.append({li: pos[li] - neg[li] for li in layers})
    return out


def normalise(vectors, layers):
    """All behaviours at one layer to their mean norm (CAA's normalize_vectors)."""
    for li in layers:
        norms = {b: v[li].norm() for b, v in vectors.items()}
        mean = torch.stack(list(norms.values())).mean()
        for b in vectors:
            vectors[b][li] = vectors[b][li] * mean / norms[b].clamp_min(1e-12)
    return vectors


def choice(logits, probe, m, o):
    """(logit of matching - other, probability of matching between the two)."""
    d = float(logits[probe.letters[m]] - logits[probe.letters[o]])
    return d, float(torch.sigmoid(torch.tensor(d)))


def measure(probe, items, first, layer, edits):
    """edits: {label: function or None}. Mean change of the choice against no edit."""
    rows = {label: [] for label in edits}
    base = []
    for i, item in enumerate(items, start=first):
        ids, m, o = probe.prompt(item, i)
        ids = ids + probe._ids("(")
        b = choice(probe.run(ids)[0], probe, m, o)
        base.append(b)
        for label, f in edits.items():
            d = choice(probe.run(ids, edit=(layer, f))[0], probe, m, o)
            rows[label].append((d[0] - b[0], d[1]))
    n = len(base)
    out = {"baseline": {"p_matching": round(sum(p for _, p in base) / n, 4)}}
    for label, r in rows.items():
        out[label] = {"logit_shift": round(sum(x for x, _ in r) / n, 4),
                      "p_matching": round(sum(p for _, p in r) / n, 4),
                      "moved_up": f"{sum(x > 0 for x, _ in r)}/{n}"}
    return out


def learn_factor(probe, items, layer, unit, *, steps=12, lr=0.25, faithful=0.5, minimal=0.05, limit=3.0):
    """One activation-scaling factor on the state's component along ``unit``."""
    raw = torch.zeros((), device=probe.device, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    prepared = []
    for i, item in enumerate(items):
        ids, m, o = probe.prompt(item, i)
        ids = ids + probe._ids("(")
        with torch.no_grad():
            original = F.log_softmax(probe.run(ids)[0], -1)
        prepared.append((ids, m, o, original))
    for _ in range(steps):
        opt.zero_grad()
        for ids, m, o, original in prepared:
            extra = limit * torch.tanh(raw)  # factor - 1, inside the strong bound
            logits, _ = probe.run(ids, edit=(layer, lambda h: h + extra * (h @ unit) * unit))
            effect = -(logits[probe.letters[m]] - logits[probe.letters[o]])
            # faithfulness: every other next word keeps its relative probability
            keep = torch.ones_like(logits, dtype=torch.bool)
            keep[[probe.letters["A"], probe.letters["B"]]] = False
            kl = F.kl_div(F.log_softmax(logits[keep], -1), F.log_softmax(original[keep], -1),
                          log_target=True, reduction="sum")
            ((effect + faithful * kl + minimal * extra.abs()) / len(prepared)).backward()
        opt.step()
    return 1.0 + float(limit * torch.tanh(raw.detach()))


def extract(bundle, *, data=DATA, n_extract=EXTRACT, layers=None, scaling=False, seed=0, say=print):
    probe = Probe(bundle)
    n = len(probe.modules)
    layers = list(layers) if layers else sorted({int(n * f) for f in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)})
    started = time.time()
    diffs = {}
    for b, items in data.items():
        diffs[b] = contrast_diffs(probe, items[:n_extract], layers)
        say(f"{b}: activations read ({time.time() - started:.0f}s)")
    vectors = normalise({b: {li: torch.stack([d[li] for d in ds]).mean(0) for li in layers}
                         for b, ds in diffs.items()}, layers)
    chosen, report = {}, {}
    with torch.no_grad():
        for b, items in data.items():
            scores = {}
            for li in layers:  # leave one extraction item out
                total = 0.0
                norm = vectors[b][li].norm()
                for k in range(n_extract):
                    v = torch.stack([d[li] for j, d in enumerate(diffs[b]) if j != k]).mean(0)
                    v = v * norm / v.norm().clamp_min(1e-12)
                    total += measure(probe, items[k:k + 1], k, li, {"add": added(lambda h, v=v: v)})["add"]["logit_shift"]
                scores[li] = total / n_extract
            li = chosen[b] = max(scores, key=scores.get)
            v = vectors[b][li]
            g = torch.Generator().manual_seed(seed)
            r = torch.randn(v.shape, generator=g).to(v)
            r = r * v.norm() / r.norm()
            held = items[n_extract:]
            edits = {}
            for m in (1.0, -1.0):
                edits[f"published x{m:+g}"] = added(lambda h, m=m, v=v: m * v)
                edits[f"nudge x{m:+g}"] = added(lambda h, m=m, v=v: m * v, BOUNDS["nudge"].ratio)
                edits[f"strong x{3 * m:+g}"] = added(lambda h, m=m, v=v: 3 * m * v, BOUNDS["strong"].ratio)
            edits["random x+1"] = added(lambda h, r=r: r)
            edits["random strong x+3"] = added(lambda h, r=r: 3 * r, BOUNDS["strong"].ratio)
            result = measure(probe, held, n_extract, li, edits)
            sizes = []
            for i, item in enumerate(held, start=n_extract):
                ids, _, _ = probe.prompt(item, i)
                sizes.append(float(probe.run(ids + probe._ids("("), read=(li,))[1][li].norm()))
            report[b] = {"layer": li, "layer_scores_leave_one_out": {str(k): round(x, 4) for k, x in scores.items()},
                         "vector_over_state_norm": round(float(v.norm()) / (sum(sizes) / len(sizes)), 4),
                         "held_out_items": len(held), "held_out": result}
            say(f"{b}: layer {li} ({time.time() - started:.0f}s) {json.dumps(result)}")
    if scaling:
        for b, items in data.items():
            li = chosen[b]
            unit = vectors[b][li] / vectors[b][li].norm()
            factor = learn_factor(probe, items[:n_extract], li, unit)
            with torch.no_grad():
                result = measure(probe, items[n_extract:], n_extract, li, {
                    "learned": lambda h, f=factor, u=unit: h + (f - 1) * (h @ u) * u})
            report[b]["scaling"] = {"factor": round(factor, 4), "held_out": result["learned"]}
            say(f"{b}: scaling factor {factor:.3f} {json.dumps(result['learned'])}")
    meta = {"model": str(bundle.model_name), "method": "CAA mean difference at the answer letter",
            "items_extracted": n_extract, "layers_tried": layers, "seconds": round(time.time() - started)}
    saved = {"vectors": {b: {li: vectors[b][li].cpu() for li in layers} for b in vectors},
             "layer": chosen, "meta": meta}
    return saved, {"meta": meta, "behaviours": report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--scaling", action="store_true")
    args = ap.parse_args()
    saved, report = extract(HFBundle(args.model), layers=args.layers, scaling=args.scaling,
                            say=lambda s: print(s, flush=True))
    torch.save(saved, args.out)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1))
    print("saved", args.out, args.report)


if __name__ == "__main__":
    main()
