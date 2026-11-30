"""Calibrate the automatic detectors (shared_mind/detectors) on one model, and put
them -- with steering vectors measured on the same model -- into its unified file.

    python training/calibrate_detectors.py --model PATH --out unified.pt
        [--unified trained.pt] [--steering vectors.pt] [--report report.json]

One direction per kind: the mean (length-normalised) state of the words of
sentences of that kind minus that of all other training sentences, at one layer.
A hand fires when the mean projection of its last ``window`` words passes the
threshold. Layer and threshold are chosen on the training sentences only, scored
by directions fitted without them (four folds); the report is measured on
sentences neither saw. Sentences are in unified_data.py.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import steer  # noqa: E402
import unified_data as data  # noqa: E402
from synax.brains.model import HFBundle, _hf_layer_modules  # noqa: E402
from synax.shared_mind.unified import Unified  # noqa: E402

WINDOW = 6
FOLDS = 4
FALSE_ALARM = 0.05  # of training sentences that are not of the kind


def layer_choices(n: int) -> list[int]:
    return sorted({min(n - 1, max(0, round(n * f) - 1)) for f in (0.35, 0.5, 0.65, 0.8, 0.9)})


@torch.no_grad()
def states(bundle, texts: list[str], layers: list[int]) -> list[torch.Tensor]:
    """For each text: [layers, words, hidden] unit states of its own words, read
    as a hand would write them after a prompt."""
    model, tok = bundle.shared.eval(), bundle.tokenizer
    modules = _hf_layer_modules(model)
    device = next(model.parameters()).device
    prefix = tok(steer.chat(steer.ROLE["B"], "Say what you notice."), add_special_tokens=False)["input_ids"]
    seen: dict[int, torch.Tensor] = {}
    handles = [modules[li].register_forward_hook(
        lambda _m, _i, out, li=li: seen.__setitem__(li, (out[0] if isinstance(out, tuple) else out)[0]))
        for li in layers]
    base = getattr(model.model, "language_model", model.model)
    found = []
    try:
        for text in texts:
            words = tok(" " + text, add_special_tokens=False)["input_ids"]
            base(input_ids=torch.tensor([prefix + words], device=device), use_cache=False)
            found.append(torch.stack([F.normalize(seen[li][len(prefix):].float(), dim=-1).cpu() for li in layers]))
    finally:
        for h in handles:
            h.remove()
    return found


def peaks(sentences: list[torch.Tensor], k: int, direction: torch.Tensor, window: int) -> torch.Tensor:
    """The highest windowed score in each sentence: it fires if this passes the threshold."""
    out = []
    for s in sentences:
        x = s[k] @ direction
        w = min(window, len(x))
        out.append(x.unfold(0, w, 1).mean(-1).max())
    return torch.stack(out)


def fit(sentences: list[torch.Tensor], is_kind: list[bool], k: int) -> torch.Tensor:
    mean = lambda want: torch.stack([s[k].mean(0) for s, y in zip(sentences, is_kind) if y == want]).mean(0)
    return F.normalize(mean(True) - mean(False), dim=0)


def threshold_at(negatives: torch.Tensor, rate: float) -> float:
    ordered = negatives.sort(descending=True).values
    allowed = int(rate * len(ordered))
    return float(ordered[min(allowed, len(ordered) - 1)])


def calibrate(bundle, *, sentences=None, neutral=None, held: int = data.HELD, window: int = WINDOW,
              rate: float = FALSE_ALARM, layers: list[int] | None = None, running=None) -> tuple[dict, dict]:
    """-> (the Detectors spec, a report)."""
    sentences = data.SENTENCES if sentences is None else sentences
    neutral = data.NEUTRAL_SENTENCES if neutral is None else neutral
    held_neutral = max(1, round(len(neutral) * held / len(next(iter(sentences.values())))))
    train = [(kind, s) for kind, group in sentences.items() for s in group[:-held]]
    train += [("neutral", s) for s in neutral[:-held_neutral]]
    test = [(kind, s) for kind, group in sentences.items() for s in group[-held:]]
    test += [("neutral", s) for s in neutral[-held_neutral:]]
    model_layers = len(_hf_layer_modules(bundle.shared))
    layers = layer_choices(model_layers) if layers is None else layers
    train_states = states(bundle, [s for _, s in train], layers)
    test_states = states(bundle, [s for _, s in test], layers)
    fold = [i % FOLDS for i in range(len(train))]

    tried = {}
    for k, layer in enumerate(layers):
        found = {}
        for kind in sentences:
            is_kind = [x == kind for x, _ in train]
            scores = torch.zeros(len(train))
            for f in range(FOLDS):
                inside = [i for i in range(len(train)) if fold[i] != f]
                out = [i for i in range(len(train)) if fold[i] == f]
                d = fit([train_states[i] for i in inside], [is_kind[i] for i in inside], k)
                scores[out] = peaks([train_states[i] for i in out], k, d, window)
            mask = torch.tensor(is_kind)
            t = threshold_at(scores[~mask], rate)
            found[kind] = {"threshold": t, "recall": float((scores[mask] > t).float().mean())}
        tried[layer] = found
    best = max(layers, key=lambda li: sum(v["recall"] for v in tried[li].values()))
    k = layers.index(best)

    spec = {"layer": best, "window": window, "kinds": {}, "meta": {}}
    report = {"layer": best, "window": window, "layers_tried": {
        str(li): {kind: round(v["recall"], 3) for kind, v in tried[li].items()} for li in layers}, "kinds": {}}
    # ordinary running text that has nothing to report: how often does each fire on it?
    running = [t for t in data.FILL] if running is None else running
    running_states = states(bundle, running, [best])
    for kind in sentences:
        d = fit(train_states, [x == kind for x, _ in train], k)
        t = tried[best][kind]["threshold"]
        spec["kinds"][kind] = {"direction": d, "threshold": t}
        scores = peaks(test_states, k, d, window)
        mask = torch.tensor([x == kind for x, _ in test])
        windows = torch.cat([(s[0] @ d).unfold(0, min(window, s.shape[1]), 1).mean(-1) for s in running_states])
        report["kinds"][kind] = {
            "threshold": round(t, 4),
            "train_recall_out_of_fold": round(tried[best][kind]["recall"], 3),
            "held_out_recall": f"{int((scores[mask] > t).sum())}/{int(mask.sum())}",
            "held_out_false_alarms": f"{int((scores[~mask] > t).sum())}/{int((~mask).sum())}",
            "running_text_windows_firing": f"{int((windows > t).sum())}/{len(windows)}"}
    spec["meta"] = {"report": json.dumps(report["kinds"]), "false_alarm_target": rate}
    return spec, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="the unified file to write")
    ap.add_argument("--unified", help="a trained unified file to add to (default: untrained)")
    ap.add_argument("--steering", help="steering vectors measured on this model (extract_steering.py)")
    ap.add_argument("--report")
    args = ap.parse_args()
    bundle = HFBundle(args.model)
    unified = Unified.load(args.unified or "init", bundle.shared)
    unified.meta.setdefault("model", args.model)
    unified.detectors, report = calibrate(bundle)
    if args.steering:
        unified.steering = torch.load(args.steering, map_location="cpu", weights_only=True)
    unified.save(args.out)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
