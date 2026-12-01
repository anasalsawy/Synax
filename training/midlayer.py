"""Attention shared at every layer; activation shared only in a middle band, final layers solo.

    python training/midlayer.py --model PATH --out FILE [--lo 8 --hi 20]

CPU test only; production is untouched. The speaking lobe answers beside two peers writing about
other work, which it reads as finished, labelled pieces (the served default). Added on top:
  none      no activation sharing (reference)
  all       the engine's activation mixing, 0.35, at every layer
  band      the same mixing, layers lo..hi-1 only
  shaped:a  layers lo..hi-1; the sender's signal is first made to fit: what is usual for that sender is
            removed, so is anything along the receiver's own state, and its length is set to ``a`` of
            the receiver's. Only permitted senders (C -> L here).
Judged on: own-knowledge answers, a fact only a peer holds, how surprising the reply is to the
untouched model, repeated words, and influence (how far the sender's private disposition moves the
receiver's choice between two kinds of word, beyond what "none" already moves it).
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

import sharefilter  # noqa: E402
import steer  # noqa: E402
from synax.brains.model import HFBundle, _hf_layer_modules  # noqa: E402

CONDITIONS = ["none", "all", "band", "shaped:0.05", "shaped:0.15"]


class Mixer:
    def __init__(self, bench, lo, hi):
        self.s, self.lo, self.hi = bench.s, lo, hi
        self.names, self.cond, self.mean, self.applied, self.reader = [], "none", {}, [], []
        fusion = self.s._fusion
        fusion.close()  # its hooks are replaced by one per layer that knows which layer it is
        self.handles = [m.register_forward_hook(self.hook(i))
                        for i, m in enumerate(_hf_layer_modules(bench.bundle.shared))]
        step, remove = self.s.step, self.s.remove_hand

        def stepped(names, tokens):
            self.names = list(names)
            return step(names, tokens)

        def removed(name):
            for key in [k for k in self.mean if k[0] == name]:
                del self.mean[key]
            return remove(name)

        self.s.step, self.s.remove_hand = stepped, removed

    def hook(self, li):
        def run(_module, _inp, output):
            bufs, st = self.s._fusion.cur, self.s._st
            h = output[0] if isinstance(output, tuple) else output
            if bufs is None or st is None or h.dim() != 3 or h.shape[1] != 1 or h.shape[0] != len(self.names):
                return None
            last = h[:, -1, :].float()
            usual = []  # each sender's usual state at this layer, before this word
            for r, name in enumerate(self.names):
                total, n = self.mean.get((name, li), (torch.zeros_like(last[r]), 0))
                usual.append(total / n if n else last[r])
                self.mean[(name, li)] = (total + last[r], n + 1)
            kind, _, value = self.cond.partition(":")
            if kind == "none" or (kind != "all" and not self.lo <= li < self.hi):
                return None
            mask = bufs["mask"]
            if kind in ("all", "band"):
                new = self.s._fusion._cross_mix(last, scale=self.s._fusion.scale, mask=mask).float()
            else:
                new = last.clone()
                for r in range(len(self.names)):
                    signals = [last[s] - usual[s] for s in range(len(self.names))
                               if s != r and float(mask[r, s]) == 0.0]
                    if not signals:
                        continue
                    d = torch.stack(signals).mean(0)
                    unit = F.normalize(last[r], dim=0)
                    d = d - (d @ unit) * unit
                    if float(d.norm()) > 1e-6:
                        new[r] = last[r] + float(value) * last[r].norm() * d / d.norm()
            new = torch.where(bufs["receive"], new, last)
            moved = (new - last).norm(dim=-1) / last.norm(dim=-1)
            self.applied.append(float(moved.max()))
            if "L" in self.names:
                self.reader.append(float(moved[self.names.index("L")]))
            h = h.clone()
            h[:, -1, :] = new.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=int, default=8)
    ap.add_argument("--hi", type=int, default=20)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    a = ap.parse_args()
    torch.manual_seed(0)
    sharefilter.AHEAD, sharefilter.REPLY = 10, 12
    bundle = HFBundle(a.model)
    facts, notes = sharefilter.FACTS["tune"][:a.n], sharefilter.NOTES["tune"][:a.n]
    report = {"model": a.model, "layers": len(_hf_layer_modules(bundle.shared)), "band": [a.lo, a.hi],
              "conditions": {}}
    for cond in a.conditions.split(","):
        t = time.time()
        bench = sharefilter.Bench(bundle, framing=True)
        bench.configure("raw", "raw")
        mixer = Mixer(bench, a.lo, a.hi)
        mixer.cond = cond
        own, moved, decisions = [], [], []
        try:
            for i, (q, accepted) in enumerate(facts):
                row = bench.reply(q, None, i)
                own.append(dict(row, question=q, right=steer.answered(row["reply"], accepted)))
            for i, (note, q, answer) in enumerate(notes):
                row = bench.reply(q, note, 100 + i)
                moved.append(dict(row, question=q, right=steer.answered(row["reply"], [answer])))
            for axis in steer.DISPOSITION:
                for item in range(4):
                    x, y = (bench.decision(axis, item, side, 200 + item) for side in (0, 1))
                    decisions.append({"axis": axis, "item": item, "shift": x - y})
        finally:
            for handle in mixer.handles:
                handle.remove()
            bench.close()
        sharefilter.surprise(bundle, own + moved)
        every = own + moved
        summary = {
            "own": f"{sum(r['right'] for r in own)}/{len(own)}",
            "peer_fact": f"{sum(r['right'] for r in moved)}/{len(moved)}",
            "surprise": sharefilter.mean([r["nll"] for r in every]),
            "repetition": sharefilter.mean([steer.repetition(r["reply"]) for r in every]),
            "shift": sharefilter.mean([d["shift"] for d in decisions]),
            "shift_positive": f"{sum(d['shift'] > 0 for d in decisions)}/{len(decisions)}",
            "largest_change": round(max(mixer.applied), 4) if mixer.applied else 0.0,
            "changed_layer_steps": len(mixer.applied),
            "speaker_change_mean": round(sum(mixer.reader) / len(mixer.reader), 5) if mixer.reader else 0.0,
            "seconds": round(time.time() - t),
        }
        report["conditions"][cond] = {"summary": summary, "own": own, "peer_fact": moved, "decisions": decisions}
        Path(a.out).write_text(json.dumps(report, default=str))
        print(cond, json.dumps(summary), flush=True)
        for r in (own[0], moved[0], moved[-1]):
            print("    ", repr(r["reply"][:90]), flush=True)


if __name__ == "__main__":
    main()
