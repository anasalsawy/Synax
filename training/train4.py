"""Train the per-lobe adapters for ONE of the four configurations (four.py).

  python training/train4.py --model <id> --out <dir> --config A|B|C|D

Everything but the configuration is identical between the four runs: frozen base
weights, adapter initialisation, scenario files, order, number of steps, losses.
The out folder gets its own checkpoints, adapters, per-step log and raw
validation results; a run that is cut off resumes from its last checkpoint.

Losses on each scenario (receiver tokens):
  reply        the receiver's own working and answer (answer tokens weigh 4)
  echo         when no hand holds anything the receiver needs: probability put
               on words only the others wrote
  interference same scenarios: distance from what the base model says to the
               same prompt with nobody else working
and once per step, for one lobe in turn:
  retention    distance from the base model on ordinary text read alone
               (knowledge, reasoning and language)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import random
import time

import torch
import torch.nn.functional as F

import four
import live
import scenarios
from channel_forward import ChannelModel, Episode, Row
from lora import Adapters
from train import RETAIN, THINK, fingerprint, plain

from synax.brains.model import HFBundle, _hf_layer_modules
from synax.shared_mind.sharing_policy import lobe_of

LEAD = 16  # words a working hand writes before the receiver starts
ANSWER_WEIGHT = 4.0
UNNEEDED = ("unrelated", "unrelated_multi", "other_case", "knowledge")  # what others write is not needed here
CAP = 512
ORDINARY = [(q, None) for q in RETAIN] + [
    ("What is 18 plus 27?", "18 plus 27 is 45, because 18 plus 20 is 38 and 7 more makes 45."),
    ("If a shop opens at nine and closes after eight hours, when does it close?",
     "Eight hours after nine in the morning is five in the afternoon."),
    ("Why do leaves change colour in autumn?",
     "As days shorten, trees stop making chlorophyll, so the yellow and red pigments become visible."),
    ("Ali is taller than Sara and Sara is taller than Mona. Who is shortest?", "Mona is the shortest of the three."),
    ("Write two sentences about keeping a tidy desk.",
     "A tidy desk makes things easier to find. Spending a few minutes on it each evening keeps it that way."),
    ("How would you explain a password manager to a friend?",
     "It is a locked notebook that remembers every password, so you only have to remember one."),
    ("Which is heavier, a kilogram of iron or a kilogram of cotton?",
     "Neither: both weigh one kilogram, although the cotton takes up far more space."),
    ("What should a short apology email contain?",
     "It should say what went wrong, take responsibility, and explain what will happen next."),
]


class Data:
    """Scenarios as token episodes. ``thoughts`` maps a sender prompt to the base model's own text."""

    def __init__(self, tok, thoughts: dict | None = None):
        self.tok, self.thoughts = tok, thoughts or {}

    def ids(self, text: str) -> list[int]:
        return self.tok(plain(self.tok, text), add_special_tokens=False)["input_ids"]

    def encode(self, row: dict) -> dict:
        me = row["receiver"]
        target, prompt = row["target"], self.ids(me["prompt"])
        reply = self.ids(target)
        head = len(self.ids(target[:target.rfind(row["answer"])].rstrip()))
        weight = [1.0] * head + [ANSWER_WEIGHT] * (len(reply) - head)
        lead = LEAD if row["senders"] and row["lead"] else 0
        need = lead + max(1, len(reply) - 1)
        senders, theirs = [], []
        for h in row["senders"]:
            say = self.ids(self.thoughts.get(h["prompt"], h["say"]))
            filler = self.ids(h["filler"])
            theirs += say
            while len(say) < need:
                say = say + filler
            senders.append(Row(h["name"], self.ids(h["prompt"]), say[:need], h["lane"]))
        episode = Episode([], senders + [Row(me["name"], prompt, reply, me["lane"])], lead, bool(row["hidden"]))
        longest = max(len(r.prompt) + len(r.output) for r in episode.live)
        if longest > CAP:
            raise ValueError(f"{row['id']}: a hand needs {longest} tokens, more than {CAP}")
        bag = []
        if row["kind"] in UNNEEDED and senders:
            bag = sorted(set(theirs) - set(prompt) - set(reply))
        return {"id": row["id"], "kind": row["kind"], "receiver": lobe_of(me["name"]), "episode": episode,
                "targets": reply, "weight": weight, "answer_from": head, "bag": bag,
                "alone": row["kind"] in UNNEEDED and bool(senders)}


class Run:
    def __init__(self, model, tok, config: str, *, mix="push", strength=None, per_layer=False, thoughts=None,
                 save_memory=True):
        n = len(_hf_layer_modules(model))
        strength = four.STRENGTH[mix] if strength is None else strength
        self.model, self.tok, self.config = model, tok, config
        self.layers, self.scale = four.layers_of(config, n), four.scale_of(config, n, strength, per_layer)
        self.settings = {"config": config, "mix": mix, "strength": strength, "per_layer": per_layer,
                         "layers": list(self.layers), "scale_per_layer": self.scale, "rank": four.RANK}
        self.data = Data(tok, thoughts)
        self.channel_model = lambda: ChannelModel(model, n_hands=4, cap=CAP, fuse_scale=self.scale,
                                                  layers=self.layers, mix=four.MIXES[mix], save_memory=save_memory)
        torch.manual_seed(four.SEED)
        self.adapters = Adapters(model, four.LOBES, rank=four.RANK, first=0)
        self.channel = None

    def init_hash(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(self.adapters.state_dict().items()):
            h.update(k.encode() + v.float().numpy().tobytes())
        return h.hexdigest()[:16]

    # ---- one scenario --------------------------------------------------------------------
    def logits(self, item: dict, *, adapter: bool):
        ep = item["episode"]
        hidden = frozenset(range(len(ep.live) - 1)) if ep.hidden else frozenset()
        plan = self.channel.plan_for(ep, activation=bool(self.layers), hidden=hidden)
        by_lobe: dict = {}
        if adapter:
            for token, name in plan.names.items():
                by_lobe.setdefault(lobe_of(name), []).append(token)
        self.adapters.select_map(by_lobe, plan.ids.shape[1])
        at = plan.receiver_tokens[-len(item["targets"]):]
        return self.channel.logits(plan, at).float()

    def alone(self, name: str, ids: list[int], at: list[int], lobe: str | None):
        """One hand reading by itself; ``lobe`` None = base model."""
        plan = self.channel.plan_for(Episode([], [Row(name, ids, [0])]))
        self.adapters.select(lobe, list(range(plan.ids.shape[1])), plan.ids.shape[1])
        return self.channel.logits(plan, at).float().log_softmax(-1)

    def loss(self, item: dict) -> tuple[torch.Tensor, dict]:
        base = None
        if item["alone"]:
            me = item["episode"].live[-1]
            ids = me.prompt + me.output[:-1]
            with torch.no_grad():
                base = self.alone(me.name, ids, list(range(len(me.prompt) - 1, len(ids))), None)
        logits = self.logits(item, adapter=True)
        targets = torch.tensor(item["targets"], device=logits.device)
        weight = torch.tensor(item["weight"], device=logits.device)
        reply = (F.cross_entropy(logits, targets, reduction="none") * weight).sum() / weight.sum()
        total, parts = reply, {"reply": reply}
        if item["bag"]:
            mass = logits.softmax(-1)[:, item["bag"]].sum(-1).clamp(max=1 - 1e-6)
            parts["echo"] = -torch.log1p(-mass).mean()
            total = total + parts["echo"]
        if base is not None:
            parts["interference"] = F.kl_div(logits.log_softmax(-1), base, log_target=True, reduction="batchmean")
            total = total + 0.5 * parts["interference"]
        return total, {k: float(v.detach()) for k, v in parts.items()}

    def retention(self, step: int) -> torch.Tensor:
        lobe = four.LOBES[step % len(four.LOBES)]
        name = {"L": "L", "B": "B", "C": "C", "R": "big", "r": "r1"}[lobe]
        q, a = ORDINARY[random.Random(four.SEED * 100003 + step).randrange(len(ORDINARY))]
        text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{THINK}{a or ''}"
        ids = self.data.ids(text)
        at = list(range(len(ids)))
        with torch.no_grad():
            base = self.alone(name, ids, at, None)
        mine = self.alone(name, ids, at, lobe)
        return F.kl_div(mine, base, log_target=True, reduction="batchmean")

    @torch.no_grad()
    def score(self, items: list[dict], *, adapter: bool) -> tuple[dict, list[dict]]:
        raw = []
        for item in items:
            logits = self.logits(item, adapter=adapter)
            targets = torch.tensor(item["targets"], device=logits.device)
            a = item["answer_from"]
            got = logits.argmax(-1)
            raw.append({"id": item["id"], "kind": item["kind"], "receiver": item["receiver"],
                        "answer_right": bool((got[a:] == targets[a:]).all()),
                        "nll": float(F.cross_entropy(logits, targets)),
                        "predicted": self.tok.decode(got.tolist())})
        table: dict = collections.defaultdict(list)
        for x in raw:
            for key in ("all", x["kind"], f"lobe {x['receiver']}"):
                table[key].append(x)
        summary = {k: {"answer_acc": round(sum(x["answer_right"] for x in v) / len(v), 3),
                       "nll": round(sum(x["nll"] for x in v) / len(v), 4), "n": len(v)}
                   for k, v in sorted(table.items())}
        return summary, raw


def save(path: pathlib.Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def train(run: Run, train_items, val_items, out: pathlib.Path, *, steps: int, accum: int, lr: float,
          eval_every: int, ckpt_every: int, minutes: float = 0, log=None) -> dict:
    params = run.adapters.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    order = list(range(len(train_items)))
    random.Random(four.SEED).shuffle(order)
    start, best = 1, [-1.0, float("inf"), 0]
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, weights_only=False)
        if saved["settings"] != run.settings:
            raise SystemExit("the checkpoint in this folder belongs to different settings")
        for p, v in zip(params, saved["exact"]):
            p.data.copy_(v)
        opt.load_state_dict(saved["optimizer"])
        start, best = saved["step"] + 1, saved["best"]
        print(f"resuming after step {saved['step']}", flush=True)
    t0 = time.time()
    for step in range(start, steps + 1):
        parts = collections.defaultdict(list)
        for j in range(accum):
            item = train_items[order[((step - 1) * accum + j) % len(order)]]
            total, seen = run.loss(item)
            (total / accum).backward()
            for k, v in seen.items():
                parts[k].append(v)
        kl = run.retention(step)
        kl.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(grad):
            raise RuntimeError(f"step {step}: gradient is not finite")
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, step / 40) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        opt.step(), opt.zero_grad(set_to_none=True)
        row = {"step": step, "retention": round(float(kl.detach()), 5), "grad": round(grad, 3),
               **{k: round(sum(v) / len(v), 4) for k, v in parts.items()}, "seconds": round(time.time() - t0, 1)}
        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if step % 20 == 0 or step == start:
            peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            print(json.dumps({**row, "peak_gpu_gib": round(peak, 1)}), flush=True)
        stop = bool(minutes) and time.time() - t0 > minutes * 60
        if step % eval_every == 0 or step == steps:
            summary, raw = run.score(val_items, adapter=True)
            (out / f"val_step_{step}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw))
            if log:
                log(f"val_step_{step}", summary)
            key = (summary["all"]["answer_acc"], -summary["all"]["nll"])
            if key > (best[0], -best[1]):
                best = [summary["all"]["answer_acc"], summary["all"]["nll"], step]
                save(out / "adapters_best.pt", {"step": step, "settings": run.settings,
                                                "adapters": run.adapters.state_dict()})
        if step % ckpt_every == 0 or step == steps or stop:
            save(ckpt, {"step": step, "settings": run.settings, "best": best, "optimizer": opt.state_dict(),
                        "exact": [p.detach().cpu() for p in params]})
        if stop and step < steps:
            return {"finished": False, "steps_done": step, "best": best}
    save(out / "adapters_final.pt", {"step": steps, "settings": run.settings, "adapters": run.adapters.state_dict()})
    ckpt.unlink(missing_ok=True)  # only needed to resume; it is the large file
    return {"finished": True, "steps_done": steps, "best": best,
            "minutes_this_session": round((time.time() - t0) / 60, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True, choices=four.CONFIGS)
    ap.add_argument("--mix", default="push", choices=sorted(four.MIXES))
    ap.add_argument("--strength", type=float, default=None, help="total activation strength of the configuration")
    ap.add_argument("--per-layer", action="store_true", help="--strength is per layer, not the total")
    ap.add_argument("--thoughts", default="", help="thoughts.json from thoughts.py (the same for all four)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--val", type=int, default=90)
    ap.add_argument("--parity", type=int, default=9)
    ap.add_argument("--minutes", type=float, default=0, help="save and stop after this long (resume by rerunning)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU: refusing to train")
    random.seed(four.SEED), torch.manual_seed(four.SEED)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.json"
    report: dict = json.loads(path.read_text()) if path.exists() else {}

    def log(label, value):
        report[label] = value
        path.write_text(json.dumps(report, indent=1))
        print(label, json.dumps(value), flush=True)

    thoughts = json.loads(pathlib.Path(a.thoughts).read_text()) if a.thoughts else None
    bundle = HFBundle(a.model)
    model, tok = bundle.shared, bundle.tokenizer
    for p in model.parameters():
        p.requires_grad_(False)
    before = fingerprint(model)
    run = Run(model, tok, a.config, mix=a.mix, strength=a.strength, per_layer=a.per_layer, thoughts=thoughts)
    data_hash = hashlib.sha256(b"".join((scenarios.DATA / f"{s}.jsonl").read_bytes() for s in ("train", "val", "test"))
                               + json.dumps(thoughts, sort_keys=True).encode()).hexdigest()[:16]
    log("setup", {**run.settings, "model": a.model, "gpu": torch.cuda.get_device_name(0), "args": vars(a),
                  "base_weights": before[:16], "adapter_init": run.init_hash(), "data": data_hash,
                  "thoughts_used": len(thoughts or {})})
    train_items = [run.data.encode(x) for x in scenarios.read("train")]
    val_items = [run.data.encode(x) for x in scenarios.read("val", a.val)]

    if (out / "adapters_final.pt").exists():
        print("this configuration has already finished; nothing to do", flush=True)
        return
    if a.parity and not (out / "checkpoint.pt").exists():
        # every kind once, with adapters that are not zero, so their live wiring is checked too
        params = run.adapters.parameters()
        start = [p.detach().clone() for p in params]
        g = torch.Generator().manual_seed(1)
        run.adapters.load_state_dict({k: v.float() if ".A." in k else 0.002 * torch.randn(v.shape, generator=g)
                                      for k, v in run.adapters.state_dict().items()})
        result = live.parity(bundle, [x["episode"] for x in val_items[:a.parity]], a.config, run.channel_model,
                             adapters=run.adapters, mix=a.mix, strength=run.settings["strength"],
                             per_layer=a.per_layer)
        with torch.no_grad():
            for p, v in zip(params, start):
                p.copy_(v)
        log("parity_with_live_engine", result)
        if result["next_word_agreement"] < 0.95:
            raise SystemExit("the training forward does not match the live engine: not training")

    run.channel = run.channel_model()
    if "baseline_val" not in report:
        summary, raw = run.score(val_items, adapter=False)
        (out / "val_baseline.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw))
        log("baseline_val", summary)
    log("training", train(run, train_items, val_items, out, steps=a.steps, accum=a.accum, lr=a.lr,
                          eval_every=a.eval_every, ckpt_every=a.ckpt_every, minutes=a.minutes, log=log))
    run.channel.close()
    run.adapters.remove()
    log("base_weights_unchanged", fingerprint(model) == before)


if __name__ == "__main__":
    main()
