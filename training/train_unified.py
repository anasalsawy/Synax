"""Train the learned parts of continuous sharing: the attention gate and the
activation bridge at every layer (shared_mind/unified). The model's own weights
stay frozen.

  python training/train_unified.py --model PATH --out DIR [--steps N] [--adapters FILE] [--resume]

Training goes through channel_forward.ChannelModel, which computes what the
live engine computes (tests/test_unified.py). Episodes are in unified_data.py.
Losses on the receiver's words:
  transfer, correct   the right value (cross entropy), then the end of the reply
  preserve            distance from the model alone on the same prompt
  influence           distance from the model that holds the disposition itself
                      (a neutral sender: from the model alone)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import steer  # noqa: E402
import unified_data as data  # noqa: E402
from channel_forward import ChannelModel, Episode, Row  # noqa: E402
from synax.brains.model import HFBundle  # noqa: E402
from synax.shared_mind.unified import Unified  # noqa: E402

MIX = {"transfer": 4, "correct": 2, "preserve": 3, "influence": 1}
PRESERVE = 2.0    # weight of keeping the model's own answers
LEAD = 6          # words every sender writes beyond its note before the receiver starts
CAP = 192
ALONE_WORDS = 6   # how far the model-alone reference runs


class Trainer:
    def __init__(self, bundle, unified: Unified):
        self.bundle, self.tok = bundle, bundle.tokenizer
        self.model = bundle.shared.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.unified = unified.to(self.device).float().train()
        self.unified.requires_grad_(True)
        self.channel = ChannelModel(self.model, n_hands=4, cap=CAP, unified=self.unified)
        self.end = self.ids("<|im_end|>")[0]
        self._alone: dict = {}

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    # ---- references from the model by itself --------------------------------------------
    @torch.no_grad()
    def alone(self, system: str, user: str, extra: str = "") -> tuple[list[int], torch.Tensor]:
        """The model's own greedy reply to this prompt (after ``extra``), and its
        next-word scores at each of those positions."""
        key = (system, user, extra)
        if key not in self._alone:
            prompt = self.ids(steer.chat(system, user)) + self.ids(extra)
            out, scores = [], []
            x = torch.tensor([prompt], device=self.device)
            past = None
            for _ in range(1 if extra else ALONE_WORDS):
                got = self.stock(x, past)
                past = got.past_key_values
                row = got.logits[0, -1].float()
                scores.append(row)
                word = int(row.argmax())
                out.append(word)
                if word == self.end:
                    break
                x = torch.tensor([[word]], device=self.device)
            self._alone[key] = (out, torch.stack(scores).cpu())
        return self._alone[key]

    def stock(self, x, past):
        """The untouched model (the channel is taken off while it runs)."""
        self.channel.close()
        try:
            return self.model(input_ids=x, past_key_values=past, use_cache=True)
        finally:
            self.channel = ChannelModel(self.model, n_hands=4, cap=CAP, unified=self.unified)

    # ---- one episode -------------------------------------------------------------------
    def build(self, ep: dict):
        """(Episode, directives, receiver words, reference scores or None)."""
        name, system, user, answer = ep["receiver"]
        prompt = self.ids(steer.chat(system, user))
        reference = None
        if ep["kind"] in ("transfer", "correct"):
            words = self.ids(answer) + [self.end]
        elif ep["kind"] == "preserve":
            words, reference = self.alone(system, user)
        else:
            lead_in = self.ids(steer.LEAD[ep["axis"]])
            who = ep.get("teacher_system") or system
            word, reference = self.alone(who, user, steer.LEAD[ep["axis"]])
            words = lead_in + word
        senders, notes = [], []
        for i, (sender, their_system, task, note) in enumerate(ep["senders"]):
            said = self.ids((" " + note if note else "") + data.FILL[i % len(data.FILL)])
            notes.append(len(self.ids(" " + note)) if note else 0)
            senders.append(Row(sender, self.ids(steer.chat(their_system, task)), said))
        lead = max(notes, default=0) + LEAD
        need = lead + len(words)
        for row in senders:
            while len(row.output) < need:
                row.output += self.ids(data.FILL[-1])
            del row.output[need:]
        directives = ()
        if ep["mark"] is not None:
            i = ep["mark"]
            if self.may_direct(senders[i].name, name):
                directives = ((i, len(senders), i, 0, min(notes[i], 32), "contradiction"
                               if ep["kind"] == "correct" else "assign"),)
        rows = senders + [Row(name, prompt, words)]
        return Episode([], rows, lead), directives, words, reference

    @staticmethod
    def may_direct(sender: str, receiver: str) -> bool:
        from synax.shared_mind.sharing_policy import can_direct, lobe_of
        return can_direct((1, "*"), lobe_of(sender), (1, "*"), lobe_of(receiver))

    def logits(self, episode, directives, *, attention=True, activation=True):
        plan = self.channel.plan_for(episode, directives=directives, attention=attention, activation=activation)
        at = plan.receiver_tokens[plan.receiver_prompt - 1:]
        return self.channel.logits(plan, at).float()

    def loss(self, ep: dict):
        episode, directives, words, reference = self.build(ep)
        logits = self.logits(episode, directives)
        if ep["kind"] in ("transfer", "correct"):
            target = torch.tensor(words, device=logits.device)
            loss = F.cross_entropy(logits, target)
            right = bool((logits.argmax(-1) == target)[:-1].all())
        else:
            if ep["kind"] == "influence":  # only the word after the lead-in is compared
                logits = logits[-1:]
            reference = reference.to(logits.device)[: len(logits)]
            logp = torch.log_softmax(logits[: len(reference)], -1)
            loss = F.kl_div(logp, torch.log_softmax(reference, -1), log_target=True, reduction="batchmean")
            right = bool((logp.argmax(-1) == reference.argmax(-1)).all())
        return loss, right

    def close(self):
        self.channel.close()


def episodes(seed: int, n: int, kinds=MIX) -> list[dict]:
    r = random.Random(seed)
    bag = [k for k, w in kinds.items() for _ in range(w)]
    return [data.episode(bag[i % len(bag)], r) for i in range(n)]


@torch.no_grad()
def evaluate(trainer: Trainer, items: list[dict]) -> dict:
    out: dict = {}
    for ep in items:
        loss, right = trainer.loss(ep)
        row = out.setdefault(ep["kind"], [0, 0, 0.0])
        row[0] += right
        row[1] += 1
        row[2] += float(loss)
    return {k: {"right": f"{a}/{n}", "loss": round(s / n, 4)} for k, (a, n, s) in out.items()}


def train(trainer: Trainer, out: Path, *, steps: int, accum: int, seed: int, eval_every: int, minutes: float,
          lr_gate: float, lr_bridge: float, n_val: int = 30, say=print) -> None:
    u = trainer.unified
    opt = torch.optim.AdamW([{"params": u.gate.parameters(), "lr": lr_gate, "weight_decay": 0.0},
                             {"params": u.bridge.parameters(), "lr": lr_bridge, "weight_decay": 0.01}])
    val = episodes(seed + 1, n_val)
    log = open(out / "train_log.jsonl", "a")

    def note(record):
        log.write(json.dumps(record) + "\n")
        log.flush()
        say(json.dumps(record))

    started, step = time.time(), int(u.meta.get("steps", 0))
    first = step
    note({"step": step, "val": evaluate(trainer, val)})
    stream = random.Random(seed + 2 + step)
    base = [g["lr"] for g in opt.param_groups]
    tasks = [k for k, w in MIX.items() if k != "preserve" for _ in range(w)]
    while step < first + steps and (not minutes or time.time() - started < minutes * 60):
        step += 1
        total = {}
        for i in range(accum):
            # every step weighs learning something against keeping what the model knows
            kind = "preserve" if i % 2 else tasks[(step * 3 + i // 2) % len(tasks)]
            ep = data.episode(kind, stream)
            loss, right = trainer.loss(ep)
            loss = loss * PRESERVE if kind == "preserve" else loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"step {step}: loss is not finite ({ep['kind']})")
            (loss / accum).backward()
            total.setdefault(kind, []).append(float(loss.detach()))
        grad = float(torch.nn.utils.clip_grad_norm_(u.parameters(), 1.0))
        warm = min(1.0, (step - first) / 10)
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * warm
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == first + 1:
            note({"step": step, "seconds": round(time.time() - started), "grad": round(grad, 3),
                  "loss": {k: round(sum(v) / len(v), 3) for k, v in total.items()}})
        if step % eval_every == 0:
            note({"step": step, "val": evaluate(trainer, val)})
            save(trainer, out, step)
    note({"step": step, "val": evaluate(trainer, val), "seconds": round(time.time() - started)})
    save(trainer, out, step)


def save(trainer: Trainer, out: Path, step: int) -> None:
    trainer.unified.meta["steps"] = step
    tmp = out / "unified.pt.tmp"
    trainer.unified.save(tmp)
    tmp.replace(out / "unified.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--lr-gate", type=float, default=0.02)
    ap.add_argument("--lr-bridge", type=float, default=0.0005)
    ap.add_argument("--adapters", help="trained per-lobe attention adapters to keep loaded (frozen)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(args.model)
    if args.adapters:
        raise SystemExit("training beside per-lobe adapters is not supported: the training forward "
                         "does not apply them per token yet")
    saved = out / "unified.pt"
    if saved.exists() and not args.resume:
        raise SystemExit(f"{saved} exists; pass --resume to continue it")
    unified = Unified.load(saved if saved.exists() else "init", bundle.shared)
    unified.meta.setdefault("model", args.model)
    trainer = Trainer(bundle, unified)
    try:
        train(trainer, out, steps=args.steps, accum=args.accum, seed=args.seed, eval_every=args.eval_every,
              minutes=args.minutes, lr_gate=args.lr_gate, lr_bridge=args.lr_bridge,
              say=lambda s: print(s, flush=True))
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
