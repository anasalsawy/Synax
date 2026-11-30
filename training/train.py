"""Train the per-lobe adapters through the engine's channels, against a frozen baseline.

  python training/train.py --model <id> --out <dir> [--steps N] [--minutes M]

Runs on the model the engine serves, loaded by the engine's own loader. First it
checks on that model that the training forward agrees with the live engine
(parity.py) and stops if it does not.

Order: baseline on val and test (base weights, channels open and closed), train
on train, keep the adapter with the best val score, then score it on test the
same four ways. Also checks that the base weights did not change and that a
lobe's ordinary answers (no peers) still match the base model's.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import random
import time

import torch
import torch.nn.functional as F

from channel_forward import ChannelModel, Episode, Row
from lora import Adapters
from parity import check as parity_check

from synax.brains.model import HFBundle

HERE = pathlib.Path(__file__).resolve().parent
LOBES = ("L", "B", "R", "r")
SOLO = ["Why do project deadlines matter?", "Name two ways to back up a file.", "What is nine times six?",
        "How would you greet a new colleague?", "Give one reason to test software.", "What colour is a clear sky?",
        "List three kitchen tools.", "Explain what a budget is.", "What day comes after Friday?",
        "Suggest a name for a small cat.", "How do plants get energy?", "What does an index in a book do?"]


def read(split: str, limit: int | None = None) -> list[dict]:
    rows = [json.loads(x) for x in (HERE / "data" / f"{split}.jsonl").read_text().splitlines()]
    return rows[:limit] if limit else rows


RETAIN = ["Summarise why a meeting agenda helps.", "How do you boil an egg?", "Convert two hours into minutes.",
          "Write one polite reminder about an invoice.", "What is the capital of Egypt?", "Why save work often?",
          "Describe a bicycle in a sentence.", "Which is larger, forty or fourteen?", "Offer a tip for sleeping well.",
          "What does a thermometer measure?", "Give a synonym for quick.", "How can a team track its tasks?"]
THINK = "<think>\n\n</think>\n\n"


def plain(tok, text: str) -> str:
    """The datasets carry Qwen3's thinking-off marker; a model without it gets none."""
    return text if "<think>" in (tok.chat_template or "") else text.replace(THINK, "")


def encode(tok, ex: dict) -> tuple[Episode, int]:
    ids = lambda s: tok(plain(tok, s), add_special_tokens=False)["input_ids"]
    lead_in = len(ids(ex["lead_in"].rstrip()))
    answer = ids(ex["lead_in"] + ex["answer"])
    n_answer = len(answer) - lead_in
    def row(r, is_receiver):
        return Row(r["name"], ids(r["prompt"]), answer if is_receiver else ids(r["say"]), r["lane"])
    finished = [row(r, False) for r in ex["finished"]]
    live = [row(r, i == len(ex["live"]) - 1) for i, r in enumerate(ex["live"])]
    senders = live[:-1]
    steps = len(answer) - 1
    # a live sender states its piece first (the lead), then keeps its hand
    # busy while the receiver answers
    lead = 0
    if senders:
        lead = max(len(s.output) for s in senders) if ex["lead"] else 0
        for s in senders:
            filler = list(s.output)
            while len(s.output) < lead + steps:
                s.output = s.output + filler
    return Episode(finished, live, lead), n_answer


class Trainer:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.channel = ChannelModel(model, n_hands=4, cap=768)
        self.adapters = Adapters(model, LOBES)
        self.cache: dict = {}

    def forward(self, ex: dict, *, adapter: bool, open_: bool):
        key = (ex["id"], open_)
        if key not in self.cache:
            ep, n = encode(self.tok, ex)
            plan = self.channel.plan_for(ep, attention=open_ and ex["attention"],
                                         activation=open_ and ex["activation"])
            self.cache[key] = (plan, torch.tensor(ep.live[-1].output[-n:]))
        plan, targets = self.cache[key]
        # the receiver's last n fed positions predict the answer's n words
        positions = plan.receiver_tokens[-len(targets):]
        if adapter:
            self.adapters.select(ex["receiver"], plan.receiver_tokens, plan.ids.shape[1])
        else:
            self.adapters.select(None)
        logits = self.channel.logits(plan, positions).float()
        return logits, targets.to(logits.device)

    def retention(self, ex: dict, text: str | None) -> torch.Tensor:
        """How far the lobe's adapter moves an ordinary reply (no peers) from
        the base model's: KL on every next word of a text the lobe reads alone."""
        if text is None:
            r = ex["live"][-1]
            name, s = r["name"], r["prompt"] + r["say"]
        else:
            name = {"L": "L", "B": "B", "R": "big", "r": "r1"}[ex["receiver"]]
            s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{THINK}"
        ids = self.tok(plain(self.tok, s), add_special_tokens=False)["input_ids"]
        plan = self.channel.plan_for(Episode([], [Row(name, ids, [0])]))
        at = list(range(len(ids)))
        with torch.no_grad():
            self.adapters.select(None)
            base = self.channel.logits(plan, at).float().log_softmax(-1)
        self.adapters.select(ex["receiver"], at, len(ids))
        mine = self.channel.logits(plan, at).float().log_softmax(-1)
        return F.kl_div(mine, base, log_target=True, reduction="batchmean")

    @torch.no_grad()
    def score(self, rows: list[dict], *, adapter: bool, open_: bool) -> dict:
        hit, loss, n = collections.Counter(), collections.Counter(), collections.Counter()
        for ex in rows:
            logits, targets = self.forward(ex, adapter=adapter, open_=open_)
            for key in (ex["kind"], f"lobe {ex['receiver']}", "all"):
                n[key] += 1
                # all answer words right under teacher forcing == greedy decoding gives the answer
                hit[key] += int(bool((logits.argmax(-1) == targets).all()))
                loss[key] += float(F.cross_entropy(logits, targets))
        return {k: {"acc": round(hit[k] / n[k], 3), "loss": round(loss[k] / n[k], 4), "n": n[k]} for k in sorted(n)}

    @torch.no_grad()
    def solo(self, lobe: str) -> float:
        """Share of next-word choices, on prompts with no peers, where the
        lobe's adapter picks what the base model picks."""
        same = total = 0
        for q in SOLO[:8]:
            ids = self.tok(plain(self.tok, f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{THINK}"),
                           add_special_tokens=False)["input_ids"]
            self.adapters.select(None)
            name = {"L": "L", "B": "B", "R": "big", "r": "r1"}[lobe]
            reply = []
            for _ in range(10):  # the base model's own greedy reply
                plan = self.channel.plan_for(Episode([], [Row(name, ids + reply, [0])]))
                reply.append(int(self.channel.logits(plan, [plan.ids.shape[1] - 1])[0].argmax()))
            plan = self.channel.plan_for(Episode([], [Row(name, ids + reply, [0])]))
            at = list(range(len(ids) - 1, len(ids) + len(reply) - 1))
            self.adapters.select(lobe, list(range(plan.ids.shape[1])), plan.ids.shape[1])
            got = self.channel.logits(plan, at).argmax(-1).tolist()
            same += sum(int(a == b) for a, b in zip(got, reply))
            total += len(reply)
        self.adapters.select(None)
        return round(same / total, 3)


def fingerprint(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if ".A." in name or ".B." in name:
            continue
        flat = p.detach().reshape(-1)
        sample = torch.cat([flat[:2048], flat[flat.numel() // 2:][:2048], flat[-2048:]])
        h.update(name.encode() + sample.float().cpu().numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--test", type=int, default=250)
    ap.add_argument("--retain", type=float, default=1.0, help="weight of the stay-like-the-base-model loss")
    ap.add_argument("--minutes", type=float, default=0, help="stop training after this long (0 = no limit)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU: refusing to train")
    random.seed(0), torch.manual_seed(0)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(a.model)
    model, tok = bundle.shared, bundle.tokenizer
    for p in model.parameters():
        p.requires_grad_(False)
    before = fingerprint(model)
    train, val, test = read("train"), read("val", a.val), read("test", a.test)
    placed = collections.Counter(str(p.device) for p in model.parameters())
    report: dict = {"model": a.model, "device": str(bundle.device), "gpu": torch.cuda.get_device_name(0),
                    "parameters_by_device": dict(placed), "args": vars(a)}

    def log(label, value):
        report[label] = value
        (out / "report.json").write_text(json.dumps(report, indent=1))
        print(label, json.dumps(value), flush=True)

    log("placement", {k: report[k] for k in ("device", "gpu", "parameters_by_device")})
    parity = parity_check(bundle, [encode(tok, ex)[0] for ex in val[:15]])
    log("parity_with_live_engine", parity)
    if parity["next_word_agreement"] < 0.95:
        raise SystemExit("the training forward does not match the live engine on this model: not training")
    t = Trainer(model, tok)
    log("baseline_val_open", t.score(val, adapter=False, open_=True))
    log("baseline_test_open", t.score(test, adapter=False, open_=True))
    log("baseline_test_closed", t.score(test, adapter=False, open_=False))

    params = t.adapters.parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    def rate(step: int, elapsed: float) -> float:
        """Warm up over 40 steps, then cosine to zero at whichever limit comes first."""
        done = max(step / a.steps, elapsed / (a.minutes * 60) if a.minutes else 0.0)
        return a.lr * min(1.0, step / 40) * 0.5 * (1 + math.cos(math.pi * min(1.0, done)))
    order = list(range(len(train)))
    random.shuffle(order)
    best, t0, recent, history, kept = (-1.0, float("inf")), time.time(), [], [], []
    k = 0
    for step in range(1, a.steps + 1):
        for _ in range(a.accum):
            ex = train[order[k % len(order)]]
            k += 1
            logits, targets = t.forward(ex, adapter=True, open_=True)
            loss = F.cross_entropy(logits, targets)
            (loss / a.accum).backward()
            recent.append(float(loss.detach()))
        if a.retain:  # one ordinary text per step, half dataset prompts, half general ones
            ex = train[order[k % len(order)]]
            kl = t.retention(ex, random.choice(RETAIN) if step % 2 else None)
            (a.retain * kl).backward()
            kept.append(float(kl.detach()))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        # lobes that saw no example this step have no gradient and are not decayed
        for group in opt.param_groups:
            group["lr"] = rate(step, time.time() - t0)
        opt.step(), opt.zero_grad(set_to_none=True)
        if step % 20 == 0:
            gpu = torch.cuda.max_memory_allocated() / 2**30
            print(f"step {step} loss {sum(recent) / len(recent):.4f} retention_kl {sum(kept) / max(1, len(kept)):.4f} "
                  f"{time.time() - t0:.0f}s peak_gpu {gpu:.1f}GiB", flush=True)
            kept = []
            history.append((step, round(sum(recent) / len(recent), 4)))
            recent = []
        stop = a.minutes and time.time() - t0 > a.minutes * 60
        if step % a.eval_every == 0 or step == a.steps or stop:
            v = t.score(val, adapter=True, open_=True)
            log(f"val_step_{step}", v)
            key = (v["all"]["acc"], v["all"]["loss"])
            if key[0] > best[0] or (key[0] == best[0] and key[1] < best[1]):
                best = key
                torch.save({"step": step, "adapters": t.adapters.state_dict()}, out / "adapters.pt")
        if stop:
            break
    saved = torch.load(out / "adapters.pt")
    t.adapters.load_state_dict(saved["adapters"])
    log("loss_history", history)
    log("best", {"step": saved["step"], "val_acc": best[0], "train_minutes": round((time.time() - t0) / 60, 1)})
    log("adapter_test_open", t.score(test, adapter=True, open_=True))
    log("adapter_test_closed", t.score(test, adapter=True, open_=False))
    log("solo_agreement_with_base", {lobe: t.solo(lobe) for lobe in LOBES})
    t.adapters.remove()
    t.channel.close()
    log("base_weights_unchanged", fingerprint(model) == before)


if __name__ == "__main__":
    main()
