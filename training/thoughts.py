"""The senders' training text, written by the base model itself.

  python training/thoughts.py --model <id> --out <dir>

Each working hand's prompt is answered once by the base model with no sharing at
all. The text replaces the scenario's template wording when it holds what the
scenario needs (a relevant hand states its number; a hidden hand never names
the word or any of its alternatives); otherwise the template stays. Runs once,
before the four trainings, and all four read the same file.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time

import torch

import scenarios
from train import plain


def acceptable(hand: dict, text: str) -> bool:
    has = lambda word: re.search(rf"(?<![\w.]){re.escape(word)}(?![\w]|\.\d)", text, re.IGNORECASE) is not None
    return len(text.split()) >= 8 and all(has(x) for x in hand["must"]) and not any(has(x) for x in hand["avoid"])


def clean(text: str) -> str:
    """The first paragraph or so, cut at the last full sentence."""
    text = " ".join(text.split())
    end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    return " " + text[:end + 1] if end >= 20 else " " + text


@torch.no_grad()
def write(model, tok, hands: list[dict], batch: int = 32, new: int = 64) -> dict:
    side, tok.padding_side = tok.padding_side, "left"
    out = {}
    try:
        for a in range(0, len(hands), batch):
            part = hands[a:a + batch]
            enc = tok([plain(tok, h["prompt"]) for h in part], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(next(model.parameters()).device)
            got = model.generate(**enc, max_new_tokens=new, do_sample=False, pad_token_id=tok.pad_token_id)
            for h, ids in zip(part, got[:, enc["input_ids"].shape[1]:]):
                text = clean(tok.decode(ids, skip_special_tokens=True))
                if acceptable(h, text):
                    out[h["prompt"]] = text
    finally:
        tok.padding_side = side
    return out


def main() -> None:
    from synax.brains.model import HFBundle

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(a.model)
    hands = {}
    for split in a.splits.split(","):
        for row in scenarios.read(split, a.limit or None):
            hands.update({h["prompt"]: h for h in row["senders"]})
    t0 = time.time()
    got = write(bundle.shared, bundle.tokenizer, list(hands.values()))
    (out / "thoughts.json").write_text(json.dumps(got))
    report = {"prompts": len(hands), "kept_model_text": len(got), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
