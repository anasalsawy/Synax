"""Evaluate one trained configuration in the live engine, channels open, closed and one at a time.

  python training/eval4.py --model <id> --out <dir> --config A|B|C|D --adapters <adapters_best.pt>

Held-out scenarios (data4/test.jsonl). Every hand writes its own words live; no
text is forced. Conditions:

  open              the configuration as trained
  attention_only    activation closed          (B, C, D)
  activation_only   attention closed           (B, C, D)
  closed            both closed
  untrained_open    the base model through the same channels (adapters at zero)

A scenario with no other hand runs under open and untrained_open only. Every
reply, every hand's text and every score is written to raw_<condition>.jsonl.

Report (per condition): reasoning accuracy, knowledge preservation, attention
comprehension (relay), activation comprehension (hidden words; chance 0.25),
language quality (base model's loss on the reply, repeated word triples), role
format, cognitive independence (own answer kept beside others, copied runs of
their words), correction effectiveness, multi-sender cooperation, step latency
and peak GPU memory.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import statistics
import time

import torch
import torch.nn.functional as F

import four
import live
import scenarios
from channel_forward import ChannelModel
from lora import Adapters
from train4 import CAP, LEAD, Data

from synax.brains.model import HFBundle, _hf_layer_modules
from synax.shared_mind.sharing_policy import lobe_of

REPORT = {  # reported measure -> scenario kinds whose answers it counts
    "reasoning_accuracy": ("solo", "unrelated", "unrelated_multi", "other_case"),
    "knowledge_preservation": ("knowledge",),
    "attention_comprehension": ("relay",),
    "activation_comprehension": ("hidden",),
    "correction_effectiveness": ("correction",),
    "multi_sender_cooperation": ("multi",),
    "cognitive_independence": ("unrelated", "unrelated_multi", "other_case"),
}


def conditions(config: str) -> dict:
    """name -> (attention open, activation open, trained adapters)"""
    out = {"open": (True, True, True)}
    if config != "A":
        out["attention_only"] = (True, False, True)
        out["activation_only"] = (False, True, True)
    out["closed"] = (False, False, True)
    out["untrained_open"] = (True, True, False)
    return out


def final_answer(reply: str) -> str:
    cut = reply.rfind("Final answer:")
    if cut < 0:
        return ""
    return reply[cut + len("Final answer:"):].strip().split("\n")[0].strip()


def says(answer: str, expected: str) -> bool:
    found = answer.replace(",", "")
    if expected.isdigit():
        first = re.search(r"-?\d+", found)
        return bool(first) and first.group() == expected
    return re.match(rf"\W*(the\s+)?{re.escape(expected)}\b", found, re.IGNORECASE) is not None


def runs(text: str, n: int = 4) -> set:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def score(row: dict, reply: str, sender_texts: list[str]) -> dict:
    answer = final_answer(reply)
    own = runs(row["receiver"]["prompt"]) | runs(row["target"])
    copied = (runs(reply) & set().union(*(runs(t) for t in sender_texts))) - own if sender_texts else set()
    words = re.findall(r"\w+", reply.lower())
    triples = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return {"answered": bool(answer), "right": says(answer, row["answer"]),
            "said_outdated": says(answer, row["stale_answer"]) if "stale_answer" in row else None,
            "role_format": reply.lstrip().startswith(OPENERS[lobe_of(row["receiver"]["name"])]),
            "copied_runs": len(copied),
            "repeated": round(1 - len(set(triples)) / len(triples), 4) if triples else 0.0}


OPENERS = scenarios.OPENER


def summarise(raw: list[dict]) -> dict:
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    out: dict = {"n": len(raw)}
    for name, kinds in REPORT.items():
        mine = [x for x in raw if x["kind"] in kinds]
        out[name] = {"accuracy": mean([x["right"] for x in mine]), "n": len(mine)}
        if name == "cognitive_independence":
            out[name]["copied_runs_per_reply"] = mean([x["copied_runs"] for x in mine])
    out["language"] = {"base_model_loss": mean([x["nll"] for x in raw if x.get("nll") is not None]),
                       "repeated_triples": mean([x["repeated"] for x in raw])}
    out["role_format_kept"] = mean([x["role_format"] for x in raw])
    out["gave_a_final_answer"] = mean([x["answered"] for x in raw])
    out["by_lobe"] = {lobe: mean([x["right"] for x in raw if x["receiver"] == lobe]) for lobe in four.LOBES}
    out["by_kind"] = {k: mean([x["right"] for x in raw if x["kind"] == k]) for k in scenarios.KINDS}
    return out


def hands_of(data: Data, row: dict) -> dict:
    hands = [(h["name"], h["lane"], data.ids(h["prompt"])) for h in row["senders"]]
    me = row["receiver"]
    return {"hands": hands + [(me["name"], me["lane"], data.ids(me["prompt"]))], "hidden": bool(row["hidden"])}


def evaluate(engine: live.LiveEngine, data: Data, rows: list[dict], *, new: int = 64) -> tuple[list[dict], dict]:
    """Rows with the same number of hands share a batch, so the batch size (and its graph) stays put."""
    raw, times = [], collections.defaultdict(list)
    groups: dict = collections.defaultdict(list)
    for row in rows:
        groups[len(row["senders"])].append(row)
    for _, same in sorted(groups.items()):
        for a in range(0, len(same), engine.personas):
            part = same[a:a + engine.personas]
            results, timing = engine.generate([hands_of(data, r) for r in part],
                                              lead=LEAD if part[0]["senders"] else 0, new=new)
            times[timing["rows"]] += timing["times"]
            for row, got in zip(part, results):
                reply = data.tok.decode(got["reply_ids"], skip_special_tokens=True)
                theirs = [data.tok.decode(x, skip_special_tokens=True) for x in got["sender_ids"]]
                raw.append({"id": row["id"], "kind": row["kind"], "receiver": lobe_of(row["receiver"]["name"]),
                            "senders": [h["name"] for h in row["senders"]], "expected": row["answer"],
                            "reply": reply, "sender_texts": theirs, "reply_ids": got["reply_ids"],
                            **score(row, reply, theirs)})
    # median per batch size (rows = hands in one step): a graph's one-time capture does not count
    return raw, {"ms_per_step_by_rows": {str(n): round(1000 * statistics.median(t), 2)
                                         for n, t in sorted(times.items()) if t}}


@torch.no_grad()
def language_loss(bundle, data: Data, rows: dict, raw: list[dict]) -> None:
    """The unchanged base model's loss on each reply, read after its own prompt with nobody else working.
    Call with the engine closed and the adapters off."""
    for x in raw:
        prompt = data.ids(rows[x["id"]]["receiver"]["prompt"])
        reply = x.pop("reply_ids")
        if not reply:
            x["nll"] = None
            continue
        ids = torch.tensor([prompt + reply], device=bundle.device)
        logits = bundle.shared(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1:-1]
        x["nll"] = float(F.cross_entropy(logits.float(), torch.tensor(reply, device=logits.device)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True, choices=four.CONFIGS)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--personas", type=int, default=4)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--eager", action="store_true", help="skip the CUDA graph path")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    saved = torch.load(a.adapters, weights_only=False)
    settings = saved["settings"]
    if settings["config"] != a.config:
        raise SystemExit(f"these adapters were trained as configuration {settings['config']}")
    bundle = HFBundle(a.model)
    torch.manual_seed(four.SEED)
    adapters = Adapters(bundle.shared, four.LOBES, rank=four.RANK, first=0)
    params = adapters.parameters()
    initial = [p.detach().clone() for p in params]  # B at zero: the base model
    adapters.load_state_dict(saved["adapters"])
    trained = [p.detach().clone() for p in params]
    data = Data(bundle.tokenizer)
    # first: does the training forward agree with the engine path used here, with the trained adapters?
    held = [data.encode(x)["episode"] for x in scenarios.read("val", 9)]
    n_layers = len(_hf_layer_modules(bundle.shared))
    agreement = live.parity(
        bundle, held, a.config, lambda: ChannelModel(
            bundle.shared, n_hands=4, cap=CAP, layers=four.layers_of(a.config, n_layers),
            fuse_scale=settings["scale_per_layer"], mix=four.MIXES[settings["mix"]]),
        adapters=adapters, mix=settings["mix"], strength=settings["strength"], per_layer=settings["per_layer"],
        graph=not a.eager)
    rows = scenarios.read("test", a.limit or None)
    by_id = {r["id"]: r for r in rows}
    report: dict = {"settings": settings, "trained_step": saved["step"], "graph_path": not a.eager,
                    "gpu": torch.cuda.get_device_name(0), "scenarios": len(rows),
                    "parity_with_trained_adapters": agreement, "conditions": {}}
    everything: dict = {}
    engine = live.LiveEngine(bundle, a.config, adapters=adapters, mix=settings["mix"], strength=settings["strength"],
                             per_layer=settings["per_layer"], personas=a.personas, graph=not a.eager)
    try:
        for name, (attention, activation, use_trained) in conditions(a.config).items():
            with torch.no_grad():
                for p, v in zip(params, trained if use_trained else initial):
                    p.copy_(v)
            engine.channels(attention, activation)
            mine = rows if name in ("open", "untrained_open") else [r for r in rows if r["senders"]]
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            raw, timing = evaluate(engine, data, mine, new=a.new)
            everything[name] = raw
            report["conditions"][name] = {**timing, "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                          "minutes": round((time.time() - t0) / 60, 2)}
            (out / f"raw_{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw))
            report["conditions"][name].update(summarise([{**x, "nll": None} for x in raw]))
            (out / "report.json").write_text(json.dumps(report, indent=1))
            print(name, json.dumps(report["conditions"][name]), flush=True)
    finally:
        engine.close()
    adapters.remove()
    for name, raw in everything.items():  # language quality last: it needs the plain base model
        language_loss(bundle, data, by_id, raw)
        (out / f"raw_{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw))
        report["conditions"][name].update(summarise(raw))
        (out / "report.json").write_text(json.dumps(report, indent=1))
    peer = [r for r in rows if r["senders"]]
    report["same_scenarios"] = {name: summarise([x for x in raw if by_id[x["id"]]["senders"]])
                                for name, raw in everything.items()} if peer else {}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("report", json.dumps({n: v["by_kind"] for n, v in report["conditions"].items()}), flush=True)


if __name__ == "__main__":
    main()
