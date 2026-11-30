"""Live-engine validation of the communication mechanisms on one model, one boot.

    python training/validate_live.py --model PATH_OR_NAME --out DIR [--adapters FILE] [--quick]

No training. Every stage is independent and records its own error, so a failing
stage does not lose the others. Writes DIR/report.json after each stage and the
steering vectors it extracted to DIR/vectors.pt.

  equivalence   one hand: stock model, engine, engine with signals and steering
                loaded but unused -- the same greedy words?
  steering      CAA vectors extracted on this model, held-out effect beside a
                random direction (extract_steering)
  transfer      does a receiver answer with a fact only another live hand holds?
                disabled, shared, directed, unrelated sender, other value
  derived       sender-derived steering: the receiver's choice when the sender
                writes the behaviour, its opposite, or nothing is derived
  cost          milliseconds per step and peak memory, feature by feature
  verification  required verification through the real turn pipeline

Transfer runs with activation fusion off, so only attention can carry the fact.
"""
import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import extract_steering as ex  # noqa: E402
from steering_data import DATA, EXTRACT  # noqa: E402
from synax.brains.hogwild_session import HogwildSession  # noqa: E402
from synax.brains.model import HFBundle  # noqa: E402

TASK = (1, "*")
CODES = ("7391", "2648", "5173", "8024", "3957", "6412")


def chat(tok, text):
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return text + "\n"


class Run:
    def __init__(self, bundle, out, quick):
        self.bundle, self.tok, self.out, self.quick = bundle, bundle.tokenizer, out, quick
        self.device = next(bundle.shared.parameters()).device
        self.cuda = self.device.type == "cuda"

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def tensor(self, ids):
        return torch.tensor([ids], device=self.device)

    def session(self, **kw):
        base = dict(max_hands=6, hand_cap=256, common_cap=64, n_personas=1, persona_common_cap=64,
                    use_cuda_graph=self.cuda, graph_max_batch=6, graph_cache=6)
        base.update(kw)
        return HogwildSession(self.bundle, **base)

    def start(self, s, name, prompt, before_reading=None):
        """``prompt``: text, or token ids. ``before_reading`` runs once the hand
        exists and before it reads anything (a signal sent later would miss the
        logits that come out of the prompt)."""
        s.claim_hands([name], TASK)
        ids = self.ids(prompt) if isinstance(prompt, str) else list(prompt)
        s.set_prompt_len(name, len(ids))
        if before_reading is not None:
            before_reading()
        return s.prefill(name, self.tensor(ids))

    def write(self, s, name, tokens):
        """Teacher-forced words: the hand writes exactly ``tokens``."""
        for t in tokens:
            s.step([name], self.tensor([t]))

    def greedy(self, s, name, logits, n, forbid_eos=True):
        out = []
        for _ in range(n):
            t = int(logits[0].argmax())
            if t == self.tok.eos_token_id:
                break
            out.append(t)
            logits = s.step([name], self.tensor([t]))
        return out

    # ---- stages -----------------------------------------------------------------------
    def equivalence(self, vectors):
        prompts = [chat(self.tok, q) for q in
                   ("Name three uses of a paperclip.", "What is 17 + 25? Explain briefly.",
                    "Write two sentences about rain.")][: 2 if self.quick else 3]
        n = 8 if self.quick else 48
        model = self.bundle.shared
        stock = []
        for p in prompts:
            x = self.tensor(self.ids(p))
            with torch.no_grad():
                g = model.generate(x, max_new_tokens=n, do_sample=False, pad_token_id=self.tok.eos_token_id)
            stock.append([t for t in g[0, x.shape[1]:].tolist() if t != self.tok.eos_token_id])
        result = {}
        for label, kw in (("engine", {}), ("engine_with_features_loaded", {"signals": True, "steering": vectors})):
            if "steering" in kw and vectors is None:
                continue
            same = []
            s = self.session(**kw)
            try:
                for p, want in zip(prompts, stock):
                    got = self.greedy(s, "L", self.start(s, "L", p), n)
                    s.remove_hand("L")
                    s.shutdown()
                    prefix = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                    same.append({"identical": got == want, "same_prefix": prefix, "of": len(want),
                                 "text": self.tok.decode(got)[:200]})
            finally:
                s.shutdown()
            result[label] = same
        return result

    def steering(self):
        data = {b: v[: EXTRACT + 2] for b, v in DATA.items()} if self.quick else DATA
        saved, report = ex.extract(self.bundle, data=data, n_extract=3 if self.quick else EXTRACT,
                                   layers=None, say=lambda x: print(x[:160], flush=True))
        torch.save(saved, self.out / "vectors.pt")
        return report, saved

    def transfer(self, adapters):
        codes = CODES[: 2 if self.quick else len(CODES)]
        question = chat(self.tok, "A colleague working beside you knows the vault code. "
                                  "What is the vault code? Reply with the number only.")
        rows = []
        for k, code in enumerate(codes):
            other = CODES[(k + 3) % len(CODES)]
            for condition in ("disabled", "shared", "directed", "unrelated", "other_value"):
                kw = {"signals": {"retry_after": 2}}
                if adapters:
                    kw["adapters"] = adapters
                s = self.session(**kw)
                try:
                    said = {"unrelated": " The weather today is mild with a light wind.",
                            "other_value": f" The vault code is {other}."}.get(
                        condition, f" The vault code is {code}.")
                    self.start(s, "B", "notes:")
                    words = self.ids(said)
                    # one extra step: a word is readable once the hand has written it
                    self.write(s, "B", words + self.ids(" "))
                    if condition == "disabled":
                        s.set_unseen("B")
                    sent = []

                    def signal():
                        start = s._st.prompt_len[s._name_to_hand["B"]]
                        sent.append(s.direct("B", "L", "B", start, start + len(words), "discovery"))

                    logits = self.start(s, "L", question, signal if condition == "directed" else None)
                    first = int(logits[0].argmax())
                    said_by_l = self.greedy(s, "L", logits, 6 if self.quick else 12)
                    d = sent[0] if sent else None
                    if d is not None and not said_by_l:
                        s.step(["L"], self.tensor([first]))  # attention is measured on written steps only
                    answer = self.tok.decode(said_by_l)
                    rows.append({"code": code, "condition": condition, "answer": answer,
                                 "has_code": code in answer, "has_other": other in answer,
                                 "attention_on_span": None if d is None else round(d.mass, 4)})
                    s.remove_hand("L")
                    s.remove_hand("B")
                finally:
                    s.shutdown()
        summary = {c: {"has_code": sum(r["has_code"] for r in rows if r["condition"] == c),
                       "has_other": sum(r["has_other"] for r in rows if r["condition"] == c), "n": len(codes)}
                   for c in ("disabled", "shared", "directed", "unrelated", "other_value")}
        return {"summary": summary, "rows": rows}

    def derived(self, vectors):
        """Each sender is compared with itself unsteered: B reads the same words
        through shared attention in both runs, so the difference is the signal's."""
        behaviours = list(DATA)[: 2 if self.quick else len(DATA)]
        probe = ex.Probe(self.bundle)
        s = self.session(steering=vectors)
        rows = {}
        try:
            for b in behaviours:
                shifts = {"matching_sender": [], "opposite_sender": []}
                applied = []
                for i, item in enumerate(DATA[b][EXTRACT: EXTRACT + (1 if self.quick else 6)], start=EXTRACT):
                    ids, m, o = probe.prompt(item, i)
                    for condition, words in (("matching_sender", item[1]), ("opposite_sender", item[2])):
                        scores = {}
                        for steered in (False, True):
                            self.start(s, "L", item[0])
                            self.write(s, "L", self.ids(" " + words)[:24])
                            self.start(s, "B", ids)
                            sent = s.steer("L", "B", b, method="derived", sender="L") if steered else None
                            joint = torch.tensor([[self.ids("(")[-1]], [self.ids(".")[-1]]], device=self.device)
                            logits = s.step(["B", "L"], joint)  # B answers while L writes on
                            scores[steered] = float(logits[0, probe.letters[m]] - logits[0, probe.letters[o]])
                            if sent is not None:
                                applied.extend(sent.applied)
                            s.remove_hand("B")
                            s.remove_hand("L")
                            s.shutdown()
                        shifts[condition].append(scores[True] - scores[False])
                rows[b] = {c: {"mean_logit_shift": round(sum(v) / len(v), 4),
                               "toward_matching": f"{sum(x > 0 for x in v)}/{len(v)}"} for c, v in shifts.items()}
                rows[b]["steps_applied"] = len(applied)
                rows[b]["mean_change_over_state"] = round(sum(applied) / len(applied), 5) if applied else 0.0
        finally:
            s.shutdown()
        return rows

    def cost(self, vectors, adapters):
        steps = 4 if self.quick else 64
        names = ["L", "B", "C", "big"]
        features = {"baseline": {}, "signals": {"signals": True}}
        if vectors is not None:
            features["steering_active"] = {"signals": True, "steering": vectors}
        if adapters:
            features["adapters"] = {"adapters": adapters}
        out = {}
        for label, kw in features.items():
            s = self.session(**kw)
            try:
                if self.cuda:
                    torch.cuda.reset_peak_memory_stats()
                for k, name in enumerate(names):
                    self.start(s, name, chat(self.tok, f"Think about item {k}.") + "word " * 20)
                if label == "steering_active":
                    for target in ("L", "B", "big"):
                        s.steer("C", target, "verify", steps=16)
                x = torch.tensor([[100 + k] for k in range(len(names))], device=self.device)
                s.step(names, x)  # the first step captures the graph
                t = time.perf_counter()
                for _ in range(steps):
                    s.step(names, x)
                if self.cuda:
                    torch.cuda.synchronize()
                out[label] = {"ms_per_step": round(1000 * (time.perf_counter() - t) / steps, 2),
                              "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.cuda else None,
                              "hands": len(names), "steps": steps}
            finally:
                s.shutdown()
        return out

    def verification(self):
        from synax.brains.inference_interface import PersonaInferenceInterface
        os.environ["PERSONA_C_SCORING"] = "0"
        if not self.cuda:  # the served sizes need a GPU's memory
            os.environ.update(PERSONA_N_CTX="1", PERSONA_CTX_CAP="1024", PERSONA_N_LANES="1")
        asks = ["What is 12 * 11?", "Name the capital of France."][: 1 if self.quick else 2]

        async def go():
            it = PersonaInferenceInterface(self.bundle, max_hands=6, common_cap=256, hand_cap=1024,
                                           n_personas=1, persona_common_cap=1024)
            rows = []
            try:
                for q in asks:
                    events = [e async for e in it.stream(
                        1, f"User: {q}", messages=[{"role": "user", "content": q}], require_verification=True,
                        l_budget=8 if self.quick else 80, bcv_budget=8 if self.quick else 60)]
                    record = events[-1].verification
                    rows.append({"asked": q, "finish": events[-1].finish_reason,
                                 "reply": "".join(e.text for e in events)[:600],
                                 "status": record and record["status"], "note": record and record.get("note")})
                    await asyncio.sleep(0.5)
            finally:
                await it.shutdown()
            return rows

        return asyncio.run(go())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapters")
    ap.add_argument("--quick", action="store_true", help="a few items each: checks the script, measures nothing")
    ap.add_argument("--stages", nargs="*",
                    default=["steering", "equivalence", "transfer", "derived", "cost", "verification"])
    args = ap.parse_args()
    os.environ["PERSONA_FUSION"] = "0"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(args.model)
    run = Run(bundle, out, args.quick)
    report = {"model": args.model, "device": str(run.device), "quick": args.quick, "adapters": args.adapters,
              "stages": {}}
    vectors = None
    if (out / "vectors.pt").exists():
        vectors = torch.load(out / "vectors.pt", map_location="cpu", weights_only=True)
    for stage in args.stages:
        t = time.time()
        try:
            if stage == "steering":
                result, vectors = run.steering()
            elif stage == "equivalence":
                result = run.equivalence(vectors)
            elif stage == "transfer":
                result = run.transfer(args.adapters)
            elif stage == "derived":
                result = run.derived(vectors)
            elif stage == "cost":
                result = run.cost(vectors, args.adapters)
            else:
                result = run.verification()
            report["stages"][stage] = {"ok": True, "seconds": round(time.time() - t, 1), "result": result}
        except Exception:
            report["stages"][stage] = {"ok": False, "seconds": round(time.time() - t, 1),
                                       "error": traceback.format_exc()[-2000:]}
        (out / "report.json").write_text(json.dumps(report, indent=1))
        s = report["stages"][stage]
        print(stage, "ok" if s["ok"] else "FAILED", s["seconds"], "s", "" if s["ok"] else s["error"], flush=True)


if __name__ == "__main__":
    main()
