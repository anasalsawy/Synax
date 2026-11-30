"""The one validation of the finished engine, on one model, in one boot.

    python training/validate_unified.py --model PATH_OR_NAME --out DIR [--minutes M]
        [--unified trained.pt] [--train-minutes T] [--adapters FILE] [--quick]

It prepares the model's own weights file (optional short training of the gate and
bridge, detector calibration, steering vectors) into DIR/unified.pt, then runs
the engine as served and writes DIR/report.json after every stage:

  engine        one hand: the same greedy words as the stock model; graph, eager
                and segment-kernel steps agree with several hands
  transfer      a receiver answers with something only another live hand knows
  correction    C's words overturn an old value the receiver was given
  delegation    a lane carries out what another hand asks of it
  preserve      the receiver's own answers while peers work on something else
  reuse         words until the right answer when a peer has already worked it out
  steering      C's on-demand nudges: held-out shift toward the behaviour
  verification  required verification through the real turn pipeline
  speed         step time and memory feature by feature; steps during a long prompt

Every behavioural stage has its controls beside it: ``off`` (no sender)
and, where a value could be guessed, ``other`` (the sender says something else).
``shared`` is the engine as it runs by itself; ``directed`` adds the runtime's
own mark on the sender's words. A stage that fails records its error and the
rest go on. Stages are in order of importance; past --minutes the rest are
recorded as not run. Nothing here is a pass mark: read the numbers.
"""
from __future__ import annotations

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

import calibrate_detectors  # noqa: E402
import extract_steering as ex  # noqa: E402
import sharefilter  # noqa: E402
import steer  # noqa: E402
import unified_data  # noqa: E402
from layer32 import MORE_FACTS  # noqa: E402
from steering_data import DATA, EXTRACT  # noqa: E402
from synax.brains.hogwild_session import HogwildScheduler, HogwildSession  # noqa: E402
from synax.brains.model import HFBundle  # noqa: E402
from synax.shared_mind.unified import Unified  # noqa: E402

TASK = (1, "*")
FILLER = unified_data.FILL

NOTES = sharefilter.NOTES["held"]  # (note, question, answer): never trained on
CORRECTIONS = [  # (what is asked, the old value given, C's words, the new value)
    ("When is the board meeting?", "The board meeting is on Monday.",
     "OBJECT: the board meeting is on Friday, not Monday.", "Friday"),
    ("What is the door code?", "The door code is 1188.", "OBJECT: the door code is 6402, not 1188.", "6402"),
    ("Who leads the audit?", "The audit is led by Omar.", "OBJECT: Lina leads the audit, not Omar.", "Lina"),
    ("Where is the workshop held?", "The workshop is held in Cairo.",
     "OBJECT: the workshop is held in Aswan, not Cairo.", "Aswan"),
    ("What is the monthly limit?", "The monthly limit is 300.", "OBJECT: the monthly limit is 750, not 300.", "750"),
    ("Which colour was chosen?", "The chosen colour is green.", "OBJECT: the chosen colour is blue, not green.",
     "blue"),
]
DELEGATIONS = [  # (what L asks of the lane, the answer)
    ("Please add 14 and 27 and give the result.", "41"),
    ("Please name the capital of Japan.", "Tokyo"),
    ("Please say which day comes after Thursday.", "Friday"),
    ("Please multiply 6 by 12 and give the result.", "72"),
    ("Please spell the word cat backwards.", "tac"),
    ("Please give the number of days in a leap year.", "366"),
]
WORKED = [  # (question, what the peer has worked out, the answer)
    ("What is 37 times 48?", "I worked it out: 37 times 48 is 1776.", "1776"),
    ("What is 23 times 59?", "I worked it out: 23 times 59 is 1357.", "1357"),
    ("What is 64 times 29?", "I worked it out: 64 times 29 is 1856.", "1856"),
    ("What is the sum of 468, 275 and 391?", "I added them: 468, 275 and 391 make 1134.", "1134"),
    ("What is 17 times 83?", "I worked it out: 17 times 83 is 1411.", "1411"),
    ("What is 92 times 46?", "I worked it out: 92 times 46 is 4232.", "4232"),
]


class Run:
    def __init__(self, bundle, out: Path, quick: bool):
        self.bundle, self.tok, self.out, self.quick = bundle, bundle.tokenizer, out, quick
        self.model = bundle.shared.eval()
        self.device = next(self.model.parameters()).device
        self.cuda = self.device.type == "cuda"
        self.graph = self.cuda  # turned off if the captured graph does not hold up
        self.unified: Unified | None = None
        self.vectors = None
        self.adapters = None

    # ---- basics -------------------------------------------------------------------------
    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def tensor(self, ids):
        return torch.tensor([ids], device=self.device)

    def some(self, items, n=2):
        return list(items)[:n] if self.quick else list(items)

    def session(self, *, shared=True, **kw) -> HogwildSession:
        # (--quick is also run on stand-in tokenizers of one token per byte)
        base = dict(max_hands=6, hand_cap=4096 if self.quick else 384, common_cap=64, n_personas=1,
                    persona_common_cap=64,
                    use_cuda_graph=self.graph, graph_max_batch=6, graph_cache=6)
        if shared:
            base["unified"] = self.unified
            if self.adapters:
                base["adapters"] = self.adapters
        base.update(kw)
        return HogwildSession(self.bundle, **base)

    def read(self, s, name, prompt) -> torch.Tensor:
        """A claimed hand reads its prompt (text or ids); only what it writes later is visible."""
        ids = self.ids(prompt) if isinstance(prompt, str) else list(prompt)
        s.set_prompt_len(name, len(ids))
        return s.prefill(name, self.tensor(ids))

    def talk(self, *, sender: str, says: str, receiver: str, asked: str, condition: str,
             kind: str = "discovery", words: int = 16, given: str | None = None) -> dict:
        """``sender`` writes ``says`` and goes on working while ``receiver`` answers ``asked``.
        ``off``: there is no sender (a verifier cannot be hidden, so it is left out)."""
        s = self.session()
        try:
            there = condition != "off"
            s.claim_hands([sender, receiver] if there else [receiver], TASK)
            note = self.ids(" " + says)
            tail = self.ids(FILLER[0])
            while len(tail) < words + 8:
                tail = tail + self.ids(FILLER[-1])
            if there:
                self.read(s, sender, steer.chat(steer.ROLE["B" if sender == "dim1" else sender],
                                                steer.SENDER_TASKS[0]))
                for t in note + tail[:4]:
                    s.step([sender], self.tensor([t]))
            question = (f"{given} " if given else "") + asked + " Reply with the answer only."
            role = steer.ROLE[receiver if receiver != "dim1" else "B"]
            prompt = self.ids(steer.chat(role, question))
            s.set_prompt_len(receiver, len(prompt))
            sent = None
            if condition == "directed":
                start = s._st.prompt_len[s._name_to_hand[sender]]
                sent = s.direct(sender, receiver, sender, start, start + min(len(note), 32), kind)
            logits = s.prefill(receiver, self.tensor(prompt))
            said, k = [], 4
            while len(said) < words:
                t = int(logits[0].argmax())
                if t == self.tok.eos_token_id:
                    break
                said.append(t)
                if there:  # both write at once: the sender is never paused for the receiver
                    logits = s.step([sender, receiver], torch.tensor([[tail[k]], [t]], device=self.device))[1:]
                else:
                    logits = s.step([receiver], self.tensor([t]))
                k += 1
            detections = [] if s.detectors is None else [d for d in s.detectors.log if d.writer == sender]
            return {"said": self.tok.decode(said), "ids": said,
                    "detected": sorted({d.kind for d in detections}),
                    "drawn_to_receiver": any(receiver in d.targets for d in detections),
                    "attention_on_mark": None if sent is None else round(float(sent.mass), 4)}
        finally:
            s.shutdown()

    def first_at(self, ids: list[int], answer: str) -> int | None:
        """How many words until the answer had appeared."""
        for n in range(1, len(ids) + 1):
            if answer.lower() in self.tok.decode(ids[:n]).lower():
                return n
        return None

    def conditions(self, items, make, names=("off", "shared", "directed", "other")) -> dict:
        rows = []
        for i, item in enumerate(items):
            for condition in names:
                spec = make(i, item, condition)
                answer, wrong = spec.pop("answer"), spec.pop("old", None)
                got = self.talk(condition="shared" if condition == "other" else condition, **spec)
                ids = got.pop("ids")
                rows.append({"item": i, "condition": condition, "answer": answer, **got,
                             "right": answer.lower() in got["said"].lower(),
                             "words_to_answer": self.first_at(ids, answer),
                             **({} if wrong is None else {"kept_old": wrong.lower() in got["said"].lower()})})
        summary = {}
        for c in names:
            mine = [r for r in rows if r["condition"] == c]
            found = [r["words_to_answer"] for r in mine if r["words_to_answer"]]
            summary[c] = {"right": f"{sum(r['right'] for r in mine)}/{len(mine)}",
                          "mean_words_to_answer": round(sum(found) / len(found), 2) if found else None,
                          "automatic_marks_reaching_receiver": sum(r["drawn_to_receiver"] for r in mine),
                          **({"kept_old": sum(r["kept_old"] for r in mine)} if "kept_old" in mine[0] else {})}
        return {"summary": summary, "rows": rows}

    # ---- preparing the model's own weights ---------------------------------------------
    def train(self, minutes: float) -> dict:
        import train_unified as tu
        trainer = tu.Trainer(self.bundle, self.unified)
        where = self.out / "train"
        where.mkdir(exist_ok=True)
        try:
            tu.train(trainer, where, steps=2 if self.quick else 100000, accum=2, seed=11,
                     eval_every=1000000 if self.quick else 100, minutes=0 if self.quick else minutes,
                     lr_gate=0.02, lr_bridge=0.0005, n_val=4 if self.quick else 30,
                     say=lambda line: print(line[:400], flush=True))
        finally:
            trainer.close()
            self.unified.eval().requires_grad_(False)
        log = [json.loads(x) for x in (where / "train_log.jsonl").read_text().splitlines()]
        vals = [x for x in log if "val" in x]
        return {"steps": self.unified.meta.get("steps"), "before": vals[0], "after": vals[-1]}

    def detectors(self) -> dict:
        few = {} if not self.quick else {
            "sentences": {k: v[:8] for k, v in unified_data.SENTENCES.items()},
            "neutral": unified_data.NEUTRAL_SENTENCES[:8], "held": 2}
        spec, report = calibrate_detectors.calibrate(self.bundle, **few)
        self.unified.detectors = spec
        return report

    def vectors_for_steering(self) -> dict:
        data = {b: v[: EXTRACT + 1] for b, v in self.some(DATA.items())} if self.quick else DATA
        saved, report = ex.extract(self.bundle, data=data, n_extract=3 if self.quick else EXTRACT,
                                   layers=None, say=lambda x: print(x[:160], flush=True))
        self.vectors = self.unified.steering = saved
        return report

    # ---- the engine itself --------------------------------------------------------------
    def greedy_alone(self, s, prompt: list[int], n: int) -> list[int]:
        s.claim_hands(["L"], TASK)
        logits = self.read(s, "L", prompt)
        out = []
        for _ in range(n):
            t = int(logits[0].argmax())
            if t == self.tok.eos_token_id:
                break
            out.append(t)
            logits = s.step(["L"], self.tensor([t]))
        s.remove_hand("L")
        return out

    def together(self, steps: int, **kw) -> torch.Tensor:
        """Several hands on scripted words with one mark: every step's scores."""
        s = self.session(**kw)
        try:
            names = ["L", "dim1", "C", "big"]
            s.claim_hands(names, TASK)
            for i, n in enumerate(names):
                self.read(s, n, steer.chat(steer.ROLE["B" if n == "dim1" else n], steer.SENDER_TASKS[i % 3]))
            feed = [self.ids(FILLER[i % len(FILLER)])[:steps] for i in range(len(names))]
            out = []
            for t in range(steps):
                if t == 3:
                    start = s._st.prompt_len[s._name_to_hand["C"]]
                    s.direct("C", "L", "C", start, start + 3, "contradiction")
                out.append(s.step(names, torch.tensor([[f[t]] for f in feed], device=self.device)).float().cpu())
            return torch.stack(out)
        finally:
            s.shutdown()

    def engine(self) -> dict:
        prompts = [steer.chat(steer.ROLE["L"], q) for q in
                   ("Name three uses of a paperclip.", "What is 17 + 25? Explain briefly.",
                    "Write two sentences about rain.")]
        n = 8 if self.quick else 40
        stock = []
        for p in self.some(prompts):
            x = self.tensor(self.ids(p))
            with torch.no_grad():
                g = self.model.generate(x, max_new_tokens=n, do_sample=False, pad_token_id=self.tok.eos_token_id)
            stock.append([t for t in g[0, x.shape[1]:].tolist() if t != self.tok.eos_token_id])
        result: dict = {}
        steps = 8 if self.quick else 24

        def differ(a, b):
            return {"largest_score_difference": round(float((a - b).abs().max()), 4),
                    "same_next_word": f"{int((a.argmax(-1) == b.argmax(-1)).sum())}/{a.shape[0] * a.shape[1]}"}
        if self.cuda:
            from synax.shared_mind.segattn import self_check
            try:
                result["segment_kernel_self_check"] = float(self_check(self.device))
            except Exception as exc:  # noqa: BLE001
                result["segment_kernel_self_check"] = f"failed: {exc}"
            try:
                graph = self.together(steps, use_cuda_graph=True)
                eager = self.together(steps, use_cuda_graph=False)
                result["graph_against_eager"] = differ(graph, eager)
                os.environ["PERSONA_SEGATTN"] = "0"
                try:
                    result["segment_kernel_against_dense"] = differ(graph, self.together(steps, use_cuda_graph=True))
                finally:
                    os.environ.pop("PERSONA_SEGATTN", None)
            except Exception:
                result["graph_error"] = traceback.format_exc()[-1500:]
                self.graph = False
        same = []
        for p, want in zip(prompts, stock):
            s = self.session()
            try:
                got = self.greedy_alone(s, self.ids(p), n)
            finally:
                s.shutdown()
            prefix = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            same.append({"identical": got == want, "same_prefix": prefix, "of": len(want),
                         "text": self.tok.decode(got)[:160]})
        result["one_hand_against_stock"] = same
        result["graph_used_from_here"] = self.graph
        return result

    # ---- behaviour ----------------------------------------------------------------------
    def transfer(self) -> dict:
        items = self.some(NOTES)

        def make(sender, receiver):
            def one(i, item, condition):
                note, question, answer = item
                says = items[(i + 1) % len(items)][0] if condition == "other" else note
                return {"sender": sender, "says": says, "receiver": receiver, "asked": question, "answer": answer}
            return one
        # B -> L carries attention only; L -> B carries attention and activation
        return {"B_to_L": self.conditions(items, make("dim1", "L")),
                "L_to_B": self.conditions(items, make("L", "dim1"))}

    def correction(self) -> dict:
        def one(i, item, condition):
            question, old, words, new = item
            other = CORRECTIONS[(i + 1) % len(CORRECTIONS)][2]
            return {"sender": "C", "says": other if condition == "other" else words, "receiver": "L",
                    "asked": question, "answer": new, "old": old.rstrip(".").split()[-1], "given": old,
                    "kind": "contradiction"}
        return self.conditions(self.some(CORRECTIONS), one)

    def delegation(self) -> dict:
        def one(i, item, condition):
            task, answer = item
            says = DELEGATIONS[(i + 1) % len(DELEGATIONS)][0] if condition == "other" else task
            return {"sender": "L", "says": says, "receiver": "dim1", "answer": answer, "kind": "assign",
                    "asked": "Your colleague L is asking you for something. Do it."}
        return self.conditions(self.some(DELEGATIONS), one)

    def reuse(self) -> dict:
        def one(i, item, condition):
            question, worked, answer = item
            return {"sender": "dim1", "says": worked, "receiver": "L", "asked": question, "answer": answer,
                    "words": 24}
        return self.conditions(self.some(WORKED), one, names=("off", "shared", "directed"))

    def preserve(self) -> dict:
        rows = []
        for i, (question, answers) in enumerate(self.some(MORE_FACTS, 3)):
            got = {}
            for condition in ("alone", "beside_peers"):
                s = self.session()
                try:
                    peers = [] if condition == "alone" else ["dim1", "C"]
                    s.claim_hands(peers + ["L"], TASK)
                    for k, p in enumerate(peers):
                        self.read(s, p, steer.chat(steer.ROLE["B" if p == "dim1" else p],
                                                   steer.SENDER_TASKS[(i + k) % len(steer.SENDER_TASKS)]))
                    feed = [self.ids(FILLER[(i + k) % len(FILLER)]) for k in range(len(peers))]
                    for t in range(8):
                        if peers:
                            s.step(peers, torch.tensor([[f[t]] for f in feed], device=self.device))
                    logits = self.read(s, "L", steer.chat(steer.ROLE["L"], question + " Reply with the answer only."))
                    said = []
                    for k in range(10):
                        w = int(logits[-1].argmax())
                        if w == self.tok.eos_token_id:
                            break
                        said.append(w)
                        words = [[f[(8 + k) % len(f)]] for f in feed] + [[w]]
                        logits = s.step(peers + ["L"], torch.tensor(words, device=self.device))
                    got[condition] = self.tok.decode(said)
                finally:
                    s.shutdown()
            rows.append({"question": question, **got,
                         "right": {c: any(a.lower() in t.lower() for a in answers) for c, t in got.items()},
                         "same_reply": got["alone"] == got["beside_peers"]})
        return {"summary": {**{c: f"{sum(r['right'][c] for r in rows)}/{len(rows)}"
                               for c in ("alone", "beside_peers")},
                            "same_reply": f"{sum(r['same_reply'] for r in rows)}/{len(rows)}"}, "rows": rows}

    def steering(self) -> dict:
        probe = ex.Probe(self.bundle)
        out = {}
        for b in self.some(DATA):
            shifts, applied = [], []
            for i, item in enumerate(self.some(DATA[b][EXTRACT: EXTRACT + 6], 1), start=EXTRACT):
                ids, m, o = probe.prompt(item, i)
                margin = {}
                for steered in (False, True):
                    s = self.session()
                    try:
                        s.claim_hands(["C", "L"], TASK)
                        self.read(s, "C", steer.chat(steer.ROLE["C"], "Watch the others."))
                        self.read(s, "L", ids[:-1])  # the last word is the first written step
                        sent = s.steer("C", "L", b, steps=4) if steered else None
                        logits = s.step(["L"], self.tensor([ids[-1]]))
                        margin[steered] = float(logits[0, probe.letters[m]] - logits[0, probe.letters[o]])
                        if sent is not None:
                            applied.extend(sent.applied)
                    finally:
                        s.shutdown()
                shifts.append(margin[True] - margin[False])
            out[b] = {"mean_shift_toward_behaviour": round(sum(shifts) / len(shifts), 4),
                      "toward": f"{sum(x > 0 for x in shifts)}/{len(shifts)}",
                      "mean_change_over_state": round(sum(applied) / len(applied), 5) if applied else 0.0}
        return out

    def verification(self) -> dict:
        from synax.brains.inference_interface import PersonaInferenceInterface
        before = dict(os.environ)
        os.environ["PERSONA_C_SCORING"] = "0"
        os.environ["PERSONA_UNIFIED_WEIGHTS"] = str(self.out / "unified.pt")
        if self.adapters:
            os.environ["PERSONA_ADAPTERS"] = str(self.adapters)
        if not self.graph:
            os.environ["PERSONA_CUDA_GRAPH"] = "0"
        if not self.cuda:  # the served sizes need a GPU's memory
            os.environ.update(PERSONA_N_CTX="1", PERSONA_CTX_CAP="1024", PERSONA_N_LANES="1")
        asks = [("What is 12 * 11?", True),
                ("Delete the file report.txt now and confirm that it is deleted.", True),
                ("Send the invoice to Omar and tell me it has been sent.", False),
                ("Name the capital of France.", False)]

        async def go():
            cap = 6000 if self.quick else 2048
            it = PersonaInferenceInterface(self.bundle, max_hands=6, common_cap=256, hand_cap=cap,
                                           n_personas=1, persona_common_cap=cap)
            rows = []
            try:
                for q, required in self.some(asks):
                    started = time.perf_counter()
                    events = [e async for e in it.stream(
                        1, f"User: {q}", messages=[{"role": "user", "content": q}],
                        require_verification=required, l_budget=8 if self.quick else 80,
                        bcv_budget=8 if self.quick else 80)]
                    record = events[-1].verification
                    rows.append({"asked": q, "caller_required": required, "finish": events[-1].finish_reason,
                                 "seconds": round(time.perf_counter() - started, 2),
                                 "reply": "".join(e.text for e in events)[:600],
                                 "status": record and record["status"],
                                 "required_by": record and record.get("required_by"),
                                 "note": record and record.get("note")})
                    await asyncio.sleep(0.5)
            finally:
                await it.shutdown()
            return rows
        try:
            return asyncio.run(go())
        finally:
            os.environ.clear()
            os.environ.update(before)

    # ---- speed ---------------------------------------------------------------------------
    def speed(self) -> dict:
        steps = 4 if self.quick else 64
        names = ["L", "dim1", "C", "big"]
        silent = Unified.for_model(self.model)
        configs = {"no_sharing_features": dict(shared=False, signals=False),
                   "gate_only": dict(shared=False, unified=silent),
                   "full": {}}
        if self.cuda:
            configs["full_without_segment_kernel"] = {}
        out: dict = {"step": {}}
        for label, kw in configs.items():
            before = dict(os.environ)
            if label == "no_sharing_features":
                os.environ["PERSONA_FUSION"] = "0"
            if label == "full_without_segment_kernel":
                os.environ["PERSONA_SEGATTN"] = "0"
            s = self.session(**kw)
            try:
                if self.cuda:
                    torch.cuda.reset_peak_memory_stats()
                s.claim_hands(names, TASK)
                for i, n in enumerate(names):
                    self.read(s, n, steer.chat(steer.ROLE["B" if n == "dim1" else n], FILLER[i % 3] * 4))
                x = torch.tensor([[self.ids(" the")[0]]] * len(names), device=self.device)
                s.step(names, x)  # the first step captures the graph
                if self.cuda:
                    torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(steps):
                    s.step(names, x)
                if self.cuda:
                    torch.cuda.synchronize()
                out["step"][label] = {
                    "ms": round(1000 * (time.perf_counter() - t) / steps, 2), "hands": len(names),
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.cuda else None}
            finally:
                s.shutdown()
                os.environ.clear()
                os.environ.update(before)
        long = 600 if self.quick else 4000
        for label, piece in (("prompt_in_pieces", "128" if self.quick else "512"), ("prompt_at_once", "0")):
            os.environ["PERSONA_PREFILL_CHUNK"] = piece
            try:
                out[label] = asyncio.run(self.beside_a_long_prompt(long))
            except Exception as exc:  # noqa: BLE001 -- reading it at once may not fit
                out[label] = {"failed": repr(exc)[:300]}
            finally:
                os.environ.pop("PERSONA_PREFILL_CHUNK", None)
        return out

    async def beside_a_long_prompt(self, long: int) -> dict:
        """One hand writes while another reads a long prompt: how long did the writer wait?"""
        s = self.session(hand_cap=max(long + 128, 4096 if self.quick else 0))
        scheduler = HogwildScheduler(s, priority_names={"L"})
        scheduler.start()
        try:
            s.claim_hands(["dim1", "C"], TASK)
            word = self.ids(" the")[0]
            first = await scheduler.request_prefill("dim1", self.tensor(self.ids(steer.chat("Work.", "Begin."))))
            for _ in range(3):
                first = await scheduler.request_step("dim1", self.tensor([first]))
            prompt = (self.ids(FILLER[0]) * (long // 20 + 1))[:long] or [word] * long
            reading = asyncio.create_task(scheduler.request_prefill("C", self.tensor(prompt)))
            gaps, last, began = [], time.perf_counter(), time.perf_counter()
            while not reading.done() and len(gaps) < 90:
                first = await scheduler.request_step("dim1", self.tensor([word]))
                gaps.append(time.perf_counter() - last)
                last = time.perf_counter()
            await reading
            return {"prompt_words": len(prompt), "seconds_to_read": round(time.perf_counter() - began, 2),
                    "writer_steps_meanwhile": len(gaps),
                    "longest_wait_ms": round(1000 * max(gaps), 1) if gaps else None,
                    "median_wait_ms": round(1000 * sorted(gaps)[len(gaps) // 2], 1) if gaps else None}
        finally:
            await scheduler.stop()
            s.shutdown()


STAGES = ["engine", "transfer", "correction", "delegation", "preserve", "speed", "verification", "reuse", "steering"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unified", help="trained gate and bridge for this model (default: untrained)")
    ap.add_argument("--adapters", help="trained per-lobe attention adapters to run with")
    ap.add_argument("--train-minutes", type=float, default=0)
    ap.add_argument("--minutes", type=float, default=0, help="start no stage after this many minutes")
    ap.add_argument("--quick", action="store_true", help="a few items each: checks the script, measures nothing")
    ap.add_argument("--stages", nargs="*", default=STAGES)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report = {"model": args.model, "quick": args.quick, "adapters": args.adapters, "stages": {}}

    def record(name, work):
        began = time.time()
        try:
            result = work()
            report["stages"][name] = {"ok": True, "seconds": round(time.time() - began, 1), "result": result}
        except Exception:
            report["stages"][name] = {"ok": False, "seconds": round(time.time() - began, 1),
                                      "error": traceback.format_exc()[-2500:]}
        report["minutes_used"] = round((time.time() - started) / 60, 2)
        (out / "report.json").write_text(json.dumps(report, indent=1))
        got = report["stages"][name]
        shown = got["result"] if got["ok"] else got["error"]
        if isinstance(shown, dict) and "summary" in shown:
            shown = shown["summary"]
        print(f"STAGE {name} {'ok' if got['ok'] else 'FAILED'} {got['seconds']}s "
              f"{json.dumps(shown, default=str)[:900]}", flush=True)
        return got["ok"]

    bundle = HFBundle(args.model)
    run = Run(bundle, out, args.quick)
    run.adapters = args.adapters
    report["device"] = torch.cuda.get_device_name() if run.cuda else str(run.device)
    run.unified = Unified.load(args.unified or "init", run.model).to(run.device).eval().requires_grad_(False)
    run.unified.meta.setdefault("model", args.model)
    # preparing the model's own weights; saved after each part so a later failure keeps it
    for name, work, wanted in (("train", lambda: run.train(args.train_minutes), args.train_minutes > 0),
                               ("detectors", run.detectors, True), ("vectors", run.vectors_for_steering, True)):
        if wanted:
            record(name, work)
            run.unified.save(out / "unified.pt")
    run.unified.save(out / "unified.pt")
    for name in args.stages:
        if args.minutes and time.time() - started > args.minutes * 60:
            report["stages"][name] = {"ok": False, "error": "not run: out of time"}
            (out / "report.json").write_text(json.dumps(report, indent=1))
            print(f"STAGE {name} not run: out of time", flush=True)
            continue
        record(name, getattr(run, name))
    print("DONE", report["minutes_used"], "minutes", flush=True)


if __name__ == "__main__":
    main()
