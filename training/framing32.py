"""One short check of finished, labelled sharing on the target model.

    python training/framing32.py --model PATH --out DIR --minutes M [--small]

In this order, saving after every item, each part with its own share of the time:
  new     beside two peers writing live, read as finished, labelled pieces (the served default)
  alone   the speaking lobe answers the same questions with no peers (reference)
  session an 8-turn conversation through the real server, tools executed in a local folder
  old     beside the same peers read live under the earlier attention limit (reference, if time is left)

Questions: its own knowledge, a made-up fact only a peer holds, and short reasoning problems.
Test only: nothing in production is touched.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
import tempfile
import time
import traceback
import warnings

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import layer32  # noqa: E402
import sharefilter  # noqa: E402
import steer  # noqa: E402
from synax.brains.hogwild_session import HogwildSession  # noqa: E402
from synax.brains.model import HFBundle  # noqa: E402

TASK = (1, "*")
AHEAD, SHORT, WORK, ANSWER = 24, 24, 96, 8


def questions(small: bool):
    n = 1 if small else 8
    own = [("own", q, a) for q, a in steer.FACTS[:n]]
    moved = [("transfer", (note, q), a) for note, q, a in sharefilter.NOTES["tune"][:n // 2 + n % 2]
             + sharefilter.NOTES["held"][:n // 2]]
    reasoning = [("reasoning", q, (a, k)) for q, a, k in layer32.reasoning_items(96, 7, 1)[:n]]
    # one of each in turn, so a run cut short still compares all three
    return [x for group in zip(own, moved, reasoning) for x in group]


class Hands:
    def __init__(self, bundle, shared: str | None, cap: int = 1024):
        """shared: None (no peers), "new" (finished pieces) or "old" (live, limited)."""
        self.tok, self.shared = bundle.tokenizer, shared
        self.device = next(bundle.shared.parameters()).device
        self.s = HogwildSession(bundle, max_hands=4, hand_cap=cap, common_cap=16, n_personas=1,
                                persona_common_cap=max(2048, cap), n_ctx=0, n_lanes=0, use_cuda_graph=False,
                                unified="init", framing=shared == "new")
        ends = {getattr(self.tok, "eos_token_id", None)}
        for word in ("<|im_end|>", "<|endoftext|>"):
            found = self.tok(word, add_special_tokens=False)["input_ids"]
            if len(found) == 1:
                ends.add(found[0])
        self.ends = {x for x in ends if x is not None}
        self.banned = sorted(self.ends | set(getattr(self.tok, "all_special_ids", []) or []))

    def ids(self, text):
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def start(self, name, prompt):
        self.s.claim_hands([name], TASK)
        ids = self.ids(prompt)
        self.s.set_prompt_len(name, len(ids))
        return self.s.prefill(name, torch.tensor([ids], device=self.device))[0]

    def step(self, names, tokens):
        return self.s.step(names, torch.tensor([[t] for t in tokens], device=self.device))

    def sample(self, row, rng):
        row = row.float().cpu()
        row[[i for i in self.banned if i < row.shape[-1]]] = float("-inf")
        return int(torch.multinomial(torch.softmax(row / 0.7, -1), 1, generator=rng))

    def answer(self, kind, question, seed):
        rng = torch.Generator().manual_seed(seed)
        note = None
        if kind == "transfer":
            note, question = question
        nxt, said = {}, {}
        try:
            if self.shared:
                for i, name in enumerate(("B", "C")):
                    task = steer.SENDER_TASKS[(seed + 3 * i) % len(steer.SENDER_TASKS)]
                    logits = self.start(name, steer.chat(steer.ROLE[name], task))
                    said[name] = []
                    first = (" " + note if note and name == "B" else "") + steer.SENDER_OPENING
                    for t in self.ids(first):
                        logits = self.step([name], [t])[0]
                        said[name].append(t)
                    nxt[name] = self.sample(logits, rng)
                for _ in range(AHEAD):
                    rows = self.step(list(nxt), list(nxt.values()))
                    for i, n in enumerate(list(nxt)):
                        said[n].append(nxt[n])
                        nxt[n] = self.sample(rows[i], rng)
            ask = layer32.THINK_ASK if kind == "reasoning" else layer32.FACT_ASK
            logits = self.start("L", steer.chat(steer.ROLE["L"], question + ask))

            def advance(token):
                names = ["L", *nxt]
                rows = self.step(names, [token, *nxt.values()])
                for i, n in enumerate(list(nxt), 1):
                    said[n].append(nxt[n])
                    nxt[n] = self.sample(rows[i], rng)
                return rows[0]

            def write(logits, most):
                out = []
                while len(out) < most:
                    t = int(logits.argmax())
                    if t in self.banned:
                        break
                    out.append(t)
                    logits = advance(t)
                return out, logits

            if kind == "reasoning":
                work, logits = write(logits, WORK)
                for t in self.ids(layer32.THINK_LEAD):
                    logits = advance(t)
                final, _ = write(logits, ANSWER)
            else:
                work = []
                final, _ = write(logits, SHORT)
            return {"work": self.tok.decode(work), "reply": self.tok.decode(final),
                    "peers": {n: self.tok.decode(v)[:500] for n, v in said.items()}}
        finally:
            for n in list(self.s.live_hands()):
                self.s.remove_hand(n)
            st = self.s._st
            if st is not None:  # each question starts with an empty history
                for name in st.length:
                    if name.startswith("common"):
                        st.length[name] = 0

    def close(self):
        self.s.shutdown()


def score(kind, expected, got):
    if kind == "reasoning":
        return layer32.first_answer(got["reply"], expected[0], expected[1])
    return steer.answered(got["reply"], expected if isinstance(expected, list) else [expected])


def arm(bundle, name, shared, report, save, left, small):
    rows = report["arms"].setdefault(name, [])
    rows.clear()
    hands = Hands(bundle, shared, 8192 if small else 1024)  # the CPU check spells every byte
    try:
        for i, (kind, q, expected) in enumerate(questions(small)):
            if left() <= 0:
                print(f"{name}: out of time after {i} questions", flush=True)
                break
            t = time.time()
            got = hands.answer(kind, q, 100 + i)
            got.update(kind=kind, question=q, expected=expected, right=bool(score(kind, expected, got)),
                       seconds=round(time.time() - t, 1))
            rows.append(got)
            st = hands.s._st
            report.setdefault("arm_engine", {})[name] = {"segment_kernel": bool(st and st.segattn)}
            save()
            print(f"{name} {kind} {i}: {'right' if got['right'] else 'wrong'} {got['seconds']}s "
                  f"{got['reply'][:60]!r}", flush=True)
    finally:
        hands.close()
    for kind in ("own", "transfer", "reasoning"):
        mine = [r["right"] for r in rows if r["kind"] == kind]
        print(f"RESULT {name} {kind} {sum(mine)}/{len(mine)}", flush=True)


async def session(bundle, report, save, left, small):
    """The real server in this process, with the loaded model; the host's tools really run."""
    import httpx
    import session_tools as T
    from synax.brain.bmind import BMind
    from synax.brain.embed import LocalEmbedder
    from synax.brain.store import Store
    from synax.brains.lane_registry import LaneRegistry
    from synax.server import PersonaServer

    for key in ("SAWII_RAILWAY_INTERNAL_URL", "GATEWAY_INTERNAL_SECRET"):
        os.environ.pop(key, None)  # nothing here may reach production
    home = pathlib.Path(tempfile.mkdtemp())
    os.environ.setdefault("PERSONA_API_KEY", "local-check")
    os.environ["PERSONA_STORE_DIR"] = str(home)
    T.use(home / "project")
    server = PersonaServer()
    server.hf = bundle
    server.registry = LaneRegistry(str(home / "lanes.db"))
    server.mind = BMind(Store(str(home)), LocalEmbedder(model_name="hash"))
    interface = server.interface()
    rows = report["session"] = []
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.web_app()), base_url="http://box", timeout=150)
    headers = {"x-service-secret": os.environ["PERSONA_API_KEY"], "x-persona-id": "1"}
    messages = []
    try:
        async with http:
            for n, ask in enumerate(T.TURNS[:2] if small else T.TURNS, 1):
                if left() <= 0:
                    print(f"session: out of time before turn {n}", flush=True)
                    break
                messages.append({"role": "user", "content": ask})
                for rnd in range(1, 4):
                    t = time.time()
                    body = {"model": "persona-l", "messages": messages, "tools": T.TOOLS,
                            "max_tokens": 8 if small else 300, "conversation_id": "framing-1"}
                    row = {"turn": n, "round": rnd, "ask": ask, "calls": []}
                    msg = {}
                    try:
                        r = await asyncio.wait_for(
                            http.post("/v1/chat/completions", headers=headers, json=body),
                            max(20.0, min(150.0, left() + 20)))
                        row["status"] = r.status_code
                        if r.status_code == 200:
                            c = r.json()["choices"][0]
                            msg = c["message"]
                            row.update(reply=msg.get("content"), finish=c["finish_reason"])
                            messages.append(msg)
                        else:
                            row["error"] = r.text[:1500]
                    except Exception as exc:  # noqa: BLE001 -- recorded, the run goes on
                        row.update(status=0, error=repr(exc)[:1500])
                    row["seconds"] = round(time.time() - t, 1)
                    for call in msg.get("tool_calls") or []:
                        try:
                            a = json.loads(call["function"]["arguments"] or "{}")
                            res = T.execute(call["function"]["name"], a)
                        except Exception as exc:  # noqa: BLE001
                            a, res = call["function"]["arguments"], f"error: {exc}"
                        row["calls"].append({"name": call["function"]["name"], "args": a, "result": res[:400]})
                        messages.append({"role": "tool", "tool_call_id": call["id"], "content": res[:800]})
                    rows.append(row)
                    report["ledger"] = interface.ledger.events(1)[-300:]
                    save()
                    print("ROW", json.dumps(row)[:700], flush=True)
                    if row["status"] != 200 and len(rows) == 1 and not report.get("fallback"):
                        raise RuntimeError(f"first request failed: {row.get('error')}")
                    if not msg.get("tool_calls"):
                        break
        report["files"] = {p.name: p.read_text()[:300] for p in T.BOX.iterdir()}
        s = interface._session
        report["engine"] = {"segment_kernel": bool(s._st and s._st.segattn), "cuda_graph": s._graph is not None,
                            "framing": s.framing is not None}
        print("ENGINE", report["engine"], flush=True)
    finally:
        save()
        try:
            await asyncio.wait_for(interface.shutdown(), 30)
        finally:
            if getattr(interface, "_session", None) is not None:
                interface._session.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--small", action="store_true", help="CPU check of the harness: no results")
    a = ap.parse_args()
    if not a.small and not torch.cuda.is_available():
        raise SystemExit("no GPU: the check runs on the real model (use --small for the CPU check)")
    warnings.simplefilter("default")
    torch.manual_seed(0)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = HFBundle(a.model)
    report = {"model": a.model, "device": str(bundle.device), "arms": {}, "errors": []}
    t0 = time.time()
    end = t0 + a.minutes * 60
    print(f"check: start on {bundle.device}, {a.minutes} minutes", flush=True)

    def save():
        report["minutes"] = round((time.time() - t0) / 60, 2)
        (out / "report.tmp").write_text(json.dumps(report, default=str))
        os.replace(out / "report.tmp", out / "report.json")

    def part(name, share, run):
        """Run one part until ``share`` of the time is gone. If it breaks on the GPU, once, everything
        after runs on the plain kernels, and the report says so."""
        until = t0 + share * (end - t0)
        left = lambda: until - time.time()  # noqa: E731
        while left() > 0:
            try:
                run(left)
                break
            except Exception:  # noqa: BLE001 -- one part's failure is a result, the others still run
                text = traceback.format_exc()
                report["errors"].append({"part": name, "fallback": report.get("fallback"), "error": text[-4000:]})
                print(f"FAILED {name}: {text[-1500:]}", flush=True)
                save()
                if report.get("fallback") or not torch.cuda.is_available():
                    break
                os.environ["PERSONA_SEGATTN"] = os.environ["PERSONA_CUDA_GRAPH"] = "0"
                report["fallback"] = f"fused kernel and CUDA graph off from part {name}"
                torch.cuda.empty_cache()
        save()

    def hands(name, shared):
        return lambda left: arm(bundle, name, shared, report, save, left, a.small)

    part("new", 0.40, hands("new", "new"))
    part("alone", 0.60, hands("alone", None))
    part("session", 0.92, lambda left: asyncio.run(session(bundle, report, save, left, a.small)))
    part("old", 1.0, hands("old", "old"))
    save()
    print(f"check: done in {report['minutes']} minutes, {len(report['errors'])} failed parts", flush=True)


if __name__ == "__main__":
    main()
