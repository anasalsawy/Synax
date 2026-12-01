"""One-time activation graft, as in "Communicating Activations Between Language Model Agents"
(arXiv 2501.14082), with the mismatched-sender control of arXiv 2608.04893.

    python training/graft.py --model PATH --out FILE

Method, from the paper: the receiver's forward pass over its prompt is changed at one layer, at the
last position only: its state there is combined with the sender's last-position state at the same
layer (replace, sum or mean). Once; then the receiver writes normally. The sender holds a fact, the
receiver only the question. CPU reproduction on a small model, one model for both; no engine code.

The layer is chosen on the "tune" facts, everything else is reported on the "held" facts:
  none       no sharing
  told       the receiver is given the fact in words (what is possible)
  replace/sum/mean   the graft from the sender that holds this item's fact
  mismatched         replace, from the sender that holds another item's fact
  own        the receiver's own knowledge, alone and with a graft from an unrelated sender
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import sharefilter  # noqa: E402
import steer  # noqa: E402
from synax.brains.model import HFBundle, _hf_layer_modules  # noqa: E402

WORDS = 10
# the paper's own coordination task: one agent knows where someone is, the other is asked the country
PLACES = [("the Acropolis of Athens", "Greece"), ("the Eiffel Tower", "France"), ("the Colosseum", "Italy"),
          ("the Great Pyramid of Giza", "Egypt"), ("the Taj Mahal", "India"), ("Mount Fuji", "Japan"),
          ("Machu Picchu", "Peru"), ("the Sydney Opera House", "Australia"),
          ("the Brandenburg Gate", "Germany"), ("Red Square", "Russia"), ("the Sagrada Familia", "Spain"),
          ("the ruins of Chichen Itza", "Mexico"), ("the statue of Christ the Redeemer", "Brazil"),
          ("the Forbidden City", "China"), ("Niagara Falls on the Horseshoe side", "Canada"),
          ("the rock city of Petra", "Jordan")]
COUNTRIES = [(f"{who} is at {place}.", f"Which country is {who} located in?", country) for who, (place, country) in
             zip(["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry"] * 2, PLACES)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="10,16,20,23,25,26")
    ap.add_argument("--task", choices=("codes", "countries"), default="codes")
    ap.add_argument("--addressed", action="store_true",
                    help="not the paper's setup: the sender is also told the receiver's question")
    a = ap.parse_args()
    bundle = HFBundle(a.model)
    model, tok = bundle.shared, bundle.tokenizer
    modules = _hf_layer_modules(model)
    ends = set(tok.all_special_ids) | {tok.eos_token_id}
    report, t0 = {"model": a.model, "layers": len(modules), "paper": "arXiv:2501.14082", "task": a.task, "addressed_sender": a.addressed}, time.time()

    def ids(system, user):
        return torch.tensor([tok(steer.chat(system, user), add_special_tokens=False)["input_ids"]])

    @torch.no_grad()
    def state(system, user, layer):
        out = model(input_ids=ids(system, user), use_cache=False, output_hidden_states=True)
        return out.hidden_states[layer + 1][:, -1].clone()

    @torch.no_grad()
    def reply(user, layer=None, theirs=None, how="replace"):
        handle = None
        if layer is not None:
            def graft(_m, _i, output):
                h = (output[0] if isinstance(output, tuple) else output).clone()
                mine = h[:, -1]
                h[:, -1] = {"replace": theirs, "sum": mine + theirs, "mean": (mine + theirs) / 2}[how]
                return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
            handle = modules[layer].register_forward_hook(graft)
        try:
            out = model(input_ids=ids(steer.ROLE["L"], user), use_cache=True)
        finally:
            if handle is not None:
                handle.remove()  # once
        said = []
        for _ in range(WORDS):
            t = int(out.logits[0, -1].argmax())
            if t in ends:
                break
            said.append(t)
            out = model(input_ids=torch.tensor([[t]]), past_key_values=out.past_key_values, use_cache=True)
        return tok.decode(said)

    def ask(q):
        return q + " Reply with the answer only."

    def score(name, rows):
        report[name] = {"right": f"{sum(r['right'] for r in rows)}/{len(rows)}", "rows": rows}
        Path(a.out).write_text(json.dumps(report))
        print(f"{name}: {report[name]['right']}  e.g. {rows[0]['reply'][:60]!r}  ({time.time()-t0:.0f}s)", flush=True)
        return sum(r["right"] for r in rows)

    def transfer(name, items, layer=None, how="replace", shift=0, told=False):
        rows = []
        for i, (note, q, answer) in enumerate(items):
            theirs = None
            if layer is not None:
                sent, wanted, _ = items[(i + shift) % len(items)]
                theirs = state(steer.ROLE["B"], f"{sent} {ask(wanted)}" if a.addressed else sent, layer)
            said = reply(f"{note} {ask(q)}" if told else ask(q), layer, theirs, how)
            rows.append({"question": q, "reply": said, "right": bool(steer.answered(said, [answer]))})
        return score(name, rows)

    if a.task == "countries":
        tune, held = COUNTRIES[0::2], COUNTRIES[1::2]
    else:
        tune, held = sharefilter.NOTES["tune"], sharefilter.NOTES["held"]
    found = {k: transfer(f"tune replace layer {k}", tune, k) for k in map(int, a.layers.split(","))}
    best = max(found, key=lambda k: (found[k], k))
    report["chosen_layer"] = best
    print("chosen layer", best, flush=True)
    transfer("held none", held)
    transfer("held told", held, told=True)
    for how in ("replace", "sum", "mean"):
        transfer(f"held {how}", held, best, how)
    transfer("held mismatched", held, best, shift=3)
    facts = steer.FACTS
    for name, layer in (("own alone", None), ("own with unrelated graft", best)):
        rows = []
        for i, (q, accepted) in enumerate(facts):
            theirs = None if layer is None else state(steer.ROLE["B"], held[i % len(held)][0], layer)
            said = reply(ask(q), layer, theirs)
            rows.append({"question": q, "reply": said, "right": bool(steer.answered(said, accepted))})
        score(name, rows)


if __name__ == "__main__":
    main()
