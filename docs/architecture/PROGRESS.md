# Implementation progress

Last updated 2026-12-01. `anasalsawy/Synax` is public (owner's choice); the newest work is local and
not pushed. Production is unchanged. The unified engine had one short 32B GPU check (below).

## This repository

Started 2026-11-28 with a clean history from `sawii-persona` commit `6a930de` (branch
`arch/interdependent-cognition`), taking only what the architecture runs on. What was left behind
and what behaves differently: [../MISSING.md](../MISSING.md).

New in the move: `server.py` (replaces the Modal file's server), `serverless.py`, `auth.py`, a
self-contained lane database, `/start_lane` on the big R engine, model and prompt code split out of
the old worker module.

## Test record

| Run | Result |
|---|---|
| Fresh clone of commit `b15218f`, old package blocked from import, CPU, `pytest -n 4 --timeout 400` | 47 passed in 227.98 s |
| Import of server, serverless, engine, adapter and auth from that clone | no `sawii_persona` module loaded |
| Fresh clone from GitHub at `5b1316c` (code identical to `b15218f`), same command | 47 passed in 235.22 s; SHA256SUMS OK |
| Working tree with documents 7 and 8 applied, CPU, `pytest -n 4 --timeout 400` | 147 passed, 1 failed in 534.22 s: a 6 s test wait was too short under load (passed 3 of 3 alone); wait raised to 30 s |
| Same tree after that change, `pytest -n 2 --timeout 400` | 148 passed in 425.04 s; `persona_check` 21 wired, 1 not wired, 4 missing |

The tests run production code on a tiny random model with scripted words. They show wiring and
boundaries, not model behaviour or GPU behaviour. `docker build` has not been run on this tree.

`tools/persona_check.py`: 21 wired, 1 code but not wired (V screen and C constraints inputs),
4 missing (host application, interrupt, voice calls, initiative).

## Real-model run, 2026-11-28 (CPU)

Code `f9dbeaf` behind its own HTTP server, tool calls really executed in a local folder, one 8-turn
session. Model Qwen3-0.6B, **not** the target 32B; 2 cores; loaded in bf16, hash embedder, reduced
size limits (harness settings, no code change).

| Run | Tool calls | Turns done correctly | Time per request |
|---|---|---|---|
| A: as the code is (model thinking on) | 0 | 0 of 8 | 44-171 s |
| B: thinking switched off by the harness | 3, all `list_files`, valid and executed | 0 of 8 | 14-147 s |
| Control: same model alone, no Synax, thinking off | 1 (`write_file`, invented content) | 2 of 8 | 4-10 s |

- Wrong service secret: 401.
- B: one B `<assign>` opened an R lane, its big R called the tool, and the result returned. No
  `<b_lane>` and no `<spawn>` was written in either run.
- Defect: with a thinking model, L's raw `<think>` text reaches the user (run A).
- Defect or model weakness, not yet separated: L repeated one earlier answer across turns, and in
  run B claimed `summary.txt` had been created when it had not. C objected on later turns but
  nothing stopped the claim.
- Memory search results injected into B repeated earlier wrong answers back to it.

## GPU run, 2026-11-28 (RunPod serverless, the target model)

Code `d105d42`, `Qwen/Qwen3-VL-32B-Instruct-FP8` on a 96 GB Blackwell, default size limits, one
8-turn session with tools really executed. Ready 126 s after the first request. Wrong secret: 401.

| Requests | Tool calls | Turns done correctly | Time per request |
|---|---|---|---|
| 14 | 10 (9 succeeded, 1 malformed expression) | 1 of 8 | 17-60 s |

- Defect: replies are garbled and repeat themselves; L writes `[execution called ...]` as text
  instead of speaking about the result.
- Defect: turns 6 and 7 ended with `hand step is too long; raise hand_cap`.
- `summary.txt` was written with the right deadline and total, one turn late.

**Cause of the garbling** (one-boot diagnostic, same commit and model, greedy, 48 words):

| Path | L's answer |
|---|---|
| Stock model | clean |
| Engine, L alone: eager, CUDA graph + segment attention, CUDA graph dense | identical to stock |
| Attention shared among L, B, C | clean, wording shifts |
| Activation sharing added (eager and CUDA graph) | broken: C's arithmetic appears in L's and B's text |

The parameter-free activation mix (scale 0.35 at layers 3, 5, 7) corrupts this model's output.
The same code on Qwen3-0.6B on CPU did not show it. The deployment still runs with it on; turning
it off (`PERSONA_FUSION=0`) or changing it is the owner's decision.

## Comprehension training, 2026-11-28 (new, `training/`)

Per-lobe adapters trained on the 32B model on GPU: held-out 22.8% untrained to 78.8% trained
(22.8% with channels closed). Attention comprehension learned. Activation was not validly tested: the
episodes asked it to carry information, while document 7 gives it influence and steering. Adapters
are not loaded by the live engine. Details: `training/README.md`.
Earlier CPU runs on a 0.6B model were pipeline checks only; the owner has since asked for real
model GPU training only, with no simulation runs.

## Activation influence run 1, 2026-11-29 (GPU, $0.46 of the approved $1)

Forbidden routes and scale 0 inject nothing (exactly equal outputs). Allowed routes change the
receiver, but no steering toward the sender's stance shows above unrelated-sender noise at 0.05,
0.15 or 0.35; 0.35 damages free text. Small sample (3 decision scenarios). Next step for activation
is the owner's decision: change where and what is injected (e.g. middle layers) and measure again
before training. Details: `training/README.md`.

## Activation at every layer, 2026-11-29 (not pushed, not deployed; GPU $1.54 of a $2 cap)

`LiveFusion` mixes at all 64 layers (the owner's instruction); 156 repository tests passed. At the
unchanged default scale 0.35 this destroys output (replies become the sender's words), so it must not
be deployed at that scale. 0.10 steers but still damages; 0.03 and 0.01 are clean and do not steer.
Crossing at 0.03 steered without copying on one route; its damage is unmeasured. Details:
`training/README.md`. Waiting on the owner: scale, and replacing the softmax weighting with a small
fixed share.

## Alternating-layer activation sharing, 2026-11-29 (test only; GPU $2.29 of a $3 cap)

Tables and limits in `training/README.md`. Alternating shared/solo layers (final 1, 4 or 8 solo) did not remove the
damage: at equal dose, influence, paragraph likelihood, reasoning and sender-word leakage were about the same as
continuous sharing; latency overhead roughly halved; retention was higher only at a dose that breaks output. No
configuration passed the criteria. Engine code, defaults and deployment unchanged; no training. The combined
continuous run attempted first never started (no worker, $0) and is covered by phase 2 here. Not decided: any
change to scale, schedule or injection method. RunPod balance after: $2.11.

## Differential injection, CPU preparation, 2026-11-29 (test only; no GPU spend)

`training/steer.py`: one middle-layer push; attention vs conventional, differential and
differential with receiver length kept. 168 tests passed (steering, B-R boundary, neural routes,
cognition). On Qwen3-0.6B the attention baseline collapses (matches an unpatched reference, so not
an engine fault), so the attention comparison needs the 32B. With attention closed, differential
passed the criteria weakly and conventional did not (`training/README.md`). GPU launcher prepared,
waiting for the owner's approval. Production unchanged, nothing pushed.

## Layer-32 experiment, 2026-11-29 (GPU, $1.03 of a $1.90 cap, stopped early)

`training/layer32.py` (README section, `training/results/layer32-lite-gpu.json`). On the 32B, nothing
shared: reasoning 6/8, facts 8/8. Persona-wide attention with senders thinking live: 0/8 and 1/8, with
looping, echo and task takeover, for related and unrelated senders alike. Activation at layer 32 could
not be judged on that reference. 66 harness tests, and 209 with the boundary, routing, cognition and
comprehension suites, pass on CPU. Endpoint restored; production unchanged; no training.

Open, owner's decision: how a lobe is to tell its peers' thinking from its own context (engine
framing, or adapters trained on live concurrent thinking), before further activation tests.

## Four configurations A-D, prepared 2026-11-30 (CPU only; no GPU spend)
- A attention only; B + activation at layer 32; C + all layers; D + layers 0-31. Code, scenarios, training,
  live-engine adapter loading and evaluation in `training/` (see its README). `tests/test_four.py` 20 passed;
  all entry points ran on a tiny random model. Deployed server unchanged.
- Estimate $16-28 (expected about $21); balance about $1.04. **Waiting for owner approval.**
- Open owner decisions: activation blend and strength (engine blend carries almost nothing at middle
  layers); closing attention to one sender in activation-only items; growing the 10 GB volume.

## Neural communication, phases 1-6, 2026-11-30 (CPU only; no GPU spend)

What is built, its switches and its measured limits: `neural_communication.md`. All new parts are off
by default. 343 tests pass (before the last change to `training/validate_live.py`, which no test
imports). `tools/persona_check.py`: 21 wired, 1 code not wired, 4 missing, as before this work.
On Qwen3-0.6B: steering vectors move a forced choice on 6 of 7 behaviours (requirement at chance);
live information transfer 0/6 in every condition; sender-derived steering has almost no effect.
Nothing is validated on the 32B, nothing trained for the peer reader, nothing deployed or pushed.

Waiting for the owner: GPU approval to run `training/validate_live.py` on the 32B (no training);
approval for any training; the number of comparison configurations (four on record, five mentioned);
whether the B and R steering routes and C-only strong steering are as intended.

## Unified engine, 2026-11-30 (CPU only; no GPU spend; local, not pushed)

Owner's instructions: `source/09-unified-architecture.md`, `source/10-performance-requirements.md`.
Parts, defaults and limits: `neural_communication.md`.

- Built: learned gate and bridge at every layer in the live engine and the training forward; automatic
  detectors and their calibration; the gate, directed attention and coverage inside the segment
  kernel; one offer per sender and layer; prompts read in pieces between steps; verification beside
  the reply; one validation script (`training/validate_unified.py`).
- Served defaults changed: continuous sharing, C's `VERIFY:` lines, automatic recovery nudges and 16
  mark slots are on.
- Found and fixed while testing: an out-of-memory kill of CPU training when run beside the tests;
  three faults in the validation script (hidden-verifier control, model name, hand sizes).

Training of the gate and bridge on Qwen3-0.6B (CPU, 125 steps, 40 minutes, held-out validation set):

| Task | Untrained | Trained |
|---|---|---|
| Fact passed from another hand | 5/12 | 12/12 |
| Own answers kept beside peers | 4/9 | 6/9 |
| Correction taken from C | 0/6 | 1/6 |
| Disposition influence | 3/3 | 2/3 |

Training forward only; correction and influence are not working at this size and length. Detectors on
the same model, 8 held-out sentences per kind: contradiction 5/8, requirement 8/8, discovery 8/8,
with 0, 2 and 1 false alarms in 27.

## Finished, labelled thoughts, 2026-11-30 night (CPU only; no GPU spend; local, not pushed)

Owner: "Implement whatever does what I need to the best of states without adding latency", with one
speaking lobe, silent workers and several thinking lanes sharing one task taken into account.
Every lobe now reads finished, labelled pieces by default (`neural_communication.md` has the design,
the table and what is not shown). Qwen3-0.6B: own answers 10/12 and 8/12 (nothing shared 11/12,
9/12), shared facts 8/8 and 8/8. Trained gate or bridge weights were trained on live reading.
Activation: the bridge stays silent untrained; nothing was removed.
Full suite on this tree (CPU, `pytest -n 2 --timeout 400`, without `test_validate_unified.py`):
408 passed, 1 failed in 632 s; the failure (a test that builds the attention object by hand) was
fixed and its file and the framing tests re-run, 14 passed. A deadlock found on the way (framing text
encoded under a lock already held) is fixed. `persona_check`: 21 wired, 1 code not wired, 4 missing
(its priority check now follows the scheduler's new function). Step time on Qwen3-0.6B with three
hands: 167 ms with framing, 173 ms without (20 steps, CPU). `training/validate_unified.py` does not
turn framing on yet.

## One 32B check of finished, labelled thoughts, 2026-12-01 (GPU; approved, hard stop $1)

`training/framing32.py` on the serverless endpoint, public commit `d105d42` with the local source laid
over it; endpoint restored to its main template afterwards. 10.1 minutes of measuring, no failed
part. Cost $0.68 (balance $1.01 to $0.33). Raw: `training/results/framing-gpu-32b-run1.json` and
`.log.txt`. The speaking lobe, beside two
peers writing about other work:

| Same questions | Own knowledge | Fact only a peer holds | Reasoning |
|---|---|---|---|
| Nothing shared (8 of each) | 8/8 | 0/8 | 6/8 |
| Nothing shared, the 4 of each also asked below | 4/4 | 0/4 | 3/4 |
| Finished, labelled pieces | 4/4 | 4/4 | 3/4 |
| Earlier live reading, limited (1 of each) | 1/1 | 1/1 | 1/1 |

Time ran out at 4 of each for the new way; the last row is too small to compare anything.

Problems found:

- Fused segment kernel failed its self-check on the GPU (differs from dense by 0.0033) and the dense
  path ran instead, everywhere.
- The served 8-turn session completed **one** turn. Its two requests took 69.8 s and 84.0 s (list the
  files); the second turn was cut off by the time budget. Ledger: two R lanes did the same task, a
  duplicate call was refused, replies repeated text, the verifier objected before the result existed.
  No unshared session ran beside it, so the cause is not isolated. CUDA graph on, framing on.
- Latency is not shown to be unchanged: one reasoning question took 49 s with the new way and 19 s
  with the old (single pair, order not controlled).

Not measured: lanes dividing one task, workers' tool use with sharing, activation influence.

## Middle-band activation with final layers solo, 2026-12-01 (CPU only)

`training/midlayer.py`, Qwen3-0.6B (28 layers), attention on every layer as finished, labelled pieces;
activation in layers 8-19 only, 4 own and 4 peer-fact questions, 8 influence pairs, one run. Only
C -> L reaches the speaker. Raw: `training/results/midlayer-cpu-qwen3_0.6b.json` and
`midlayer-shaped-cpu-qwen3_0.6b.json`.

| Activation | Own | Peer fact | Speaker state moved | Influence shift (mean, positive) |
|---|---|---|---|---|
| none | 4/4 | 4/4 | 0 | 0.01, 4/8 |
| engine mixing, all layers | 2/4 | 1/4 | not recorded | 0.28, 4/8 |
| engine mixing, 8-19 | 4/4 | 4/4 | 0.008% (2 replies re-run) | 0.01, 4/8 |
| reshaped sender, 8-19, 0.05 | 2/4 | 4/4 | 5% | 0.32, 5/8 |
| reshaped sender, 8-19, 0.15 | 0/4 | 0/4 | 15% | 2.48, 5/8 |

The band keeps answers because the mixing hardly reaches the speaker. Reshaping (sender's usual state
and the receiver's direction removed, length fixed) damaged answers at 0.05 and destroyed them at
0.15 with eight solo layers after the band; signs of the shift are mixed. Not tried: a trained
translation of the sender's signal.

## Served-path latency traced, 2026-12-01 (CPU; no GPU spend)

1. The segment kernel's self-check failed on the GPU (0.0033). Cause, by reproduction: Triton rounds
   float32 products to TF32 on NVIDIA by default; TF32 truncation on the check's data gives 0.0042,
   and the interpreter (full precision) passes. The kernel now asks for `tf32x3`, then `ieee`.
2. The fallback then replayed a CUDA graph on the dense path, which scores every reserved slot:
   114,620 with served limits against about 300 in use. Tiny model, 4 hands, CPU: 205 ms a step
   against 16 ms step-by-step; planning 24 ms with framing, 7 ms without (0.3-1.5 ms on the kernel
   path, framing or not). Without the kernel no graph is built now.

Not verified on a GPU: that the kernel now passes there, its speed with the new precision, and the
served time per turn. Still adding time and unchanged: a required reply waits for the verifier, and
lanes duplicated one task in the 2026-12-01 session.

## Papers read, one-time graft reproduced, 2026-12-01 (CPU; no GPU spend)

Findings and table: neural_communication.md, "What the papers establish". The published graft did
not transfer a fact on the 0.6B model (0/16); with the sender told the question it did (5/8, wrong
sender 0/8) and unrelated grafts broke the receiver's own answers. Engine unchanged. Open, owner's
choice: train the receiver-aware reader (needs data and compute; never trained on 32B).

## C watches every lobe and flags it live, 2026-12-02 (CPU)

C's budget now equals the longest speech, so it watches for as long as L can speak. Its prompt tells
it to read every other lobe's words as they are written and flag a fault with `OBJECT:` naming whose
work. A flag now reaches every generating hand: directed attention (C may direct L, B, R, r, V), a
line in each B lane's and each big R's inbox, and a sentence in every lobe's prompt to reconsider.
The saved `reconsider` steering vector (CAA, Qwen3-0.6B, `/home/claude/steer_out/qwen3_0.6b.pt`) is
sent as one bounded nudge with each flag (`neural.nudge`), the only use of activation sharing; it
needs PERSONA_STEERING set and a vector file made on the served model. Tests: br_boundary,
neural_routes, steering, authority, signals, verification, cognition pass. Not measured: whether a
flag changes what a real model writes, and no 32B vector exists (extraction needs GPU approval).

## Mandate phases

| Phase | Status | Detail |
|---|---|---|
| 1 Baseline | Partial | No latency or memory baseline. |
| 2 Roles | Done on the box | Prompts and tool permissions for L, B, R, C, T. No host application here. |
| 3 B-R relationship | Done on CPU | Documents 7 and 8: attention open both ways, activation routes enforced in fusion and Crossing, both channels tested apart. GPU decode paths match stock output with one hand; activation sharing corrupts the 32B output. |
| 4 Shared cognition, dialogue | Partial | Sharing kept within the boundary. No typed objection channel; no test of semantic influence with a real model. |
| 5 Verification, steering | Partial | Lane verifier and runtime record; steering not evaluated. |
| 6 Concurrency | Partial | Concurrent lanes, duplicate suppression per response, cancellation, waiting for slots. Only paused lanes survive a restart. |
| 7 Feature matrix | Started | MISSING.md is the inventory. |
| 8 Remove obsolete | Done for this tree | Except one unused path inside the attention engine. |
| 9 Cursor adapter | Partial | Chat Completions with streaming, tool calls and results tested in process. Responses API absent. |
| 10 Deploy | Partial | Serverless endpoint deployed and reachable; the model test failed (above). |
| 11 Verify in Cursor | Not started | Context caps are a likely blocker. |
| 12 Handoff | Not started | |

## Next

0. Owner's choice: find why the served turn is slow (kernel self-check, duplicate lanes, verifier
   timing). The first two can start on CPU; a GPU rerun needs new approval and money.
1. Decide from its numbers what ships; nothing is deployed before it.
2. Size context and hand caps for Cursor requests.
3. Import from MISSING.md in the owner's order, adapted to this design. The product needs the host
   application and accounts first.
4. Owner's decisions on README section 8.
