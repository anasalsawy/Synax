# Implementation progress

Last updated 2026-11-28. Pushed to `anasalsawy/Synax` (public, owner's choice). Not deployed. Nothing has run on a GPU or inside Cursor. One small real model has run on CPU (below).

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

## Mandate phases

| Phase | Status | Detail |
|---|---|---|
| 1 Baseline | Partial | No latency or memory baseline. |
| 2 Roles | Done on the box | Prompts and tool permissions for L, B, R, C, T. No host application here. |
| 3 B-R relationship | Done on CPU | Documents 7 and 8: attention open both ways, activation routes enforced in fusion and Crossing, both channels tested apart. GPU paths unverified. |
| 4 Shared cognition, dialogue | Partial | Sharing kept within the boundary. No typed objection channel; no test of semantic influence with a real model. |
| 5 Verification, steering | Partial | Lane verifier and runtime record; steering not evaluated. |
| 6 Concurrency | Partial | Concurrent lanes, duplicate suppression per response, cancellation, waiting for slots. Only paused lanes survive a restart. |
| 7 Feature matrix | Started | MISSING.md is the inventory. |
| 8 Remove obsolete | Done for this tree | Except one unused path inside the attention engine. |
| 9 Cursor adapter | Partial | Chat Completions with streaming, tool calls and results tested in process. Responses API absent. |
| 10 Deploy | Blocked | No RunPod access from the build session. |
| 11 Verify in Cursor | Not started | Context caps are a likely blocker. |
| 12 Handoff | Not started | |

## Next

0. Owner's decisions on README section 8.
1. Real model on the serverless GPU service (go-ahead given 2026-11-28): do L, B lanes and big Rs
   write their blocks, are calls valid, is output coherent over long multi-turn sessions?
2. Size context and hand caps for Cursor requests.
3. Import from MISSING.md in the owner's order, adapted to this design. The product needs the host
   application and accounts first.

## Learning for every lobe (Learning and Weight Updates spec, docs/manual)
- Role adapters: `SharedAttention` holds fixed per-row adapter banks (slot 0 = none); a hand uses the adapter of its
  (persona, lobe). Updates are in-place copies under the session lock, so captured graphs stay valid. The old
  process-wide weight merge (`LiveWeights`) is removed.
- `Learner` trains one lineage per (persona, role) for L, B and R: policy loss -advantage x log p (advantage = reward -
  the role's recent average), per-role gate, install for that persona's role only, checkpoints with optimizer state,
  step and sha256, `restore` after restart. C's scores of L, B and each big R each become a lesson for their own role.
- Run (CPU): tests/test_role_adapters.py 4 passed (adapter reaches only its persona and lobe; two personas hold
  different adapters at once; clearing restores baseline; base weights unchanged); tests/test_learning.py per-role gate
  passed on the real Qwen3-0.6B (L, B, R all promoted, poisoned R refused, reload identical, step continues);
  full suite 151 passed + the one Recorder test updated and rerun passing. CUDA-graph/Triton paths not run (no GPU).
- Not built from the spec: communication loss and gradient-ownership tests, C trained on external ground truth,
  unseen-task proofs, separate loss coefficients, off-worker durable checkpoint storage, learner not switched on in
  server.py (needs the trainer on the GPU host; requires your approval for GPU spend).

## Independent lifecycles (aligned with Synx 4bbd0d2)
- `InferenceInterface.stream` is now a reader of a background coordinator: the reply ends when L has spoken every word,
  with or without tools. B, R, r, C keep going; a call issued after the reply is held (`_outbox`) and comes with the
  next request. A client disconnect no longer cancels the work. L holds the reply only if it writes `<needs_result/>`
  or the caller set tool_choice=required (a stated dependency).
- Not yet in synax: one standing L with task-routing tags (`<to_task>`, `<cancel_task>`), durable outbox across
  restart, temporal memory, shared batched stepper. Scripted tests (test_cognition) mark L as needing the result where
  they check the call protocol; they are mechanism tests, not natural behaviour.
- Run: br_boundary 14, brain_mind 6, cognition 25, global_sharing 1, learning 1, neural_routes 97, role_adapters 4,
  server 5 (each file separately).
