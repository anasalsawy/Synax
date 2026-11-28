# Implementation progress

Last updated 2026-11-28. Not deployed. Nothing has run on a GPU, a trained model or inside Cursor.

## This repository

Started 2026-11-28 with a clean history from `sawii-persona` commit `6a930de` (branch
`arch/interdependent-cognition`), taking only what the architecture runs on. What was left behind
and what behaves differently: [../MISSING.md](../MISSING.md).

New in the move: `server.py` (replaces the Modal file's server), `serverless.py`, `auth.py`, a
self-contained lane database, `/start_lane` on the big R engine, model and prompt code split out of
the old worker module.

## Test record

TESTROW

The tests run production code on a tiny random model with scripted words. They show wiring and
boundaries, not model behaviour or GPU behaviour. `docker build` has not been run on this tree.

CHECKROW

## Mandate phases

| Phase | Status | Detail |
|---|---|---|
| 1 Baseline | Partial | No latency or memory baseline. |
| 2 Roles | Done on the box | Prompts and tool permissions for L, B, R, C, T. No host application here. |
| 3 B-R boundary | Done on CPU | Attention, history, fusion and Crossing; non-interference and cross-persona tests. GPU paths unverified. |
| 4 Shared cognition, dialogue | Partial | Sharing kept within the boundary. No typed objection channel; no test of semantic influence with a real model. |
| 5 Verification, steering | Partial | Lane verifier and runtime record; steering not evaluated. |
| 6 Concurrency | Partial | Concurrent lanes, duplicate suppression per response, cancellation, waiting for slots. Only paused lanes survive a restart. |
| 7 Feature matrix | Started | MISSING.md is the inventory. |
| 8 Remove obsolete | Done for this tree | Except one unused path inside the attention engine. |
| 9 Cursor adapter | Partial | Chat Completions with streaming, tool calls and results tested in process. Responses API absent. |
| 10 Deploy | Not started | |
| 11 Verify in Cursor | Not started | Context caps are a likely blocker. |
| 12 Handoff | Not started | |

## Next

0. Owner's answer: may R read the mind's attention (document 5 vs documents 1 and 3)?
1. Real model on the approved GPU service (needs the owner's go-ahead): do L, B lanes and big Rs
   write their blocks, are calls valid, is output coherent over long multi-turn sessions?
2. Size context and hand caps for Cursor requests.
3. Import from MISSING.md in the owner's order, adapted to this design. The product needs the host
   application and accounts first.
