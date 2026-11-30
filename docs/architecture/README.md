# Persona: the Interdependent Cognitive Architecture

**Read this before changing roles, prompts, sharing, tools or lanes.** It is the working
reference for the approved design. The owner's documents are kept verbatim in
[`source/`](source/) (checksums in `source/SHA256SUMS`); progress and test results are in
[`PROGRESS.md`](PROGRESS.md).

## 1. Order of authority

1. The owner's latest instruction.
   Most recent: [`source/09-unified-architecture.md`](source/09-unified-architecture.md) (2026-11-30:
   one engine with continuous attention and activation sharing, directed communication, steering, C's
   authority, verification and automatic detection; the definitive target) and
   [`source/10-performance-requirements.md`](source/10-performance-requirements.md) (2026-11-30: seven
   mandatory speed requirements). Their state is in [`neural_communication.md`](neural_communication.md).
   On sharing routes: [`source/08-br-amendment.md`](source/08-br-amendment.md) (2026-11-28:
   B and R share attention both ways, no activation injection between them), then
   [`source/07-neural-communication.md`](source/07-neural-communication.md) (activation routes; its
   B-R attention restriction is superseded by 08).
2. [`source/05-dynamic-lane-allocation.md`](source/05-dynamic-lane-allocation.md) (2026-11-28, the
   newest of documents 1-5): who decides how many lanes and workers there are, and that this is authority, not
   isolation. It overrides anything older on those two points (B opening its own lanes, a fixed
   number of workers, lanes private from one another).
3. [`source/02-distributed-cognitive-capacity.md`](source/02-distributed-cognitive-capacity.md).
   Its spawning rule replaces the B rule in document 1, and it withdraws the earlier
   dependency-driven proposal: do not prescribe how the model reasons.
4. [`source/01-laws-and-external-contract.md`](source/01-laws-and-external-contract.md) for everything else.
5. [`source/03-implementation-mandate.md`](source/03-implementation-mandate.md): how the work is done and
   when it is finished.
6. [`source/04-piar-proposal.md`](source/04-piar-proposal.md): a **proposal**. Only C's scoring and its
   record exist. Nothing changes model weights, and nothing may without a frozen baseline, held-out
   validation and rollback.

Older text in `sawii-persona` that disagrees is superseded; it was not brought into this repository.

[`source/06-synax-master-architecture.pdf`](source/06-synax-master-architecture.pdf) (the revised
Synax book, 2026-11-28) states the intended design; its chapter 6 on connectivity matches document 7,
and its B-R attention exception is superseded by document 8. Remaining differences between the code
and the book are listed in section 8; each waits for the owner's decision, because the book says an
architectural law changes only with the owner's explicit approval.

## 2. Who decides what

| Level | Decides | How it is written | Considers |
|---|---|---|---|
| L | how many B lanes, and what each is responsible for | `<b_lane name="..">` (never spoken) | nature, complexity, intellectual demands |
| each B lane | how many big R lanes it engages (ordinarily one) | `<assign name="..">`, one R lane per task name | whether further operational distribution helps |
| each big R | how many small r workers | `<spawn>` | concurrency, time, resources, dependencies, accuracy |

- Nothing fixes a number. Work waits for hand slots; a runaway guard (`PERSONA_SPAWN_BREAKER`)
  logs when it trips.
- B is always present and holds the whole objective; the B lanes L opens are further ones.
- A `<b_lane>` written by any B lane opens nothing and is recorded. A `<spawn>` written by a worker
  reaches its big R as a request.
- C verifies work while it runs and afterwards scores each allocation (L, each B lane, each big R
  round). Each hears its own last score. Scores are appended to `c_scores.jsonl`.

| Part | Law |
|---|---|
| L | The only public speaker. Never executes. Never waits for B, R or C to start speaking. |
| B lanes | Own objective, strategy and intent. Cannot act on the outside world. |
| R (big R and small r) | The only executors. Receive a bounded assignment. May question or object, never redefine the objective. Concurrent where it can be, sequential where it must be. |
| C | Verifies coverage, concurrency, boundaries, intent and facts; objects; does not take over strategy. |
| V | Perception. |
| Runtime | Allocates resources; records what actually happened. |
| API | Translation only. One model on the outside, never the internal brain. |

## 3. Sharing, and the B-R relationship

**B and R read each other's thinking. Neither can steer the other's activations. B decides strategy
and cannot act; R acts, decides how, and may challenge.**

The one rule is `shared_mind/sharing_policy` (`can_attend`, `can_inject`), asked by attention layout,
layer fusion and Crossing. The engine enforces it. The two channels are decided and tested separately.

**Attention** (access): open to every lobe, lane and worker of one persona, live and finished.
Role instructions stay private to the hand that was given them. Nothing crosses personas.

**Activation injection** (direct influence): closed unless listed here.

| Sender | May steer |
|---|---|
| L | B (and B lanes) |
| B, B lanes | other B |
| big R | other big Rs in any lane; its own lane's workers |
| small r | workers of its own lane |
| C (turn verifier, lane verifiers, judge) | L, B, R, r, V |
| V | nobody |
| E (embedder) | nothing: it has no hand (proposed in document 7, unconfirmed) |

- No activation route joins B and R or r, in either direction. C receives none. V receives only from C.
- A pathway added mid-run takes its lobe's routes from its name; an unrecognised name gets no route
  in either channel.
- A relay of permitted routes still carries influence: one big R reaches another lane's workers
  through that lane's big R. Attention is influence too.
- Explicit dialogue stays beside the neural channels: B's `<assign>` (new work or a correction into a
  running big R), R's `OBJECT:` / `CLARIFY:` lines into the B lane that gave the work, C's objections
  into B, each lane verifier's into its big R. Neither side waits for the other.

**Continuous sharing** (on in the served runtime; details in
[`neural_communication.md`](neural_communication.md)). At every layer, a learned gate bounds how much of
a hand's attention goes to words that are not its own, and a learned bridge carries a bounded change
along the activation routes above. The bridge replaces the fixed mix of `shared_mind/fusion`, which
remains for sessions without it. Neither widens a route, and nobody writes a message for either.

**Directed attention, automatic detection and steering on demand:**

- `can_direct`: who may draw whose attention to a span it can already read. L to B; C to L, B, R, r
  and V; B to L, B, R and r; R to L, B, R and its own workers; workers within their lane. V directs
  nobody and nothing directs C. The B, R and r rows are this build's choice, awaiting the owner.
- Steering requests use the activation routes above and no others. Strong steering and the validated
  override are C's alone (a build choice); other routes carry nudges.

What a big R is *told* is still its assignment and its own receipts. What it can *attend to* is the
whole mind, including B's words and the stored conversation once it enters history.

## 4. A turn

1. The adapter passes messages, `tools`, `tool_choice` and a conversation key to
   `PersonaInferenceInterface.stream`.
2. L, B, C and V start together on one stored copy of the conversation. Only L's words are streamed.
   Only R hands are shown tool definitions. The caller's `max_tokens` bounds speech;
   `<b_lane>` blocks have extra room.
3. Each `<b_lane>` L closes opens a B lane at once.
4. Each `<assign>` a B lane closes opens (or continues) that lane's R lane: a big R and a verifier,
   told the assignment only. Each `<spawn>` the big R closes starts a worker.
5. A `<tool_call>` written by an R hand leaves through `CallGate`: tool offered, arguments parse,
   identical call not already sent. Two lanes needing the same call share one id.
6. With tools, the response ends when L has spoken, the B lanes have finished deciding and the R
   rounds given work here have finished. Without tools it does not wait for the B lanes L opened.
7. The host runs the tool. Its result goes to the lane that issued the call, which continues without
   waiting for B. Call ids link lanes to a conversation even without a conversation id.
8. After the reply C scores the allocations, one unseen hand at a time.

## 5. Code map

| Concern | Where |
|---|---|
| Sharing rules (both channels) | `src/synax/shared_mind/sharing_policy.py` |
| Attention, lane history regions | `shared_mind/attention.py`, fused kernel `shared_mind/segattn.py` |
| Continuous sharing: gate, bridge, weights file | `shared_mind/unified.py`, `shared_mind/bridge_live.py` |
| Automatic detection | `shared_mind/detectors.py`, `training/calibrate_detectors.py` |
| Training and the one GPU validation | `training/train_unified.py`, `training/validate_unified.py` |
| Activation fusion, Crossing | `shared_mind/fusion.py`, `brains/crossing.py` |
| Hand slots | `brains/hogwild_session.py` |
| Control blocks, call gate, lane state, runtime record, laws | `brains/cognition.py` |
| Role prompts, who sees tools | `brains/prompts.py` |
| Model loading | `brains/model.py` |
| Turn, B lanes, R lanes, admission | `brains/inference_interface.py` |
| One R round: big R, workers, verifier | `brains/big_r.py` |
| C's scores | `brains/scoring.py` |
| External API | `adapters/openai_adapter.py`, `server.py`, `auth.py` |
| Lane records | `brains/lane_registry.py` |
| B's memory on the box | `brain/` |
| Serverless worker | `serverless.py`, `Dockerfile` |
| Proof of the B-R relationship | `tests/test_br_boundary.py` |
| Proof of every route | `tests/test_neural_routes.py`, `tests/test_global_sharing_contract.py` |
| Proof of the turn flow | `tests/test_cognition.py` |
| Proof of the HTTP server | `tests/test_server.py` |
| Static wiring check | `tools/persona_check.py` |
| Trained adapters, peer reader, signals, steering, C's authority | `shared_mind/` `lobe_adapters`, `peer_reader`, `signals`, `steering`, `authority` |
| Runtime signals, verification | `brains/neural.py`, `brains/verification.py` |

Settings (environment): `PERSONA_MAX_HANDS` 14, `PERSONA_HAND_CAP` 2048, `PERSONA_CTX_CAP` 8192,
`PERSONA_N_CTX` 4, `PERSONA_N_LANES` (default half the hands, at least 4), `PERSONA_LANE_CAP`,
`PERSONA_LANE_BUDGET` 600, `PERSONA_ADMIT_TIMEOUT` 300 s, `PERSONA_SPAWN_BREAKER` 64,
`PERSONA_L_ALLOCATION_BUDGET` 400, `PERSONA_C_SCORING` 1, `PERSONA_SCORE_BUDGET` 200,
`PERSONA_SCORE_LOG`, `PERSONA_FUSION` 1, `PERSONA_SEGATTN`, `PERSONA_STORE_DIR`,
`PERSONA_UNIFIED_MODEL`, `PERSONA_UNIFIED` 1, `PERSONA_UNIFIED_WEIGHTS` (untrained without it),
`PERSONA_PEER_FRAMING` 1, `PERSONA_LIVE_LOBES` (none),
`PERSONA_N_PINS` 16, `PERSONA_AUTO_STEER` and `PERSONA_VERIFICATION` (1 with continuous sharing),
`PERSONA_CUDA_GRAPH` 1, `PERSONA_PREFILL_CHUNK` 512.

## 6. Decisions taken where sources conflict or are silent (owner may overrule)

| Question | Taken |
|---|---|
| Documents 1-2: B opens its own thinking lanes. Document 5: L decides | L only. B's spawning rule is now L's instruction. |
| Is the standing B one of "the B lanes"? | Yes, always present with the whole objective; L decides the further ones. |
| May a worker start workers? | No; it asks its big R. |
| "All share attention" vs. R gets bounded context | Document 8: attention is open both ways. R's prompt still holds only its lane's work. |
| C's after-turn judge and B's board-editing pass | Private observers: they read the mind, nobody reads them. |
| L calls tools (old code, old docs) vs. R only | R only. |
| A second conversation silently became an R lane (old adapter) | Removed; every chat gets L. |
| `x-sawii-lane: R` and `/start_lane` | Without tools: an R lane led by a big R, the request text being its assignment. With tools, the chat route runs a normal turn. |
| `tool_choice` requires a call but B assigned nothing | The person's latest message becomes the assignment. This is the one path where R receives the user's own words unfiltered by B. |

## 7. Not done, or not proven

Nothing here has run on a GPU, a trained model or inside Cursor.

- **Whether the real model writes `<b_lane>`, `<assign>` and `<spawn>` blocks, and allocates well, is
  unverified.** If no B lane writes an assignment, no tool is called.
- L allocates while it is already answering, so a B lane opened late, or in a turn without tools, may
  not shape that reply.
- Every hand now attends to the whole persona, execution included. Memory and speed of that on a GPU
  are unmeasured; one many-hand CPU test got noticeably slower under parallel load.
- A challenge R writes after the B lane that gave the work (and B itself) has finished is recorded but
  not heard live; B has no extra pass to answer it, unlike a big R.
- The current turn's conversation enters R's view only once the first mind hand finishes.
- C's scoring costs up to one extra generation per allocation after every turn, including L's on a
  simple turn. `PERSONA_C_SCORING=0` turns it off.
- Scores change prompts only (each hears its last one). No weight updates.
- CUDA graph and Triton paths have not been run with the new lane regions.
- `PERSONA_HAND_CAP` 2048 and `PERSONA_CTX_CAP` 8192 are probably too small for
  Cursor-sized requests.
- With 14 hand slots a turn takes 4 and every B lane, big R, worker, verifier and judge takes one more;
  work beyond that waits.
- Under a full hand pool L can be made to wait for a running lane, against its law.
- Lane state, call ids and the runtime record are in memory and are lost on restart.
- Identical calls are deduplicated within one response only.
- The gate checks that a tool was offered; approval of a call is left to the host.
- B lanes see the same conversation plus L's note. Per-lane context retrieval and
  relevance-weighted sharing (document 2) are not built.
- A lane report that contains no call may not be spoken by L in the same response.
- The host application is not in this repository and is not converted ([MISSING](../MISSING.md)).
- Responses API, structured outputs, audio interfaces: not added or not verified.
- Continuous sharing, directed attention, detection and steering are built and tested on CPU only;
  none is validated on the target model ([`neural_communication.md`](neural_communication.md)).
  Mandate phases 7-12: not done.

## 8. Where the code differs from the Synax book

| Topic | Book | Code today | State |
|---|---|---|---|
| Who opens thinking lanes | B distributes substantive dimensions into lanes, recursively (B-01, P03) | Only L opens B lanes (document 5, settled by the owner) | Book to be updated |
| Small r workers | Three per task is the established default, not a maximum (chapters 4 and 8) | No number; the big R decides (owner, 2026-11-28, settled) | Book to be updated |
| R thinking lanes | A third expansion dimension, separate from sessions and workers (P08) | Not built | Missing |
| Effects | Effect ledger, reconciliation of unknown outcomes (chapter 8) | Identical calls deduplicated within one response | Partial |
| Boards and durable state | Conversation Board, Execution Blueprint, Execution Sketchpad; state survives workers (chapter 10, P14) | B's two boards and the log; lane state is lost on restart | Partial |
| Learning | Validated adapter updates with rollback (chapter 12, P12) | Scores are recorded and read back; no weight updates | Missing |
| External interface | Chat Completions and Responses, structured outputs, audio through its own interface (chapter 13) | Chat Completions | Partial |
| Applications | Four native surfaces complete real tasks (chapter 15) | None in this repository | Missing |

