# Not in this repository (yet)

Compared with `anasalsawy/sawii-persona` (branch `arch/interdependent-cognition`, commit `6a930de`).
That repository is untouched and remains the source for anything brought over. Nothing below is
declared unwanted: each item waits to be imported, adapted to the architecture, or dropped by the
owner's decision.

## A. The running product needs these

Without a host application this box only answers API calls.

| Part | In sawii-persona | What it gave |
|---|---|---|
| Host application | `mind.py`, `api/`, `kernel/`, `inference_lanes.py`, `thinking_lanes.py`, `llm.py`, `config.py`, `store.py` | the Companion app: the turn pipeline, its HTTP API, forwarding to this box. **It still runs the old design** and needs converting, not copying. |
| Accounts and sessions | `identity.py`, `gateway/auth.py`, `gateway/personas.py`, `gateway/db.py`, `gateway/routes.py`, `gateway/middleware.py`, `profiles.py`, `bootstrap.py`, `cli.py` | who a user is. This box calls it at `/internal/resolve_persona`; **user keys do not work until a host serves that**. |
| Web, desktop and phone interfaces | `web/`, `ui/`, `companion-runtime/`, `persona_host_sdk/` | what people see and use |
| Hands and tools on the user's side | `hands.py`, `computer.py`, `desktop.py`, `gateway/computer/`, `gateway/browser/`, `perception.py`, `plugins.py`, `products.py`, `lanes/`, `channels/` | browser, computer and channel execution |
| Host tool and lane contracts | `host_delegation.py`, `host_lanes.py`, `cursor_bridge.py`, `live_commands.py`, `link.py` | external agents, Cursor subagent receipts, live steering commands |

## B. Features of the mind not on the box

| Part | In sawii-persona | Note |
|---|---|---|
| Voice and calls | `voice/`, `voice-module/`, `llm_tinker.py` | no audio on the box |
| Initiative, sleep, learning of habits | `life/` | Persona does not speak first here |
| Long-term memory pipeline | `memory/`, `context.py`, `embedder.py`, `gemini_embedding.py`, `deepinfra_embedding.py`, `kv_sessions.py` | the box has its own log, embeddings and B's two boards (`brain/`); recall, layers and evaporation are not here |
| Boards and project state | `project_board.py`, `conversation_board.py`, `picture.py`, `picture_board.py`, `sketch_graph.py`, `project_orientation.py`, `shared_timeline.py`, `execution_blueprint.py` | the lane "task board" fields went with them |
| Emotion, sense of time | `emotion.py`, `timesense.py` | the box adds only a time note |
| Documents and knowledge files | `documents.py`, `knowledge.py` | |
| Second-opinion and meter lobes | `brains/{adjutant,consults,live,meter,observer,prompts,rememberer,verifier,voice_a,memory_cache}.py` | old-design lobes of the Companion path; C on the box replaces the verifying role only |
| Scholar project | `scholar/` | |
| V's screen and C's constraints inputs | (never connected) | the turn accepts `v_fact` and `c_fact`; no route fills them |
| Observability | `trace.py`, `subsystems.py`, `testing/` | the box keeps an in-memory lane record and C's score file |

## C. Training and operations

| Part | In sawii-persona |
|---|---|
| Training and dataset preparation | `training_bundle.py`, `*_training.py`, `connected_policy.py`, `decision_map.py`, `tajweed_training.py`, `scripts/`, `data/`, `prompts/`, `experiments/`, `benchmarks/`, `Dockerfile.train` |
| CI, releases, probes | `.github/workflows/` (none copied, so nothing builds or deploys on push) |
| Other containers and hosting | `Dockerfile`, `Dockerfile.ci`, `Dockerfile.hands`, `docker-compose.yml`, `training/{packet_serve,idle_guard,box_restart}`, Modal deployment and diagnostics |
| Third-party code | `vendor/` |

## D. Left out because the architecture replaces it

Not planned for import: the earlier R-lane engine (fixed hand counts, splitter, conclusion hand,
redundancy cue, "Alice/Bob" worker prompts), `batched_workers.py` and the simulated workers in
`local_workers.py`, `unified_session.py` and `remote_unified_session.py`, the `/legacy_*` routes,
the lock-step group runner, `memory_bridge.py` and the remote memory classes, and their tests.

## E. Behaviour that differs from sawii-persona

- The package is `synax` (was `sawii_persona`). Environment variable names are unchanged.
- Lane records are in their own `lanes.db`. In the old code, creating a lane on a box with no
  persona rows failed with `FOREIGN KEY constraint failed` (reproduced on CPU). Old lane rows are
  not read; B's memory (`mind.db`) keeps its format.
- `/start_lane` and `x-sawii-lane: R` open a lane led by a big R. `n_hands`, `variant` and
  `splitter` are ignored, `hands_per_lane_max` is no longer returned, `PERSONA_R_WORKERS` is gone,
  and `/start_lane` returns before the lane has hand slots.
- Control blocks are removed from what `/collect_lane` and the lane reply return.
- No built-in fallback address for the host: `SAWII_RAILWAY_INTERNAL_URL` must be set to accept
  user keys.
- One default model everywhere, `Qwen/Qwen3-VL-32B-Instruct-FP8` (the Modal path defaulted to
  `Qwen/Qwen3-14B`).
- `shared_mind/attention.py` and `sharing_policy.py` still carry a path for tasks without a persona
  that nothing here uses. It is inside the tensor engine and was not cut without a GPU run.
