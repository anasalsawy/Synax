# Neural communication: what is built, how to turn it on, what is proven

Built 2026-11-30 from the owner's instruction of that date. Everything new is **off by default**;
with no setting the engine behaves as before. Nothing here has run on the target model except where
a line says so, and nothing is deployed.

## Parts

| Part | Where | Turn on | State |
|---|---|---|---|
| Trained per-lobe attention adapters (run 1) | `shared_mind/lobe_adapters` | `PERSONA_ADAPTERS=file` (`PERSONA_ADAPTER_LOBES`) | Engine equals the training forward on CPU. The trained file is on the RunPod volume; not loaded live yet. |
| Receiver-aware peer reading | `shared_mind/peer_reader` | `PERSONA_PEER_READER=file` | Built, untrained on any real model. Untrained it adds nothing. |
| Directed attention, retention, retry, coverage | `shared_mind/signals` | `PERSONA_SIGNALS=1` | Mechanics on CPU. |
| Signals from lobes' own words | `brains/neural` | with signals | L's `<b_lane>` to the new lane; C's `OBJECT:` to B and L; a lane verifier's to its big R; a big R's `OBJECT:`/`CLARIFY:` to B. B has no automatic trigger. |
| Activation steering on demand | `shared_mind/steering` | `PERSONA_STEERING=vectors.pt` | Mechanics on CPU; vectors measured on Qwen3-0.6B only. |
| C's authority, levels 0-4 | `shared_mind/authority` | with signals / steering | Mechanics on CPU. No override is validated, so level 4 is refused. |
| Automatic recovery nudges | `authority.automatic` | `PERSONA_AUTO_STEER=1` | A rule on measured attention, not C's judgement. |
| Level 5: verification in L's reply | `brains/verification` | request field `sawii_require_verification` or header `x-sawii-require-verification: 1`; `PERSONA_VERIFICATION=1` lets C ask with a `VERIFY:` line | Through the real runtime with scripted words. |

## Receiver-aware peer reading

Synax's own adaptation, not a reproduction of a published system. From Cache-to-Cache
(arXiv 2510.03215; thu-nics/C2C, Apache-2.0): a learned projection of a sender's keys and values and
a gate, beside the receiver's own attention. From Latent Cache Flow (arXiv 2605.22863; no released
code, and the paper states a patent is pending) and XKV (arXiv 2608.20617; no code or licence
found): a shared low-rank channel, receiver-conditioned queries and zero-initialised outputs. LCF's
summary slots and XKV's pooled joint memory are not built. Senders never enter the receiver's own
softmax. With a reader loaded, the segmented attention kernel is off; the speed cost is unmeasured.

## Directed attention

`HogwildSession.direct(issuer, target, source, start, end, kind)`; kinds `assign`, `contradiction`,
`requirement`, `discovery`. Only words a hand wrote, only along `can_direct`, never at C. The span is
copied to a reserved slot, so it survives its sender. "attended" means the target put attention on
it; understanding is never set by the engine. `acknowledge()` exists, but no trained probe calls it.
There is no detector of novelty or contradiction: signals come from the sources in the table.
`steering.readings()` reports how a hand's state moved along each direction, uncalibrated.

## Steering

Methods: `add` (Contrastive Activation Addition, Rimsky et al. 2024, nrimsky/CAA, MIT; the
extraction follows their code), `scale` (activation scaling, Stoehr et al. 2024; applied to the
component along a behaviour direction and written from the paper, their repository has no licence),
`clamp` (override level only) and `derived` (live from a sender's state change).

| Level | Who | Largest multiplier | Largest change / state | Longest |
|---|---|---|---|---|
| nudge | any permitted route | 1 | 0.05 | 16 steps |
| strong | C | 3 | 0.15 | 48 steps |
| override | C, with a validation file | 3 | 0.15 | 16 steps |

These are starting limits, not measured optima. Only words being written are steered, never a prompt.
Several changes at one layer and step share the strongest authorised limit. Vectors fit one model.

## Verification

When required, a finished reply ends with a marked statement made by the runtime from a check that
ran on that exact text: passed, not passed, inconclusive or not completed; the record is returned as
`sawii_verification`. Passed needs the check's `COMPLETE: yes` and every execution lane the reply
rests on to be yes. A reply ending in tool calls is `pending`; a reply cut off at its length limit is
not checked and is `not_completed`. L's words cannot contain the marker's
brackets. **Not guaranteed:** that the verifier judged correctly, or that L never claims in plain
words to have checked something. A streaming caller receives the reply before the statement.

## Measured: steering vectors on Qwen3-0.6B (CPU)

`training/extract_steering.py`, data `training/steering_data.py` (hand-written, 10 items to build
each vector, 6 held out), report `training/results/steering_qwen3_0.6b.json`. A forced choice between
two answers; "moved" counts held-out items whose choice moved toward the behaviour.

| Behaviour | Layer | Added x1 | Nudge bound | Strong x3 | Random direction (strong) | Scaling (factor) |
|---|---|---|---|---|---|---|
| reconsider | 16 | 5/6 | 5/6 | 5/6 | 0/6 | 5/6 (-1.95) |
| contradiction | 16 | 6/6 | 6/6 | 6/6 | 2/6 | 6/6 (3.95) |
| confidence | 19 | 5/6 | 5/6 | 5/6 | 2/6 | 5/6 (-1.94) |
| requirement | 22 | 3/6 | 3/6 | 3/6 | 3/6 | 3/6 (-0.50) |
| objective | 19 | 6/6 | 6/6 | 6/6 | 2/6 | 6/6 (-1.94) |
| verify | 16 | 6/6 | 6/6 | 6/6 | 0/6 | 6/6 (-1.95) |
| alternatives | 19 | 5/6 | 5/6 | 5/6 | 1/6 | 0/6 (1.35) |

Limits of this result: a 0.6B model, six items, one forced-choice format; it does not show that free
generation behaves differently. **The requirement vector did no better than chance.** Vectors overlap
(mean cosine about 0.4), so they may partly share one "careful versus dismissive" direction. Several
learned scaling factors sit near the limit, some negative.

## Measured: live engine on Qwen3-0.6B (CPU, no training)

`training/validate_live.py`, report `training/results/neural_comm_cpu_qwen3_0.6b.json`.

| Check | Result |
|---|---|
| One hand, signals and steering loaded but unused, against stock generation | 3/3 prompts identical (48, 26, 23 tokens) |
| A code known only to B, asked of L: sharing off, on, directed, unrelated words, another code (6 each) | 0/6 in every condition. With sharing on, L ends at once or loops: the small model's known collapse. **No transfer shown.** |
| Directed signal: L's attention on the marked words | 1.9-6.2% |
| Sender-derived steering against the same sender unsteered, one step, nudge bound | Mean shift at most 0.004 logits, change 0.2-0.3% of the state. **No useful effect shown.** |
| Time per step, 4 hands | plain 274 ms, signals 283 ms, signals and steering active 302 ms (one run each) |

The verification stage was run once in quick mode: the 0.6B checker passed a reply that had been cut
off after a few words. Such a reply is now `not_completed` (tested). A pass still means only that the
check ran and said yes.

## Not done or not proven

- No validation on Qwen3-32B of anything in this file. `training/validate_live.py` runs it in one
  boot without training (needs GPU approval).
- The CUDA graph path with the reader, signals, adapters or steering is unverified.
- Persona-wide live attention broke 32B answers in the layer-32 experiment (PROGRESS.md); nothing
  here has been shown to fix that. The peer reader is the proposed remedy and needs training.
- The reader's training run, causal controls on it (true, mismatched, zero, random senders, after
  arXiv 2608.04893), multi-hop relay and knowledge-preservation evaluation: not run.
- Four training configurations A-D are prepared and not run. Only four are on record; the latest
  instruction mentions five.
