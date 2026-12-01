# Neural communication: the unified engine, what is built and what is proven

The target is [`source/09-unified-architecture.md`](source/09-unified-architecture.md). One engine
carries both ways of communicating: continuous sharing that nobody has to write for, and directed
communication on top of it. **Nothing of the unified engine has run on the target model, and none of
it is deployed.**

## Parts

| Part | Where | In the served runtime | Setting |
|---|---|---|---|
| Peers read as finished, labelled pieces | `shared_mind/framing` | On, every lobe | `PERSONA_PEER_FRAMING`, `PERSONA_LIVE_LOBES`, `PERSONA_PIECE_WORDS` |
| Continuous attention, a learned gate at every layer | `shared_mind/unified.Gate`, `attention` | On | `PERSONA_UNIFIED`, `PERSONA_UNIFIED_WEIGHTS` |
| Continuous activation, a learned bridge at every layer | `unified.Bridge`, `bridge_live` | On, silent until trained | same weights file |
| Directed and persistent attention | `shared_mind/signals` | On | `PERSONA_SIGNALS` |
| Automatic detection of discoveries, contradictions, neglected requirements | `shared_mind/detectors` | On only with calibrated detectors in the weights file | same weights file |
| Signals from lobes' own words | `brains/neural` | On | |
| Activation steering on demand | `shared_mind/steering` | On only with vectors in the weights file or `PERSONA_STEERING` | |
| C's authority, levels 0-4; automatic recovery nudges | `shared_mind/authority` | On | `PERSONA_AUTO_STEER` |
| Verification in L's reply, required by the caller or by C | `brains/verification` | On | `PERSONA_VERIFICATION` |
| Trained per-lobe attention adapters (run 1) | `shared_mind/lobe_adapters` | Off | `PERSONA_ADAPTERS` |
| Receiver-aware peer reading (replaces the gate and bridge when named) | `shared_mind/peer_reader` | Off | `PERSONA_PEER_READER` |

A session created in code without `unified=` behaves as before; the defaults above are the served
runtime's (`PersonaInferenceInterface`). **These defaults changed on 2026-11-30**: before, everything
beyond attention and the fixed mix was off.

## Finished, labelled pieces (2026-11-30)

Every lobe reads its peers' words up to their last finished sentence or line (or every 48 words
without one), each peer under a label naming the lobe, and for a B or R lane its subject, between a
short note and a closing line. The words are the senders' own attention memory; only the note and
labels are read by the model, once, and copied after that. A directed signal shows its words at once.
Finished words keep their label in history. Nothing waits: a reader reads what is finished when it
steps. The cost is that a thought arrives when its sentence ends, plus a few more words in each
reader's attention (not timed on a GPU).

Measured on Qwen3-0.6B on CPU (`training/sharefilter.py --framing`), one speaking reader beside two
peers writing about other work, no limit on peer attention:

| How peers are read | Own answers (tune / unseen) | Fact only a peer holds (tune / unseen) |
|---|---|---|
| Not shared | 11/12, 9/12 | 0/8, 0/8 |
| Live words, no limit (earlier engine) | 0/12, not run | 0/8, not run |
| Live words, limit 0.3 | 8/12, 6/12 | 8/8, 8/8 |
| Finished, labelled pieces | **10/12, 8/12** | **8/8, 8/8** |
| Finished, labelled pieces, limit 0.3 | 9/12, not run | 6/8, not run |

Not shown: the 32B; the production prompts; several lanes dividing one problem and converging on it;
workers' tool calls beside peers; which of the two changes (finished pieces, labels) does the work.

32B, 2026-12-01 (PROGRESS.md): the same four questions of each kind gave own 4/4 with and without
sharing, peer-only facts 4/4 against 0/4, reasoning 3/4 both ways. The served tool session was too
slow to finish a second turn.

## Continuous sharing

With finished pieces and untrained weights the limit below applies only to lobes named in
`PERSONA_LIVE_LOBES`; the others have none.

**Gate.** In each layer, the share of a hand's attention that goes to words it did not write is held
under a limit that the gate computes from the hand's own state and lobe. Untrained it is 0.30 at
every layer, the setting that passed facts without garbling in the CPU share-filter test on
Qwen3-0.6B (held-out 6/12 own answers and 8/8 transfers, against 9/12 and 0/8 with sharing off). It
can learn between 0 and 0.35; on words marked for the hand it starts at 0.35 and can learn up to 0.7.

**Bridge.** At each layer a sender's state is turned, once, into a 16-number offer by a projection of
its own lobe. Each permitted receiver weighs the offers with its own query, projects the mix back
with its own matrix, and gates it. The change is at most 5% of the receiver's state. The receive
matrices start at zero, so an untrained bridge changes nothing. Routes are
`sharing_policy.can_inject`, as before.

**Detection.** One direction per kind in the states of one layer, calibrated on the same model. When a
hand's last six words pass a threshold, they are marked for the hands it may direct. Nobody asks the
writer. At most half the mark slots are used this way, and a mark is released after its target has
looked at it for a while.

## Speed requirements ([`source/10`](source/10-performance-requirements.md))

| # | Requirement | Done | Not done or limit |
|---|---|---|---|
| 1 | Zero-wait sharing | A hand reads the latest offers of hands outside its step; no barrier. Long prompts are read in pieces between other hands' steps | Hands batched in one step move through the layers together, using each other's states of that same layer |
| 2 | Compute once | One offer per sender per layer, read by every receiver; only the offers are published and kept on the GPU | |
| 3 | Skip what does not matter | The gate scales what a receiver takes. Layers whose bridge cannot speak are not hooked; an eager step with no sender skips the integration | No skipping by content on the GPU: a captured graph has one path, and asking the GPU "is this redundant?" costs a synchronisation likely larger than the work saved (estimate, unmeasured) |
| 4 | Fused GPU kernels, preallocated buffers | Gate, directed bias and coverage run inside the segment-attention kernel; checked against the dense path in Triton's CPU interpreter. Buffers made once per batch size | Failed its self-check on the GPU 2026-12-01 (TF32 rounding, since changed; not yet re-run there). The bridge and steering remain separate operations |
| 5 | No redundant reasoning | Sharing, marks and C's authority are the means | No saving demonstrated. The validation counts words until the right answer, with and without sharing |
| 6 | Concurrent verification | C's `VERIFY:` lines are taken while it writes; the reply waits only until C's first characters show whether it opens with one, and through a line C is in the middle of | A requirement written after the reply ended is recorded, not honoured. The check of a required reply still runs after its text exists, because it checks that exact text |
| 7 | Non-blocking batching | One batched step for all ready hands; the scheduler waits only for hands that just stepped, at most 8 ms; prompts take turns | Speed unmeasured on a GPU |

## Receiver-aware peer reading

Synax's own adaptation, not a reproduction of a published system. From Cache-to-Cache
(arXiv 2510.03215; thu-nics/C2C, Apache-2.0): a learned projection of a sender's keys and values and
a gate, beside the receiver's own attention. From Latent Cache Flow (arXiv 2605.22863; no released
code, and the paper states a patent is pending) and XKV (arXiv 2608.20617; no authors' code found; a third-party implementation with trained
translators is at huggingface.co/batuhanzorbey/kvloom-xkv-translators, not evaluated here): a shared low-rank channel, receiver-conditioned queries and zero-initialised outputs. LCF's
summary slots and XKV's pooled joint memory are not built. Senders never enter the receiver's own
softmax. With a reader loaded, the segmented attention kernel is off; the speed cost is unmeasured.

## What the papers establish (read 2026-12-01)

In the transfer papers opened (XKV 2608.20617, LCF 2605.22863, CacheBack 2609.32046, the causal
audit 2608.04893, LatentMAS 2511.20639, Communicating Activations 2501.14082), the sender finishes
and hands over once; none shown there has two models sharing while both write. Reported speedups are
against passing text. LCF reports 48 ms to first token against 18 ms for the receiver alone with the
full context. KVCOMM (2510.12872) speeds up prefilling overlapping text; Thought Communication
(2510.20733) shares between rounds. The engine's mixing at every layer on every token follows none
of them.

CPU reproduction of the one-time graft (2501.14082; `training/graft.py`, Qwen3-0.6B, one model for
both, 8 held items each; the paper used larger models):

| Setup | Peer's fact used | Mismatched sender | Own questions, unrelated graft |
|---|---|---|---|
| Paper's: sender has the fact, codes | 0/8 | 0/8 | 11/12 alone, 8/12 grafted |
| Paper's: sender has the fact, countries | 0/8 (0/8 at every tuned layer) | 0/8 | 11/12 alone, 2/12 grafted |
| Not the paper's: sender also told the question | 5/8 | 0/8 | 11/12 alone, 0/12 grafted (that sender not told) |

Told the fact in words: 8/8 codes, 7/8 countries. The 5/8 replaces the receiver's state with the
sender's pending answer, so a wrong sender's answer is adopted too. Nothing from this is wired into
the engine.

## Directed attention

`HogwildSession.direct(issuer, target, source, start, end, kind)`; kinds `assign`, `contradiction`,
`requirement`, `discovery`. Only words a hand wrote, only along `can_direct`, never at C. The span is
copied to a reserved slot, so it survives its sender. "attended" means the target put attention on
it; understanding is never set by the engine. `acknowledge()` exists, but no trained probe calls it.
Besides the signals from lobes' own words, the calibrated detectors mark discoveries, contradictions
and requirements (above).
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

- On Qwen3-32B only the short check of finished pieces (above) has run; nothing else in this file is
  validated there. `training/validate_unified.py` is the one
  session: it prepares the model's weights, detectors and vectors, then measures transfer,
  correction, delegation, preserved answers, reuse, steering, verification and speed with controls
  beside them (needs GPU approval). It has run end to end only on a tiny random model.
- No gate or bridge trained on the 32B. The run-1 adapters were not trained with the gate, and the
  two have never run together.
- The CUDA graph path ran one served turn on the 32B with the fused kernel off; with the kernel,
  bridge, adapters or steering it is unverified.
- Persona-wide live attention broke 32B answers in the layer-32 experiment (PROGRESS.md). The gate
  is the engine's remedy; it has been shown only on the 0.6B model.
- The reader's training run (the alternative to the gate and bridge), causal controls on it (true, mismatched, zero, random senders, after
  arXiv 2608.04893), multi-hop relay and knowledge-preservation evaluation: not run.
- Four training configurations A-D are prepared and not run. Only four are on record; the latest
  instruction mentions five.
