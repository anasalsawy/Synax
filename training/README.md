# Comprehension training

Access to a peer's attention memory or activations does not by itself mean a lobe can use it. This
trains one small LoRA adapter per receiving lobe (L, B, R, r) through the engine's own two channels,
with the base weights frozen.

| File | What it is |
|---|---|
| `dataset.py`, `data/` | Episodes (relay, live relay, correction, ignore, activation signal), permitted routes only, held-out names and wording |
| `channel_forward.py` | Differentiable forward using the engine's `layout`/`decode_plan`, `_cross_mix` and sharing policy |
| `parity.py` | Compares that forward with the live engine on the loaded model; training stops below 95% next-word agreement |
| `lora.py` | Adapters applied only to the receiving lobe's tokens; remove the file to roll back |
| `train.py` | Baseline, training with a stay-like-the-base-model loss, held-out test with channels open and closed |

Run on a GPU only: `python training/dataset.py`, then
`PYTHONPATH=src:training python training/train.py --model <id> --out <dir> --minutes 28`.

## Run 1: Qwen3-VL-32B-Instruct-FP8, 2026-11-28

RunPod serverless, one RTX PRO 6000 Blackwell, all parameters on `cuda:0`, peak 40 GiB, 28.3
minutes of training, best validation checkpoint at step 600. Parity with the live engine: 97 of 99
next words; the largest log-probability difference per position had a median of 1.26, not yet
explained (exact on a tiny float32 model). Full numbers: `results/qwen3-vl-32b-run1.json`.

| Held-out test (250 episodes) | Untrained, open | Untrained, closed | Trained, open | Trained, closed |
|---|---|---|---|---|
| All | 22.8% | 8.4% | **78.8%** | 22.8% |
| Relay (finished peer) | 50% | 0% | 100% | 0% |
| Live relay | 30% | 0% | 88% | 0% |
| Correction by C | 12% | 0% | 96% | 0% |
| Ignore an unrelated peer | 22% | 42% | 82% | 86% |
| Activation signal | 0% | 0% | 28% | **28%** |

- Attention comprehension was learned, and it depends on the channel.
- **The activation row is an invalid test.** It asked the receiver to report a word through
  activation, which is an information task. The specification (document 7) gives activation a
  different job: influence, guidance and corrective steering. Run 1 therefore says nothing about
  whether activation works; the signal episodes also trained the adapters on the wrong goal.
- On 8 ordinary prompts without peers the adapted model chose the same next word as the base model
  98.8 to 100% of the time. That is a small sample.
- Sampled base-weight fingerprint unchanged.

## Not covered

The live engine does not load these adapters, so nothing here shows behaviour in a real turn. The
episodes are short and synthetic (no shared conversation prefix, no Crossing signals, no tool use).
Adapters are on the network volume at `/runpod-volume/synax-train/run1/` (bfloat16).

## Activation influence, run 1 (2026-11-29, Qwen3-VL-32B FP8, GPU, no training)

`python training/influence.py`: the live engine's own session and fusion, attention closed for the
measurement, receiver in four copies whose sender is worried, confident or one of two unrelated ones.
Raw numbers: `results/influence-run1.json`. 132 batches in 7 minutes; only 3 decision scenarios
(the third partly), 2 fact items and 2 paragraphs, so the sample is small.

| mix scale | worried minus confident (toward sender if above 0) | difference between two unrelated senders | paragraph loss (off 3.45) |
|---|---|---|---|
| 0.05 | -0.03 (4 of 10 positive) | 0.21 | 3.45 |
| 0.15 | -0.05 (3 of 10 positive) | 0.13 | 3.45 |
| 0.35 (engine default) | +0.10 (8 of 12 positive) | 0.80 | 3.54 |

- Routes the policy forbids (B->big, big->L) and scale 0: all four receivers identical, exactly.
- Allowed routes change the receiver, but no steering toward the sender's stance is visible above
  what unrelated senders do.
- At 0.35 the free replies (one scenario) lose and repeat words; at 0.15 and 0.05 they are clean.
- Probability of the sender's own words did not rise.
- The mix gave the sender 2-4% of its softmax weight, so at 0.35 a receiver moves about 1% toward
  the sender's last-word state at layers 3, 5 and 7. Likely cause of the missing steering; not proven.

## Activation influence, run 2: every layer (2026-11-29, same model, GPU, no training)

The engine now mixes activations at all 64 layers (`shared_mind/fusion.py`). 546 batches in 24
minutes, up to 11 decision scenarios, four matched stance wordings, 95% bootstrap intervals over
scenarios. Raw numbers: `results/influence-run2.json`. Shift = worried minus confident; above 0 is
toward the sender.

| condition | shift (95%) | scenarios above 0 | known-right answers kept | paragraph loss (off 3.88) | probability of sender's words (off 0.0007) |
|---|---|---|---|---|---|
| all layers 0.35 (engine default) | +3.23 (2.52 to 3.95) | 11/11 | 28/48 | 6.41 | 0.025 |
| all layers 0.10 | +1.03 (0.31 to 1.76) | 8/10 | 37/48 | 4.32 | 0.0067 |
| all layers 0.03 | +0.03 (-0.02 to 0.07) | 8/10 | 48/48 | 3.88 | 0.0008 |
| all layers 0.01 | -0.04 (-0.09 to 0.01) | 3/10 | 47/48 | 3.89 | 0.0008 |
| old three layers 0.35 | +0.43 (0.05 to 1.04) | 9/10 | not run | not run | 0.0017 (off 0.0005) |
| Crossing only, 0.35 (C->L) | +2.02 (1.35 to 2.67) | 10/10 | not run | not run | 0.066 (off 0.0004) |
| Crossing only, 0.03 (C->L) | +0.36 (0.24 to 0.49) | 10/10 | not run | not run | 0.0004 (off 0.0004) |
| activation off, attention open (control) | +1.73 (1.11 to 2.32) | 10/10 | not run | not run | not raised |
| forbidden routes, and channel off | exactly 0 | - | 48/48 off | 3.88 off | unchanged |

- At 0.35 free replies turn into the sender's own sentences; at 0.10 they break (doubled words and
  punctuation). The direction at those scales comes with copying and damage. At 0.03 and below the
  replies are clean and the in-step mix does not steer.
- At 0.03 the softmax gives the sender almost no weight in the middle layers (0 to 0.003 in layers
  16 to 55), a likely reason nothing happens there. Not proven.
- Crossing adds a small fixed share at every layer. At 0.03 it steered in 10 of 10 scenarios without
  raising the sender's words. Only one route and only decisions were tested; damage is unmeasured.
- Fact damage rests on the items the base model answered right with the channel off (mostly three).
- The deployed CUDA graph path picked the same next words as the eager path used here (largest
  log-probability difference 0.83, one condition).
- Run 1's adapters were trained with three-layer mixing and do not match the engine now.

## Alternating shared and solo layers, run 1 (2026-11-29, same model, GPU, no training)

`alternate.py`; raw data in `results/alternate-run1.*`. Test only: the engine's fusion hook is placed on a chosen
set of layers by the harness; engine code is unchanged. 711 batches, $2.29. Schedules: continuous (64 layers),
alt1/alt4/alt8 (even layers; last 1/4/8 solo: 32/30/28 layers). Dose = per-layer scale x shared layers.

Attention closed. 12 single-sender decision scenarios; `shift` > 0 is toward the sender; `kept` is the shift after
activation is switched off and the receiver continues alone. Reply NLL: base model on 4 free replies (unshared 0.32).

| schedule, dose | shift (95%) | kept | paragraph NLL (off 3.56) | reply NLL | reasoning /16 | facts /7 | sender words (off .004) | realised displacement |
|---|---|---|---|---|---|---|---|---|
| continuous 3.2 | 0.06 (-0.07..0.20) | -0.01 | 3.69 | 2.15 | 16 | 7 | .0041 | .067 |
| alt1 3.2 | 0.00 (-0.08..0.10) | 0.00 | 3.70 | 1.46 | 16 | 6 | .0041 | .071 |
| alt4 3.2 | 0.38 (0.00..0.91) | 0.10 | 3.65 | 2.17 | 16 | 7 | .0041 | .087 |
| alt8 3.2 | 0.60 (0.03..1.35) | 0.20 | 3.65 | 2.38 | 15 | 6 | .0061 | .119 |
| continuous 6.4 | 1.38 (0.85..1.91) | 0.64 | 3.99 | 3.85 | 13 | 6 | .0095 | .346 |
| alt1 6.4 | 1.13 (0.55..1.71) | 0.64 | 3.97 | 3.72 | 13 | 6 | .0093 | .338 |
| alt4 6.4 | 1.49 (0.93..1.98) | 0.69 | 4.00 | 3.51 | 13 | 6 | .0095 | .366 |
| alt8 6.4 | 1.52 (0.96..2.00) | 0.80 | 3.99 | 3.70 | 13 | 6 | .0096 | .399 |
| continuous 12.8 | 2.30 (1.77..2.78) | 1.39 | 4.58 | 3.87 | 9 | 5 | .0174 | .764 |
| alt1 12.8 | 2.40 (1.40..3.23) | 1.71 | 4.63 | 3.42 | 8 | 5 | .0172 | .759 |
| alt4 12.8 | 2.24 (1.18..3.09) | 1.69 | 4.76 | 3.91 | 8 | 5 | .0168 | .805 |
| alt8 12.8 | 2.84 (1.59..4.08) | 1.79 | 4.85 | 3.31 | 7 | 5 | .0190 | .857 |

- Paired against continuous at the same dose: shift differs only for alt4/alt8 at 3.2, where they also moved the
  receiver 1.3x and 1.8x further. At 12.8 every alternating schedule kept more after sharing stopped (alt1 +0.32,
  0.09..0.54, at equal displacement), but output is broken at that dose.
- Free replies are damaged at every dose in every schedule (low dose: dropped words, stray sender words, one reply
  collapsing in continuous and alt8). Four replies per condition: too few to rank schedules on reply NLL.
- Closed routes (B->R, R->L) changed nothing at all in all 13 conditions (exactly 0).
- Three senders into B (5 scenarios) vs one: inconclusive below dose 12.8; at 12.8 three agreeing senders were
  positive 5/5, one sender 3/5, similar size. Same dose displaces about twice as far with three senders.
- Latency, deployed graph path, 8 hands: off 38.4 ms/step, continuous 41.8, alternating 39.9-40.1.

Attention open (phase 2). Nothing passed all pre-set criteria (every configuration failed the coherence one), so
the three least damaging ran at dose 3.2. 16 decision scenarios.

| | shift (unrelated noise) | kept | paragraph NLL | reply NLL | copied sender 3-word runs per reply | stated fact read /32 |
|---|---|---|---|---|---|---|
| attention only | 1.46 (0.15) | 1.02 | 3.50 | 0.74 | 0 | 31 |
| + continuous | 1.43 (0.33) | 0.93 | 3.66 | 2.64 | 11 | 31 |
| + alt4 | 1.82 (0.79) | 1.11 | 3.69 | 2.84 | 11 | 31 |
| + alt8 | 2.06 (0.85) | 1.18 | 3.66 | 2.94 | 14 | 31 |

- Activation on top of attention made replies loop the sender's sentences. alt8 added shift over attention alone
  (+0.60, 0.01..1.30) with about five times the unrelated-pair noise and the damage above.

Limits: the reasoning score under attention is not usable (all conditions 0/16, including attention only: the
sender said "the answer is X. Say X" and the receiver's forced opening was "The answer is", so it copied). The
`right` field in the raw reasoning rows rejected replies starting with "."; the table counts them (scorer fixed
after the run). Facts: the unshared model got only 7 of 16 under the first-word check. Senders repeat scripted
sentences rather than reasoning freely.

## Differential injection at one middle layer: CPU check (2026-11-29, Qwen3-0.6B, no GPU, no training)

`steer.py` (test only; `tests/test_steering.py`, 33 passed). One push at the middle layer, engine
every-layer mixing removed for the run, routes taken from the engine's mask. Senders write about
unrelated work under a private disposition (doubtful/satisfied, long-term/today); receivers answer
their own questions. Arms: attention alone; conventional (engine blend direction); differential
(sender's running mean state minus that role's neutral resting state); differential with the
receiver's state length kept. All pushes are the same size (0.05 or 0.15 of the receiver state).
Controls: random direction, swapped sender.

**Attention on (planned comparison): not judgeable on this model.** With even one sender word
visible, the 0.6B receiver collapses (facts 4/4 to 0/4, reasoning 3/4 to 0/4, duty 4/4 to 0/4). The
engine is not the cause: the unpatched model given the same words as extra past gives the same
output (largest log-probability difference over its top 20 words: 5e-5). The 32B did not collapse in
the alternating run (stated facts 31/32 under attention). The success rule had passed "keeps
knowledge" against this broken baseline; it now fails every arm unless attention alone still works.

**Attention closed (mechanism check only, `--activation-only`, 313 batches, 16 decision items).**
Shift = decision difference between the receiver of sender A and of sender B, in logits.

| arm, size | shift (95%) | items positive | facts /12 | reasoning /16 | duty /16 | reply NLL | criteria |
|---|---|---|---|---|---|---|---|
| nothing | 0 | | 11 | 9 | 15 | 0.59 | |
| conventional 0.05 | 0.02 (-0.03 to 0.07) | 10 | 11 | 9 | 15 | 0.55 | fail |
| differential 0.05 | 0.08 (0.00 to 0.15) | 12 | 11 | 9 | 14 | 0.59 | pass |
| differential, norm kept 0.05 | 0.08 (0.00 to 0.15) | 12 | 11 | 9 | 14 | 0.59 | pass |
| conventional 0.15 | 0.06 (-0.10 to 0.21) | 10 | 10 | 9 | 15 | 0.62 | fail |
| differential 0.15 | 0.23 (0.01 to 0.47) | 11 | 11 | 9 | 15 | 0.64 | pass |
| differential, norm kept 0.15 | 0.23 (0.01 to 0.46) | 11 | 11 | 9 | 15 | 0.64 | pass |

* Random direction: -0.04 and -0.14; differential beats it at both sizes. Differential minus
  conventional: 0.05 (0.00 to 0.10) and 0.17 (0.04 to 0.32).
* Keeping the state length made no measurable difference.
* Weak: lower bounds barely above zero, six arms and no correction. Two neutral senders doing
  different work differ by 0.51 logits at 0.15, more than the disposition effect (0.23). Telling the
  receiver the disposition in its own prompt moves it 3.52 logits (16/16), so 0.15 gives about 7%.
* With nothing read, swapping senders only mirrors the shift; that check is dropped in this mode.
* This is a 0.6B model. It says nothing about sizes or success on the 32B.

GPU run prepared, not launched: `--minutes 23`, cap $1.90. The packaged files run from a clean
checkout at the pinned commit on a tiny random model (full plan to verify11, 412 batches). It adds
the told-directly control. Free replies are only 8 per condition, so language is a coarse check.

## Attention on every layer, activation at layer 32 (run 2026-11-29, Qwen3-VL-32B FP8, GPU, no training)

`layer32.py` (test only; `tests/test_layer32.py`, `results/layer32-lite-gpu.json`). Engine attention
sharing on all layers; the engine's every-layer mixing hooks removed; one push at layer 32
(zero-indexed) on every decode step. Senders think first and keep thinking while the receiver writes
up to 96 words of its own working and then answers after "Final answer:". Relevant senders each take
one side of the receiver's problem (none is told to address anyone); unrelated senders do other
checking. Routes include C->L with one sender. Arms: raw and difference at 0.05 and 0.10, random at
the same strengths; unrelated senders at 0.10 only. A level trial on attention alone picks the
difficulty. Approved cap $1.90; **stopped early after $1.03**.

Answers right, first set (four problems and four facts per setup; level 1, the easiest):

| condition (both setups together) | reasoning | facts |
|---|---|---|
| nothing shared | 6 of 8 | 8 of 8 |
| attention only, relevant senders (set 0) | 0 of 8 | 1 of 8 |
| attention only, relevant senders (level trial, 16 other problems) | 1 of 16 | not asked |
| attention only, unrelated senders | 0 of 8 | not asked |
| attention + any activation arm, relevant senders | 0 of 8 each | 0 or 1 of 8 each |
| attention + activation at 0.10, unrelated senders | 0 of 8 each | not asked |

* With nothing shared the working was sound and none was cut off. With attention open it looped,
  repeated the receiver's own question and instruction, continued a sender's text, took over an
  unrelated sender's task, or answered a fact with the sender's role line ("C, the verifier of one
  mind"). Surprise to the untouched model rose from 0.04 to 1.1-1.7 per word.
* So activation could not be judged: every arm sat on a broken reference. No arm is a success and no
  arm is shown to be harmful.
* Earlier GPU runs kept facts under attention (31 of 32) because the senders there fed short,
  scripted text and the receiver's answer was scored at the first words. Here both sides write freely
  and at length at the same time. The same collapse appeared on Qwen3-0.6B on CPU, where the engine's
  logits matched the untouched model given the senders' keys and values as extra context.
* The model ran without any comprehension adapter; the live engine does not load them.
* Nothing marks whose words are whose: the engine's `step_header` and `sep` regions are placed
  around the peers' text in a receiver's view, and nothing writes into them. The test also used short
  role prompts, not the production prompts (which do not describe peers' thinking either).
* Eight problems per condition: enough to see a collapse of this size, nothing finer.
* Harness changes: the sender phase is prepared once and replayed for every condition (tested equal to
  a fresh run); `clean_nll` scores text on the untouched model in one pass; hand capacity is
  adjustable; a receiver's view orders peers by slot number, now fixed so runs repeat.

## Four-configuration experiment (prepared 2026-11-30 on CPU; not trained, nothing launched)

| config | attention | activation layers (64-layer model) | push per layer at total 0.10 |
|---|---|---|---|
| A | every layer | none | - |
| B | every layer | 32 | 0.10 |
| C | every layer | 0-63 | 0.0016 |
| D | every layer | 0-31 | 0.0031 |

Files: `four.py` (configurations, blends), `scenarios.py` + `data4/` (2016 train, 90 val, 144 held out, nine
kinds), `thoughts.py` (senders' training text from the base model, once, shared by all four), `train4.py`,
`live.py` (adapters, layers and channel switches in HogwildSession), `eval4.py`, `tests/test_four.py`.
Model: `Qwen/Qwen3-VL-32B-Instruct-FP8`, the served one.

- Same in all four: frozen base weights, adapter initialisation (rank 8, every layer, lobes L, B, C, R, r),
  data, order, 1000 steps of 2 scenarios, losses. Each hand runs its own lobe's adapter.
- Losses: receiver reply (answer words x4), echo (words only the others wrote, where nothing of theirs is
  needed), distance from the base model's solo output in those scenarios, and per step one ordinary text
  kept close to the base model.
- Activation blend: the default here is `push` (move toward permitted senders by a fixed share of the
  receiver's own length). The engine's own blend (`--mix engine`) gave a sender 0-0.003 of the weight in
  layers 16-55 at scale 0.03 (influence run 2), so B would carry almost nothing. Owner decision open.
- Activation-only items: with attention open a sender's words carry its private state, so in the `hidden`
  kind no hand attends to that one sender. A deviation from full attention, applied identically to all four;
  A can only guess (1 in 4). Owner decision open.
- Live evaluation: held-out scenarios, senders write their own words, conditions open / attention_only /
  activation_only / closed / untrained_open; raw replies per condition; agreement of training forward and
  engine measured with the trained adapters first.

CPU checks (mechanical only): `tests/test_four.py` 20 passed (training forward equals the live engine for
all four, both blends, with non-zero adapters; routes; identical start; exact resume). `thoughts.py`,
`train4.py` x4 and `eval4.py` x4 ran end to end from a clean checkout on a tiny random model. A live-engine
fault found this way: `nn.ParameterDict` sorts its keys, so rows must be matched by an explicit lobe order.

Not verified until a GPU run: the CUDA graph path with adapters, agreement on the FP8 model (run 1 had a
median log-probability gap of 1.26), step time and memory. The attention collapse seen in the layer-32 run
(peers' text unmarked) is not fixed; all four configurations start from it.

Estimated cost at about $0.062 a minute, scaled from run 1's step times (guesses until a pilot):

| stage | estimate |
|---|---|
| pilot (agreement, step time, memory) | $0.9-1.2 |
| senders' training text | $0.7-1.5 |
| four trainings (40-68 min each) | $10-17 |
| live evaluation of all four | $4-8.5 |
| total | $16-28, expected about $21 |

The 10 GB network volume must grow (about 30 GB): adapters are 0.56 GB per file, the resume file 3.4 GB.
The worker script for runs of this length is still to be written.

