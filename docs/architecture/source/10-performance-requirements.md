# Owner's instruction, 2026-11-30: mandatory speed requirements

(The owner's text. The closing table of expected outcomes is condensed to a list.)

The best way to make Synax faster is to make cognitive sharing continuous in availability, selective in computation, and asynchronous in execution.

You do not need to sacrifice any of the architectural capabilities to achieve this.

1. Zero-wait cognitive sharing
Every lobe publishes its cognitive states as it computes them. Receiving lobes consume the latest available states without waiting for the sender.
* No synchronization barriers.
* No waiting for matching layer numbers.
* No interruption of independent reasoning.
* No blocking communication calls.
Every lobe continues computing at its maximum available speed.

2. Compute once, share everywhere
Instead of performing a separate activation projection for every receiving lobe, calculate a compact export representation once per sender per layer.
All authorized receiving lobes can access that representation and apply their lightweight receiver-specific transformations.
This avoids repeating expensive sender-side calculations.

3. Adaptive computational gates across all 64 layers
Keep all 64 layers connected, but distinguish between connectivity and computational activity.
If incoming cognitive information is redundant, irrelevant or unchanged, the receiver skips the unnecessary integration operation.
If the information is relevant, it integrates it immediately.
This preserves continuous cognitive connectivity without requiring expensive processing of every signal at every step.

4. Fuse communication into existing GPU operations
Instead of running these as separate GPU operations: Attention, Activation projection, Relevance gating, Activation integration, Steering
Combine compatible operations into fused GPU kernels. Keep cognitive states in GPU memory and preallocate communication buffers.
This reduces kernel-launch overhead, memory movement and unnecessary intermediate calculations.

5. Eliminate redundant reasoning
This is where Synax could achieve its greatest speed advantage.
If B discovers something, L should not have to independently rediscover it. If C identifies an error during reasoning, the relevant lobe should correct it immediately rather than complete an incorrect reasoning trajectory and restart.
Effective cognitive sharing should reduce the total amount of reasoning required to solve a problem.

6. Concurrent verification rather than retrospective verification
C should verify reasoning while it happens, not after everyone finishes.
Early correction potentially eliminates entire reasoning cycles. C should also avoid imposing a mandatory waiting period unless verification genuinely requires one.

7. Continuous GPU batching
Since the lobes use the same underlying model weights, batch their independent decoding operations wherever possible.
Each lobe maintains its own cognitive state, attention cache and reasoning trajectory while sharing the underlying model weights.
This can improve GPU utilization and throughput without requiring every lobe to maintain a separate full model copy. The batching scheduler must remain non-blocking so faster lobes are not unnecessarily delayed.

Expected outcome: less communication waiting, repeated computation, unnecessary integration and communication overhead; better GPU utilization; fewer redundant reasoning tokens, corrections and restarts.

The fundamental performance principle for Synax should be: share everything permitted, process what matters, never wait unnecessarily, and never reason twice when knowledge can be transferred.

I would make these mandatory engineering requirements rather than initiate another series of experiments. The actual speed gains can be measured during the single consolidated validation of the finished architecture; they are not yet demonstrated.
