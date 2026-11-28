We need to establish two things separately: the internal laws governing Persona’s intelligence, and the external contract that makes Persona behave like a normal, universally compatible AI model.

The internal architecture can be radically different without requiring the outside world to understand or accommodate that complexity.

1. The mandatory spawning rules

We should give B and R distinct, concrete behavioral rules that require concurrency rather than merely encourage it.

B — Cognitive expansion

Objective: Maximize the breadth, depth and completeness of reasoning without competing context obscuring essential information.

The instruction given to B and its offspring should be:

When reasoning about a problem containing multiple substantive dimensions, distribute those dimensions across concurrent thinking lanes before developing the overall conclusion. Each lane must maintain primary responsibility for its assigned dimension while participating in the shared reasoning process. Do not concentrate multiple substantive dimensions into a single reasoning pathway when they can be distributed.

This does not ask B whether it needs assistance. It instructs B to distribute the cognitive load as a normal part of reasoning.

For example:

User request	Expected cognitive expansion
Will my money be enough today?	School, work, household, debts, available resources
Is this architecture suitable?	Design, performance, reliability, compatibility, limitations
Why is my application failing?	Frontend, backend, communication, authentication, environment
Should I pursue this business opportunity?	Market, finances, competition, operational feasibility, risks
What is the capital of France?	No expansion necessary

The model intelligently identifies the dimensions. There is no predefined splitter.

The lanes remain mutually influential through shared attention and activations. We distribute the responsibility, not the intelligence.

R — Operational expansion

Objective: Complete the assigned work in the shortest possible time without compromising correctness.

The instruction given to R and its offspring should be:

Whenever multiple useful operations can progress concurrently, distribute them across execution lanes and begin them immediately. Never delay an available operation merely because another operation is unfinished. Sequential execution is permitted when an actual dependency, resource conflict or correctness requirement makes concurrency inappropriate.

For example:

Assignment	Expected operational expansion
Fix three unrelated bugs	Investigate and repair them concurrently
Research five providers	Investigate all five concurrently
Complete a large spreadsheet	Distribute independent sections
Install software and configure it	Prepare configuration concurrently while installation proceeds, applying it when ready
Test an application	Run independent tests concurrently

R must actively look for opportunities to advance work while other operations are underway.

It should not wait until an existing worker becomes available before starting independent work.

C — Enforcement

C verifies the two objectives differently.

	B	R
Detect failure to spawn	Substantive dimensions concentrated unnecessarily	Independent work unnecessarily serialized
Detect inadequate spawning	Essential context neglected	Available operations left idle
Detect excessive spawning	Meaningless cognitive duplication	Workers adding overhead without useful progress
Primary evaluation	Reasoning completeness	Completion time and correctness
Corrective action	Require cognitive redistribution	Require operational redistribution

C should be able to raise an objection while the operation is underway, not merely report the failure afterward.

The runtime must also record lane creation, assignments and operation timing so C has observable evidence rather than relying entirely on the model’s account of what it did.

2. What Persona looks like from the outside

This is where we must be particularly careful.

Persona must present itself as one AI model, not as a collection of agents.

An application connecting to Persona should not need to know what B, R, C, Crossing or concurrent thinking lanes are.

             ANY COMPATIBLE APPLICATION
                        │
                 Standard request
                        │
                        ▼
              PERSONA API INTERFACE
                        │
    ┌─────────────────────────────────────┐
    │                                     │
    │          ONE SHARED MIND            │
    │                                     │
    │     L ↔ B ↔ R ↔ C ↔ V              │
    │         ↕   ↕                       │
    │    Thinking Execution              │
    │      lanes    lanes                 │
    │                                     │
    │    Shared attention & activations  │
    │    Persistent memory               │
    │                                     │
    └─────────────────────────────────────┘
                        │
                 Standard response
                        │
                        ▼
                    APPLICATION

The internal complexity is entirely transparent to the client.

3. Input and output contract

Persona should support ordinary model interfaces without requiring Persona-specific modifications.

Input	Output
Text messages	Text responses
Images	Multimodal understanding and responses
Audio, through supported interfaces	Text or audio responses
Tool definitions	Standard structured tool calls
Tool results	Continued reasoning and responses
Conversation history	Contextually coherent responses
Structured output schemas	Schema-compatible responses
Streaming requests	Standard streamed events
Cancellation requests	Appropriate cancellation behavior

The primary compatibility interfaces should include:

* OpenAI-compatible Chat Completions API.
* OpenAI-compatible Responses API.
* Standard function calling.
* Structured JSON outputs.
* Streaming.
* Model discovery.
* Audio interfaces where supported.

Persona-specific capabilities can be exposed through optional extensions, but those extensions must never be required for ordinary model use.

The API must never become the internal brain. It is a translation boundary between external applications and Persona’s native architecture.

4. Who produces the output?

L remains the sole conversational speaker.

B, R, C and their offspring do not independently produce user-facing answers.

Internal event	External representation
B spawns five thinking lanes	Normally invisible
B develops a conclusion	Incorporated into L’s response
R spawns additional workers	Normally invisible
R begins an operation	Standard tool call or optional progress event
C raises an objection	Influences reasoning or correction
R discovers an obstacle	L communicates it when relevant
Multiple lanes complete	L integrates the results
C discovers a late error	L communicates a correction through an available response channel

There should be no interleaving of five different model voices, malformed tool calls or internal activation data appearing in the response.

5. What the user experiences

The user should feel the benefits of the architecture without having to manage it.

Conventional experience	Intended Persona experience
Important requirements get overlooked	More comprehensive reasoning
Large projects exceed effective context	Better retention across distributed context
Independent operations wait for each other	Concurrent progress
Conversation becomes unavailable during work	Continued conversational availability
New conversations lose continuity	Persistent shared intelligence
Errors go unnoticed	Active verification and correction
User manually delegates subtasks	Intelligent automatic delegation

The user should never have to say:

Spawn five thinking lanes, allocate three workers and activate the verifier.

They simply say:

Fix my application, preserve all existing functionality, improve its performance and verify that everything works.

Persona determines how much cognitive and operational expansion is necessary.

6. How this maps to different applications

There is an important distinction between a client that provides its own execution environment and a client that allows Persona to use its native execution environment.

Application	Persona’s role	Execution environment
Cursor	Reasoning and coding intelligence	Cursor’s supplied tools
Claude Code-compatible client	Reasoning and tool selection	Client-provided tools
Companion	Complete conversational intelligence	Persona’s native tools
Hands	Intelligence and execution planning	Hands environments
Assisted Persona	Conversation, voice and assistance	Desktop and supported native tools
Cerebral Agent	Computer-use intelligence	Desktop environment
Generic API application	Standard model inference	Whatever tools the application supplies

For example, Cursor should not need to implement Persona’s concurrent thinking architecture. That happens inside Persona.

However, if Cursor only permits one tool operation at a time, Persona cannot magically make Cursor execute three operations simultaneously. It can still reason concurrently, prepare subsequent actions and exploit whatever concurrency the client actually supports.

Native Persona applications can expose the full concurrent execution experience.

7. Sessions and big R mapping

Each independently identifiable operational session can map to a big R.

                     PERSONA
                        │
                  Shared mind
                        │
       ┌────────────────┼────────────────┐
       │                │                │
   Cursor session   Hands session   Cerebral session
       R1               R2               R3
       │                │                │
   Dynamic workers  Dynamic workers  Dynamic workers

Each big R can independently expand its thinking and execution capacity.

B maintains strategic awareness across the shared mind, subject to the established B–R relationship.

The application session is not a separate intelligence. It is a separate operational pathway into the same intelligence.

One unresolved compatibility issue is that some clients, including Cursor’s BYOK integration, may not provide reliable session identifiers. Exact session-to-R mapping cannot be guaranteed without identifiable session information.

8. How this maps to hosting and runtimes

The logical architecture should remain independent of its physical deployment.

Component	Responsibility
API gateway	Authentication, protocol compatibility, routing
Durable state	Memory, boards, task registry, session identity
Inference runtime	Lobe inference, thinking lanes, Crossing
Lane scheduler	Dynamic spawning and computational allocation
Execution runtime	Tool operations, browser, desktop and shell
Verification runtime	C’s reasoning and enforcement
Application adapters	Client-specific compatibility

The same logical architecture could operate across different physical configurations.

Hosting configuration	Behavior
Single GPU	Multiple logical lanes sharing available GPU resources
Larger GPU	Greater simultaneous inference capacity
Multiple GPUs	Distributed computation with appropriate activation communication
Serverless GPU	Inference workers launched on demand
Dedicated GPU	Persistent, warm inference runtime
Local deployment	Same architecture running on local hardware
Hybrid deployment	Persistent CPU gateway with on-demand GPU inference

A logical lane must not automatically mean another model copy, another GPU or another hosting instance.

That distinction is essential for controlling cost.

The runtime should determine how to schedule the requested lanes efficiently while preserving their intended cognitive collaboration. Actual simultaneous inference capacity will depend on GPU memory, batching support, KV-cache requirements and the implementation of Crossing.

9. Streaming and asynchronous execution

Persona must preserve the independence of conversation and execution.

If L finishes speaking while R is still working, L’s response can complete normally.

For standard clients, the response must respect the protocol’s completion semantics. Ongoing native work remains a durable Persona task that can be retrieved or observed afterward.

Persona-aware applications can additionally receive live progress events, lane status and task updates.

Standard client	Persona-aware client
Normal text streaming	Normal text streaming
Standard tool calls	Standard and native tool calls
Standard completion events	Standard completion events
Internal architecture invisible	Optional architectural visualization
Client-controlled tool lifecycle	Persistent asynchronous task lifecycle
Standard cancellation	Individual task and lane controls

This allows Persona to remain compatible with existing applications while offering richer capabilities to its own applications.

10. Non-negotiable performance requirements

The internal expansion must not become an excuse for degrading the external experience.

* L must not unnecessarily wait for B, R or C.
* Spawning must not unnecessarily interrupt conversation.
* Independent operations must not be artificially queued.
* Thinking lanes must not require separate full model copies by definition.
* Additional execution workers must provide useful progress.
* Persistent memory must survive inference worker termination.
* Standard API responses must remain valid regardless of internal complexity.
* The original model’s reasoning quality must be preserved and tested against the expanded architecture.

11. The complete governing principles

Component	Governing principle
B	Distribute cognitive load across substantive dimensions to maximize reasoning completeness.
R	Distribute available work to minimize unnecessary waiting and completion time.
C	Enforce cognitive coverage, operational concurrency and correctness.
L	Maintain one coherent, responsive conversational identity.
Crossing	Preserve continuous mutual cognitive influence across distributed lanes.
Runtime	Allocate computational resources efficiently without redefining intelligence.
API	Present a normal, coherent, compatible AI model to the outside world.

Internally, Persona dynamically expands into as many cognitive and operational pathways as the problem requires. Externally, Persona remains one model, one intelligence and one coherent experience.

This is the architectural specification I would propose. It does not require changing the base model’s weights or prescribing its internal reasoning sequence.

The remaining engineering challenge is ensuring that the mandatory spawning behavior is reliably followed through model instructions, examples, C’s verification and runtime enforcement. We must also benchmark whether the resulting concurrency improves reasoning quality and execution speed without introducing activation degeneration or unacceptable computational overhead.