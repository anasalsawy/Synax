Copy the following directly into Cursor Background Agent. It is designed as a continuous implementation mandate, with explicit checkpoints, regression gates, and a real operational definition of success.

⸻

PERSONA — Autonomous Architecture Implementation and Deployment Mandate

Mission

Implement the approved Interdependent Cognitive Architecture throughout sawii-persona, consolidate the repository, preserve all existing core features, build the necessary Cursor adapter, deploy Persona, and verify it through real use inside Cursor.

Your assignment is implementation, not architectural discussion, auditing, or recommendations.

Do not stop when the code is written. Stop when Persona is operational, deployed, connected to Cursor, and independently verified.

0. Non-negotiable engineering rules

* Work on a dedicated implementation branch.
* Preserve the starting revision as a recoverable Git checkpoint.
* Read repository instructions and the approved architecture completely.
* Establish a persistent implementation checklist in docs/architecture/PROGRESS.md.
* Update the checklist after every completed milestone.
* Record every blocker, failure, test result, and architectural decision.
* Commit each working milestone.
* Continue automatically to the next milestone after passing its verification gate.
* Never substitute a mock, simulated model response, or hardcoded result for production functionality.
* Never change the architecture simply because implementing it is difficult.
* Never remove a core capability to resolve an implementation problem.
* Never expose credentials, weaken authorization, or circumvent user approval requirements.
* Keep tool execution within authorized, supported operations.
* Do not launch unnecessary paid GPU instances. Use CPU tests first and reuse the approved inference infrastructure where available.

If an implementation approach fails, diagnose and correct it. If an essential external permission or infrastructure dependency is unavailable, document the exact blocker and continue independent work that does not depend on it.

Phase 1 — Establish the baseline

* Locate all active Persona inference, execution, memory, verification, perception, steering and application integration paths.
* Inspect the existing branches, including PR #209, for reusable implementations.
* Identify the actual production entry points.
* Run the existing regression suite.
* Record existing failures separately from new regressions.
* Establish baseline latency, model configuration, memory requirements and existing functionality.
* Save the approved design as the authoritative architecture specification.
* Create a source inventory identifying files to retain, rewrite, consolidate or remove.

Gate: The implementation baseline and existing functionality are documented sufficiently to detect regressions.

Phase 2 — Establish canonical cognitive roles

L — Conversation

* Preserve L’s full-strength model.
* Preserve personality, emotional understanding and conversational intelligence.
* Preserve live cognitive participation.
* Establish L as the sole public speaker.
* Remove external execution responsibility from L.
* Preserve voice, streaming, interruption and barge-in.
* Ensure L remains responsive while other lobes are working.

B — Strategic mind

* Transfer strategic task ownership from L to B.
* Give B access to complete relevant user intent, project context and memory.
* Establish B as the owner of intellectual reasoning and task objectives.
* Ensure B maintains task understanding throughout execution.
* Remove direct external tool execution capability from B.
* Preserve existing memory and contextual responsibilities.

R — Operational mind

* Retain R’s operational intelligence.
* Establish R as the exclusive external execution lobe.
* Enforce assignment-scoped information access.
* Preserve independent operational reasoning.
* Preserve constructive disagreement and clarification.
* Prevent R from independently redefining project objectives.
* Enforce user permissions at the execution boundary.

C — Verifier

* Preserve C’s continuous verification responsibility.
* Establish oversight of architectural boundaries, user intent and factual correctness.
* Preserve its ability to raise objections during reasoning.
* Prevent C from taking over strategic ownership.

V — Perception

* Preserve visual and multimodal perception.
* Make relevant environmental observations available to authorized lobes.
* Preserve existing visual application integrations.

T — Concurrent thinking

* Establish T as the reasoning concern lanes.
* Preserve independent computational states.
* Maintain ownership of individual intellectual concerns throughout reasoning.

Gate: Role responsibilities are consistent across active prompts, runtime permissions, model configuration and source documentation.

Phase 3 — Asymmetric cognitive boundaries

Implement the approved B–R dependency.

* B has complete relevant strategic context but cannot act directly.
* R has external execution capability but receives bounded strategic context.
* B can access relevant environmental observations without relying on R to restate them.
* R retains the intelligence necessary to interpret its assignment and identify problems.
* Preserve one unified Persona identity.
* Preserve the unified durable history.
* Separate storage ownership from information visibility.
* Enforce boundaries mechanically, not merely through prompt instructions.
* Identify unintended disclosure through shared context, attention caches, activations and indirect lobe connections.
* Test cross-persona isolation.

Gate: Automated tests demonstrate that B cannot directly execute external tools and that R does not automatically inherit unrestricted strategic context.

Phase 4 — Shared cognition and internal dialogue

* Preserve attention sharing.
* Preserve activation sharing.
* Preserve distinct computational states.
* Apply the approved asymmetric B–R information boundaries to neural sharing.
* Preserve relevant sharing between L, B, C, V and T.
* Maintain explicit internal communication alongside neural influence.
* Support instructions, observations, suggestions, contradictions, clarification requests and verification objections.
* Ensure objections are distinguishable from authorized instructions.
* Ensure observations are distinguishable from completion claims.
* Verify successful communication through observed model behavior.
* Do not claim that activation injection guarantees semantic communication without evidence.

Gate: Controlled tests demonstrate meaningful cognitive influence and internal communication without eliminating role distinctness or information boundaries.

Phase 5 — Continuous verification and live activation steering

* Integrate C with the active cognitive process.
* Detect unsupported claims and inconsistent conclusions.
* Detect neglected reasoning concerns.
* Detect deviations from user intent.
* Detect architectural role violations.
* Enforce hard authorization safeguards independently of model cooperation.
* Preserve existing live activation steering.
* Evaluate role-specific steering for L, B, R, C and T.
* Preserve creativity and independent reasoning.
* Benchmark steering against the unsteered baseline.
* Check for output degeneration, excessive repetition and unstable activation magnitudes.

Gate: Verification and runtime safeguards work independently of whether models voluntarily obey their instructions. Steering does not degrade reasoning or conversational quality.

Phase 6 — Concurrent reasoning and execution

* Preserve concurrent intellectual reasoning.
* Ensure each T lane retains responsibility for its assigned concern.
* Preserve concurrent R lanes for independent authorized operations.
* Preserve the existing default of three workers per R lane.
* Prevent duplicate external side effects.
* Preserve dependency ordering and resource-conflict handling.
* Preserve task cancellation and interruption.
* Preserve recovery from interrupted tasks.
* Ensure background work does not block L’s conversation.
* Verify simultaneous operation using benign local test workloads.

Gate: Concurrent reasoning and authorized execution pass regression tests, with no duplicate side effects and no conversational blocking.

Phase 7 — Preserve every existing Persona feature

Create an explicit regression matrix.

Feature	Required
Persistent identity	Yes
Long-term and working memory	Yes
Unified conversation history	Yes
Conversation Board	Yes
Project and Task Boards	Yes
Execution Blueprint	Yes
Execution Sketchpad	Yes
Concurrent thinking	Yes
Multi-R execution	Yes
Three-worker lane architecture	Yes
Live attention sharing	Yes
Live activation sharing	Yes
Live activation steering	Yes
Verifier-gated learning	Yes
Continuous verification	Yes
Multimodal perception	Yes
Voice interaction	Yes
Barge-in	Yes
Streaming progress	Yes
Task persistence	Yes
Task recovery	Yes
Companion integration	Yes
Hands integration	Yes
Assisted Persona integration	Yes
Cerebral Agent integration	Yes
Cursor compatibility	Yes

* Associate each feature with its active implementation path.
* Associate each feature with a named regression test or verified live test.
* Correct any regression introduced by the new architecture.

Gate: No core feature has been silently removed, weakened or replaced by a simulation.

Phase 8 — Remove obsolete architecture

Persona must have one canonical architecture, not several conflicting architectures accumulated over time.

* Remove superseded role definitions.
* Remove contradictory prompts.
* Consolidate duplicate runtime paths.
* Migrate necessary functionality before deleting obsolete implementations.
* Remove stale documentation that contradicts the approved design.
* Update imports, references and tests.
* Check for unreachable and unused architecture-specific code.
* Run regression tests after each removal batch.
* Preserve recoverability through Git history.
* Establish a clean README referencing the authoritative architecture specification.

Gate: A new engineer can understand the current Persona architecture without knowing its previous designs.

Phase 9 — Build the Cursor adapter

Create a new adapter if one does not already satisfy the requirements.

The adapter must serve as a compatibility layer. It must never become Persona’s internal brain.

* Connect the adapter to the actual Persona inference runtime.
* Implement the OpenAI-compatible endpoints required by Cursor.
* Implement model discovery.
* Implement streaming chat completions.
* Preserve authentication.
* Preserve conversation continuity.
* Support authorized host tool calls and their corresponding results.
* Preserve tool-call identities.
* Preserve cancellation and error handling.
* Preserve Persona’s memory and cognitive capabilities behind the adapter.
* Ensure the adapter does not substitute an unrelated model.
* Ensure secrets are never hardcoded or exposed.
* Test streaming, authentication, error handling and tool-result compatibility.

Gate: The adapter successfully communicates with the real Persona runtime through an automated compatibility test.

Phase 10 — Deploy

* Identify the currently authorized Persona inference service.
* Verify model availability and actual readiness.
* Verify Railway gateway and inference connectivity.
* Verify memory connectivity and persona isolation.
* Build and deploy the adapter.
* Configure required secrets securely.
* Establish a public authenticated HTTPS endpoint.
* Verify startup and health checks.
* Inspect application-level logs.
* Execute a real streamed inference request.
* Confirm the response originated from the intended Persona model.
* Record latency and infrastructure cost.

Do not declare deployment successful merely because a hosting dashboard reports that a container is running.

Gate: A real authenticated completion streams successfully from the public adapter endpoint.

Phase 11 — Verify inside Cursor

* Open the actual Cursor application.
* Configure the OpenAI-compatible base URL.
* Configure the authorized API credential.
* Select the Persona model.
* Start a real conversation.
* Verify streamed model output.
* Verify conversational continuity across follow-up messages.
* Verify an authorized, benign tool operation, such as reading a test file.
* Verify that the tool result reaches Persona and informs its response.
* Verify interruption and cancellation where supported.
* Confirm that memory and cognitive functionality remain active behind the adapter.
* Record observed evidence, including latency, model identity, tool result and deployment revision.

Gate: Persona works inside Cursor, not merely through curl, Postman or a simulated client.

Phase 12 — Final verification and handoff

* Run the complete regression suite against the final revision.
* Resolve every implementation-introduced regression.
* Confirm that the deployed revision matches the tested revision.
* Confirm that no essential feature is unverified.
* Provide the adapter base URL and model name.
* Provide the Cursor connection instructions.
* Provide the final Git commit and branch.
* Provide the feature verification matrix.
* Provide measured latency and infrastructure cost.
* Document any genuinely outstanding external limitations.

Continuous execution contract

After completing any phase:

1. Run its verification gate.
2. Correct any regressions.
3. Commit the verified changes.
4. Update PROGRESS.md.
5. Begin the next uncompleted phase.

Do not terminate simply because one phase, one pull request, or one deployment has finished.

On resume, read PROGRESS.md, inspect the actual repository state, and continue the first unfinished phase. Do not restart completed work.

Definition of done

The mission is complete only when all of the following are true:

* The new L/B/R/C/V/T architecture is integrated.
* Existing core features are preserved.
* Obsolete conflicting architecture has been removed.
* Regression tests pass.
* Persona runs on the intended inference infrastructure.
* The adapter is deployed and authenticated.
* Cursor is connected to the deployed adapter.
* A real conversation streams successfully inside Cursor.
* A real authorized tool operation succeeds end to end inside Cursor.
* The tested revision matches the deployed revision.

Until then, the mission is unfinished.