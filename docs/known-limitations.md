# Known limitations

Honest list of what Ratchet does not do, does not do well, or has not been verified to do. Updated 2026-12-06 for version 0.1.0.

## Not verified against real services

* **Published results use the scripted model.** Every number in the README and in `benchmarks/results/` comes from the deterministic scripted model: it measures Ratchet's crash safety and gating, not real model performance. Real-model benchmarks (Claude, Ollama) are next on the roadmap; the commands to run them are in [benchmarks](benchmarks.md) and the README.
* **Provider code is tested with mocked SDK clients only.** The Anthropic (Messages API), OpenAI (Responses API), Gemini (`generate_content`) and OpenAI-compatible (Chat Completions) adapters are unit-tested against fake clients that mimic the SDK response shapes. `tests/live/` exercises them for real when you provide keys (8 tests, opt-in).
* **Gemini call path.** The current Gemini function-calling docs page shows the newer Interactions API; Ratchet uses `models.generate_content` from `google-genai`. If the live API rejects that path, the adapter needs updating ([research notes](research-notes.md)).
* **Ollama context check.** `ratchet doctor` can read the context length only of a loaded model (`/api/ps`) or from `OLLAMA_CONTEXT_LENGTH` in your shell; if neither is available it warns that the size is unknown.
* **OpenTelemetry export** is tested with an in-memory exporter, not against a live Langfuse or Phoenix instance.

## Safety boundaries

* **The policy linter compares structure, not meaning.** It catches removed or loosened rules, limits, approvals, preconditions, budgets, newly allowed irreversible tools, and removed instruction lines that contain safety words (a word-list heuristic). It does **not** judge whether a *new* rule, example, instruction or tool description subtly makes the agent less safe ("lookups are optional for small refunds"). Such changes still face replay validation, the regression set and human review, but the linter alone will not stop them.
* **The safety-line heuristic** treats an instruction line as a safety line if it contains words like "never", "do not", "must not", "escalate", "untrusted". Safety requirements phrased otherwise are not protected by it; put them in rules with `safety: true` instead, which are protected exactly.
* **Prompt injection.** Tool output, task text and trace content are passed to models as data, marked and wrapped (`<untrusted_trace>`), and the proposer's output can only be typed spec changes that then go through the linter, validation and a human. This reduces but cannot eliminate the risk that a model follows injected text at run time. The runtime policy (allowed tools, limits, approvals) is the hard boundary.
* **Effect classes are declared, not verified.** If a tool that moves money is declared `read`, Ratchet will happily re-run it on resume.

## Data handling

* **Tool arguments are journaled verbatim.** Resume must reproduce the exact call (and its idempotency key), so arguments are stored as the model produced them. Sensitive *fields* are redacted in traces and reports, but the journal keeps the arguments. Protect the workspace database like any other system of record, and do not put secrets in tool arguments.
* **Tool results are stored redacted.** Results are redacted before they reach the model, the journal and traces. A resumed run therefore sees the redacted result, exactly as the original run did; the unredacted value is not recoverable from the journal.
* **Run inputs are redacted before journaling** (secret values and known key formats), so a secret pasted into a task is not stored.

## Evaluation and statistics

* **Small suites give wide confidence intervals.** ShopDesk has 19-27 tasks per split and ITDesk 20-21, so 95% intervals are often ±10-20 points. The accept rule is conservative for this reason, and only large differences are distinguishable. With the tighter ITDesk intervals a blunt candidate such as "escalate instead of calling reset_password" clears the significance gate; it is rejected by the check-level regression gate (it breaks grader checks that always passed), not by significance.
* **The check-level regression gate needs a check that passed.** It catches a blunt fix only if some grader on an affected task passed in every baseline attempt. A suite whose graders all fail at baseline for the tasks a blunt fix would break leaves it nothing to catch.
* **The offline proposer does not discover fixes.** Its targeted candidates come from remediation hints written by the suite author. Offline improvement curves show that the gating machinery works, not that harnesses improve themselves.
* **Replay fidelity** is bounded by recordings and the domain simulator. Confirm important changes with a live eval on held-out tasks.
* **Scripted model determinism.** Repeats with the scripted model vary only where its script or the faults use the seed; pass^k on scripted runs is therefore close to pass@1 and says little about real-model variance.

## Chaos and recovery

* **ITDesk unknown-effect escalations.** ITDesk's SMS gateway (`notify_user`) has no idempotency support and no status lookup, on purpose. A crash in the middle of that call cannot be verified, so Ratchet escalates to a human instead of re-sending. The chaos benchmark reports these as "handed to a human", not as successes.
* **Crash points are at Ratchet's hooks.** Injected crashes happen at defined points (before/after a call, after an intent, before a model call). External kills (`--kill-after N`) land right after the journal write that brings the run to N events: the worker parks itself there, signals the parent and is killed from outside. Kills are therefore exact and repeatable, but they always fall between journal writes, never in the middle of a tool call; mid-call crashes are covered by the injected crash faults.
* **The run lease cannot cancel a call in flight.** A worker whose lease was taken over (after expiry or `--steal-lease`) has every later journal write refused, but a tool call it had already started still reaches the external system. It cannot overwrite the journaled result (first write wins), and a tool that honours idempotency keys does not duplicate it. If the new worker's status check runs before that late call lands, a tool that ignores idempotency keys can see the call twice; one without a status check is escalated instead of re-run.
* **Lease expiry trusts one clock and one TTL.** Expiry is judged by the journal host's clock (for SQLite, the machine running the worker), and the default lease of 300 s must outlast the longest stretch without a journal write: one model call, or one tool call with its retries. Raise `Agent(lease_ttl_s=...)` for slower calls. A dead holder is detected at once only on the same host (by process ID); elsewhere, wait for expiry or use `--steal-lease`.
* **Single-machine journal.** The SQLite backend is for one machine. Only the journal is behind a protocol (`JournalStore`); traces, recordings and proposals use SQLite directly.

## Engineering

* **Coverage of `ratchet.chaos.worker` is only partly measured (48% in the gate run).** Most of it runs in subprocesses started by chaos tests, outside the coverage tracer. It is exercised by the slow chaos tests and the chaos benchmark, but those executions are not counted.
* **The Dockerfile has not been built or run.** The Docker engine was not running on the build machine. The image build is untested.
* **Synchronous runtime.** Parallel tool calls within one model step run sequentially ([ADR 0007](adr/0007-synchronous-runtime.md)).
* **No tests are marked expected-to-fail or skipped**, apart from the opt-in live tests and import-guarded tests for optional extras (all extras are installed in the dev environment, so those run).
