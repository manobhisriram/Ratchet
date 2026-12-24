# Changelog

All notable changes are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Run leases ([#7](https://github.com/manobhisriram/Ratchet/issues/7)): every `run`/`resume` takes a lease on the run with a fresh token; each journal write is checked against it in the same transaction and renews it. A second `resume` while the lease is live fails with `LeaseHeldError` before any model or tool call. Expired leases, and leases of a process on the same host that has exited, are taken over; `ratchet resume --steal-lease` takes over a live one. A worker that lost its lease gets `LeaseLostError` on its next write and stops. Takeovers are journaled (`lease_taken_over`). Design and regression scenario from @exitliqllm.
- Check-level regression gate: a candidate is also rejected when it breaks a train or validation grader check that passed in every attempt before. It rejects blunt "escalate instead of acting" candidates that only break tasks already failing for another reason, such as "escalate instead of calling reset_password" on the grown ITDesk suite. `AcceptanceConfig.check_regressions` (default on); `EvalReport.per_check_success`.
- ITDesk task suite grown from 29 to 61 tasks (train 20, validation 20, held-out 21, balanced across the six scenarios with three reset-for-other transfer tasks and more varied ticket phrasings), halving the improvement benchmark's held-out confidence intervals. The over-cautious "escalate before every reset_password" candidate that then cleared the significance gate is rejected by the check-level regression gate below. ([#11](https://github.com/manobhisriram/Ratchet/pull/11), closes [#6](https://github.com/manobhisriram/Ratchet/issues/6), thanks @Daronely)
- Separate proposer model for the improvement loop: `ratchet improve --proposer-provider/--proposer-model` and `RATCHET_PROPOSER_PROVIDER`/`RATCHET_PROPOSER_MODEL`, with matching options in `benchmarks/improve_benchmark.py`. Without them the proposer reuses the agent's model, as before. Agent and proposer share one cost cap. ([#9](https://github.com/manobhisriram/Ratchet/pull/9), thanks @AryaLolusare2712)

### Changed

- Chaos benchmark re-run on current `main` with exact external kills and the grown ITDesk suite: 288 disrupted task runs per mode (was 198), 0 duplicate irreversible actions with Ratchet and 230 with the naive restart. The naive baseline does better under external kills than previously published (ShopDesk 60.4% recovered, was 18.8%; ITDesk 100.0%, was 0.0%), because exact kills no longer land late; the docs explain how to read those rows.

### Fixed

- `--model` was ignored when `--provider` was passed explicitly; it now applies to the chosen provider. ([#9](https://github.com/manobhisriram/Ratchet/pull/9))
- A late tool result (from a worker that returns after another one took over the run) no longer overwrites the effect ledger: the first recorded result wins for both the journal event and the effect, so they cannot disagree. Reported in [#7](https://github.com/manobhisriram/Ratchet/issues/7), thanks @exitliqllm.
- Chaos external kills (`--kill-after`) could be missed: the parent polled the journal, and a worker could finish or hold the write lock between polls. The worker now parks right after the journal write that reaches the planned event and the parent kills it on that signal, so every planned kill lands at an exact, repeatable point. This also fixes a flaky test. ([#10](https://github.com/manobhisriram/Ratchet/issues/10))
- An `Agent` shared between threads could execute two runs at once: it was only marked busy after its lease was acquired. The first run to finish then cleared the other's lease token, so the other run's later writes were not checked against its lease, even after a takeover. The agent is now reserved before the lease is acquired. Reported in [#14](https://github.com/manobhisriram/Ratchet/pull/14), thanks @exitliqllm.

## [0.1.0] - 2026-12-06

First public release.

### Added

- Journaled agent runtime: intent/result journal in SQLite (WAL, `synchronous=FULL`), effect ledger with deterministic idempotency keys, resume with reconciliation by effect class, status checks, escalation of unknown irreversible effects, human approvals, budgets, retries, deterministic context compaction.
- Declarative harness spec with typed changes, versioned store, diff and rollback.
- Runtime policy engine and a policy linter that rejects safety weakenings unless a named human overrides.
- Evals: task suites as data, state/trajectory/outcome/LLM-judge graders, pass@k, pass^k, bootstrap confidence intervals, paired comparisons.
- Record/replay sandbox with simulator fallback and a hard guard against real tool calls.
- Improvement loop: train-only failure mining, clustering, offline and LLM proposers, replay validation with an accept rule and regression set, proposals with evidence, human approve/reject.
- Chaos testing in real subprocesses with crash, kill, timeout, rate-limit, 5xx, malformed-output, model-error and slowness faults, against a naive restart baseline.
- Providers: Anthropic, OpenAI, Gemini, OpenAI-compatible, scripted; cost accounting and caps.
- Tracing with OpenTelemetry GenAI attribute names, local trace store, optional OTel/Langfuse export; secrets redacted in traces, reports, run status, CLI output and model prompts.
- MCP tool loading; self-contained HTML/Markdown/JSON reports.
- Reference domains ShopDesk (66 tasks) and ITDesk (29 tasks).
- CLI: `init`, `doctor`, `run`, `resume`, `runs`, `eval`, `replay`, `chaos`, `improve`, `review`, `approve`, `reject`, `rollback`, `spec`, `approvals`, `effects`, `traces`, `report`, `demo`.
- Benchmarks (chaos, improvement, model comparison) with results saved in `benchmarks/results/`.
- Local models with Ollama: guide (`docs/guides/local-models-ollama.md`); `ratchet doctor` reads the Ollama server's context length and warns when it is below 8,192 tokens; the placeholder key `ollama` is not treated as a secret.
- Eval runs close every SQLite connection they open (replay attempts leaked one in-memory journal each; Python 3.13+ reported them as `ResourceWarning`).
- Hardening from an independent pre-release review: a human-resolved effect is never re-executed more than once; concurrent resumes of one run execute each tool intent once; policy limits fail closed on non-numeric arguments; untrusted trace text cannot escape the proposer's data wrappers; run status, CLI tables and OTLP header values are redacted; overriding the linter requires a written reason.

[Unreleased]: https://github.com/manobhisriram/Ratchet/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/manobhisriram/Ratchet/releases/tag/v0.1.0
