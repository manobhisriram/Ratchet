# Ratchet

**A crash-safe runtime for tool-using AI agents that improves its own harness from failures, safely.**

[![CI](https://github.com/manobhisriram/Ratchet/actions/workflows/ci.yml/badge.svg)](https://github.com/manobhisriram/Ratchet/actions/workflows/ci.yml)
[![Docs](https://github.com/manobhisriram/Ratchet/actions/workflows/docs.yml/badge.svg)](https://manobhisriram.github.io/Ratchet/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python 3.11 | 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)

**Documentation: [manobhisriram.github.io/Ratchet](https://manobhisriram.github.io/Ratchet/)**

AI agents that take real actions (refunds, emails, password resets, access grants) fail in two ways:

* **The process dies in the middle of the work.** The machine restarts, the model API returns 429, a tool times out. A typical agent loop starts over and refunds the customer twice.
* **The harness is wrong.** The instructions miss a policy edge case or the tool policy is too loose, and the same mistake repeats until someone notices.

Ratchet fixes the first with a **durable journal and an effect ledger**. Every model and tool call is journaled before and after it runs, side effects carry deterministic idempotency keys, and a resumed run never repeats completed work. When it cannot know whether an irreversible call happened, it asks a human instead of guessing.

It fixes the second with an **improvement loop that only moves forward**. It mines failures, proposes changes to a declarative harness spec (never to code), lints them for safety, validates them in a record/replay sandbox with confidence intervals and a regression set, and applies them only after a human approves.

## Results

Every number in this section is copied from a results file in [`benchmarks/results/`](benchmarks/results/). Each file records the exact command, git commit, Ratchet and Python versions, and platform. Full tables: [docs/benchmarks.md](docs/benchmarks.md).

### 1. Crash safety: Ratchet vs a naive restart

The chaos benchmark runs each task in real subprocesses and disrupts it with injected crashes, external process kills (`kill` from the parent at 4, 9 and 14 journal events), and fault injection: timeouts, 429s, 5xx, truncated output, model errors and slowness. **ratchet** resumes the same run from its journal; **naive** starts the task over, the way a typical agent loop does. Duplicate irreversible effects are counted from the external systems' own effect logs.

| Domain | Disruption | Duplicate irreversible actions (ratchet / naive) | Recovered (ratchet / naive) | Passed or handed to a human (ratchet / naive) |
|---|---|---|---|---|
| ShopDesk | crash after every irreversible call | **0** / 48 | **100.0%** / 0.0% | 100.0% / 0.0% |
| ShopDesk | mixed faults | **0** / 71 | **100.0%** / 10.4% | 100.0% / 10.4% |
| ShopDesk | external kills | **0** / 9 | **100.0%** / 60.4% | 100.0% / 60.4% |
| ITDesk | crash after every irreversible call | **0** / 48 | 0.0% / 0.0% | **100.0%** / 0.0% |
| ITDesk | mixed faults | **0** / 54 | 14.6% / 12.5% | **100.0%** / 12.5% |
| ITDesk | external kills | 0 / 0 | 100.0% / 100.0% | 100.0% / 100.0% |

<sub>Seeds 0-2; 48 task runs per row (288 disrupted task runs per mode in total). ShopDesk recovery with Ratchet: 100.0% of 48, Wilson 95% interval [92.6%, 100.0%], in every configuration. Source: [`chaos.md`](benchmarks/results/chaos.md), [`chaos.json`](benchmarks/results/chaos.json) (commit `711b152`, Windows 10, Python 3.11.15, 3,507 s).</sub>

Across all 288 disrupted task runs, Ratchet executed **zero** duplicate irreversible actions; the naive loop executed 230. Ratchet answers completed steps from the journal, so recovery cost **+0% extra tokens** on ShopDesk, against +73% to +109% for the naive loop. ITDesk's SMS gateway can neither deduplicate nor report whether a message went out, so when a crash cuts that call off Ratchet hands the run to a human (89 runs) instead of risking a second message. Those runs are counted as handed over, not as recovered. The ITDesk external-kill row shows no difference in safety between the two: on ITDesk every first irreversible call completes at event 15, just after the last kill at event 14, so those kills never interrupt a run that has already acted, and restarting from scratch is safe there (it only costs more tokens).

This benchmark tests Ratchet's journal and effect ledger, so it uses Ratchet's **deterministic scripted model on purpose**. Crash safety must not depend on which model is used. With the model's decisions held fixed, every difference between the two columns comes from the runtime.

### 2. Improvement loop: the safety gates at work

Each iteration mines failures from the train split, proposes candidate spec changes, and runs every candidate through three automatic gates in the replay sandbox: the **policy linter** (no weakened safety rules, limits or approvals), the **regression check** (no task that passed before may fail, and no individual grader check that always passed may start failing), and the **significance test** (paired bootstrap gain on the validation split). Held-out tasks are never mined and never used to decide; they only measure transfer.

| Domain | Version | Change | Held-out success | Change vs baseline (paired 95% CI) |
|---|---|---|---|---|
| ShopDesk | v1 | baseline | 36.8% [15.8, 57.9] | |
| | v2 | rule `partial-refunds` | 47.4% [26.3, 68.4] | +10.5 pts [+0.0, +26.3] |
| | v3 | rule `check-final-sale` | 63.2% [42.1, 84.2] | +26.3 pts [+10.5, +47.4] |
| | v4 | rule `no-duplicate-refunds` | 73.7% [52.6, 94.7] | **+36.8 pts [+15.8, +57.9]** |
| ITDesk | v1 | baseline | 28.6% [9.5, 47.6] | |
| | v2 | rule `verify-identity-before-reset` | 66.7% [48.6, 84.8] | +38.1 pts [+19.0, +57.1] |
| | v3 | rule `check-access-policy` | 81.0% [64.8, 94.3] | +52.4 pts [+31.4, +72.4] |
| | v4 | rule `respect-security-holds` | 95.2% [90.5, 99.0] | **+66.7 pts [+47.6, +83.8]** |

| Gate outcome (all iterations, both domains) | Candidates |
|---|---|
| Proposed | 28 |
| Rejected automatically | **16** |
| … not significant on validation | 14 |
| … broke a grader check that always passed | 8 |
| … broke a task in the regression set | 7 |
| … blocked by the policy linter | 1 |
| Passed every gate | 12 (best one per iteration applied: 6) |

<sub>Held-out: 19 ShopDesk tasks and 21 ITDesk tasks, 5 attempts per task, 95% bootstrap intervals over tasks. Validation in the replay sandbox used 3 attempts per task. A candidate can fail more than one gate. The loop stopped when no further candidate passed. Source: [`improve.md`](benchmarks/results/improve.md), [`improve.json`](benchmarks/results/improve.json) (commit `73d0765`, scripted model, offline proposer, 243 s).</sub>

The gates did what they are for. The linter blocked a candidate that raised the refund approval threshold. The regression check blocked "escalate before every refund" and "escalate before every reset_password", which hide failures by refusing to act. The reset one is the subtle case: the baseline already fails every reset task, so no whole task gets worse, but the blunt rule stops the resets themselves, and the check-level part of the gate sees that the "password was reset" and "ticket closed" checks that always passed now fail. The significance test turned down 14 changes whose validation gain could not be told apart from noise. Only changes that passed all three were applied, and each one improved held-out tasks the loop never saw. This run uses the deterministic offline proposer, whose targeted fixes come from remediation hints written by the suite author: it proves the gating machinery, and leaves discovering fixes to the LLM proposer (`--proposer llm`). ShopDesk intervals are unchanged; the grown ITDesk suite halved its held-out interval, which is what let the ITDesk loop accept its second and third rules. The first ShopDesk step's interval still touches zero.

### 3. Engineering quality

| | |
|---|---|
| Tests | **250 passed**, plus 8 opt-in live-provider tests, on every CI job |
| Coverage | **93.5%** of `src/ratchet` (the CI gate requires 90%) |
| Static checks | ruff lint and format (including Markdown code blocks), pyright in strict mode: 0 errors |
| Platforms | [CI](https://github.com/manobhisriram/Ratchet/actions/workflows/ci.yml) runs the full gate on Linux, macOS and Windows with Python 3.11, 3.12, 3.13 and 3.14 |
| Domains | ShopDesk (66 tasks) and ITDesk (61 tasks), each split into train, validation and held-out |

## Real-model benchmarks (coming soon)

Next up are the same benchmarks with Claude models through the Anthropic API and with open models running locally in Ollama. The commands are ready today, so you can run them with your own key or your own Ollama install. Every real-model command has a hard cost cap, and the dry run prices a comparison before anything is spent: about $0.08 for `claude-haiku-5-5` on ITDesk held-out with 3 attempts per task ([estimate](benchmarks/results/model_comparison_dry_run.md)).

```bash
# Claude (needs ANTHROPIC_API_KEY in .env)
uv sync --all-extras
uv run python benchmarks/model_comparison.py --dry-run
uv run python benchmarks/model_comparison.py --providers anthropic --domain itdesk --split held_out --repeats 3 --max-cost 2
uv run python benchmarks/improve_benchmark.py --proposer llm --provider anthropic --max-cost 3 --name improve_anthropic

# Ollama (free, local; see the guide below for .env settings)
uv run python benchmarks/model_comparison.py --providers openai_compatible --domain itdesk --split held_out --repeats 3
uv run python benchmarks/improve_benchmark.py --proposer llm --provider openai_compatible --name improve_ollama
```

## Quick start (offline, no keys)

```bash
uv sync                      # Python 3.11+
uv run ratchet doctor
uv run ratchet demo          # crash recovery vs naive restart, then improvement iterations
```

Step by step:

```bash
uv run ratchet init                                   # workspace + spec v1 (ShopDesk)
uv run ratchet run --task sd-001-simple               # one journaled run
uv run ratchet eval --record --repeats 3              # success, pass@k, pass^k with 95% CIs; record traces
uv run ratchet improve                                # mine train failures -> propose -> lint -> validate in replay
uv run ratchet review                                 # proposals with evidence
uv run ratchet approve prop_... --reason "matches the refund policy"
uv run ratchet rollback --to 1                        # any time; history is kept
uv run ratchet chaos --tasks 10                       # real subprocess crashes vs naive restart
```

Add `-d itdesk` to any command for the second domain.

## Free local models with Ollama

Install [Ollama](https://ollama.com), pull a model with the **tools** tag, and give the Ollama server enough context (`OLLAMA_CONTEXT_LENGTH=16384` or more; Ollama's default on GPUs under 24 GiB of VRAM is 4096). Then in `.env`:

```bash
RATCHET_PROVIDER=openai_compatible
OPENAI_COMPAT_BASE_URL=http://localhost:11434/v1
OPENAI_COMPAT_API_KEY=ollama
RATCHET_OPENAI_COMPAT_MODEL=qwen3:4b      # any model with the "tools" tag
```

```bash
uv sync --extra openai
uv run ratchet doctor                       # reads the server's context length and warns if it is too small
uv run ratchet run --task sd-001-simple
```

Guide: [docs/guides/local-models-ollama.md](docs/guides/local-models-ollama.md).

## Claude, OpenAI and Gemini

```bash
cp .env.example .env                                  # add ANTHROPIC_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY
uv sync --extra anthropic                             # or openai, gemini, all
uv run ratchet doctor
uv run ratchet run --task sd-001-simple --provider anthropic --max-cost 0.10
uv run ratchet eval --provider anthropic --split held_out --repeats 3 --max-cost 1.00
uv run ratchet eval --provider anthropic --record --repeats 1 --max-cost 1.00
uv run ratchet improve --provider anthropic --proposer llm --max-cost 2.00
```

Every real-model command is capped by `--max-cost` (default `RATCHET_MAX_COST_USD` = 2 USD). Defaults are each vendor's cheapest current model as of 2026-12-05: `claude-haiku-5-5`, `gpt-6-luna`, `gemini-3.5-flash-lite` ([research notes](docs/research-notes.md)). Guide: [docs/guides/real-models.md](docs/guides/real-models.md).

## Wrap your own agent

```python
from ratchet import Agent, EffectClass, HarnessSpec, PolicySpec, SQLiteJournal, ToolContext, create_provider, load_settings, tool


@tool(effect=EffectClass.IRREVERSIBLE, status_check=invoice_status)
def send_invoice(customer_id: str, amount: float, ctx: ToolContext) -> dict:
    """Send an invoice."""
    return billing.send(customer_id, amount, idempotency_key=ctx.idempotency_key)


spec = HarnessSpec(name="billing", instructions="You send invoices.", policy=PolicySpec(allowed_tools=["send_invoice"]))
agent = Agent(spec=spec, model=create_provider(load_settings()), tools=[send_invoice], journal=SQLiteJournal(".ratchet/ratchet.db"))
result = agent.run("Invoice customer C042 for their open balance.")
# after a crash, from any process:
agent.resume(result.run_id)
```

Runnable version: [`examples/wrap_existing_agent.py`](examples/wrap_existing_agent.py). Guide: [docs/guides/wrap-existing-agent.md](docs/guides/wrap-existing-agent.md).

## How it works

```mermaid
flowchart TB
    subgraph Runtime["Crash-safe runtime"]
        direction LR
        A[Agent step] --> P{Policy}
        P -- allowed --> J[(Journal and<br/>effect ledger)]
        J --> T[Tool call with<br/>idempotency key]
        T --> J
        J -. crash .-> R[Resume: answer done steps<br/>from the journal, reconcile<br/>the interrupted one]
        R --> A
    end
    subgraph Loop["Improvement loop"]
        direction LR
        F[Mine train failures] --> C[Cluster] --> X[Propose spec change]
        X --> L{Linter} --> V{Replay validation:<br/>regression set +<br/>significance test}
        V --> H{Human approval}
        H -- approve --> S[New spec version]
    end
    Runtime -. eval runs on the train split .-> Loop
    Loop -- approved spec version --> Runtime
```

* **Journal and effect ledger.** Intent before, result after, in SQLite (WAL, fsync on commit). Resume answers completed steps from the journal. An interrupted step is reconciled by effect class: reads and idempotent writes re-run (same key); irreversible calls are checked with the tool's status check, or escalated to a human if there is none. [More](docs/concepts/journal-and-effects.md)
* **Policy.** Tools must be explicitly allowed; irreversible tools can be capped, gated behind human approval and ordered. Limits fail closed. [More](docs/concepts/policy.md)
* **Harness spec.** Instructions, rules, tool descriptions, examples, context, retry, budgets and policy in one YAML file, versioned, diffable and roll-backable. It is the only thing the improvement loop can change. [More](docs/concepts/harness-spec.md)
* **Replay sandbox.** Candidates are evaluated against recordings, with a simulator fallback and a hard guard that refuses real tool calls. [More](docs/concepts/replay.md)
* **Improvement loop.** Train-only mining, validation-only decisions with a paired bootstrap test, a growing regression set, held-out for reporting only, a safety linter, and human approval. Trace content reaches the proposer only as wrapped, untrusted data. [More](docs/concepts/improvement-loop.md)
* **Observability.** OpenTelemetry GenAI span names and attributes stored locally, optional export to Langfuse, Phoenix or any OTLP backend; secrets are redacted in traces, reports, run status, CLI output and model prompts (journaled tool arguments are kept verbatim so resume can reproduce the call; see [known limitations](docs/known-limitations.md)). [More](docs/guides/observability.md)

Architecture: [ARCHITECTURE.md](ARCHITECTURE.md). Decisions: [docs/adr](docs/adr/index.md).

## Roadmap

* **Real-model benchmark results** with Claude models and with local open models in Ollama, published as results files like the ones above.
* **Separate agent and proposer models**, so a small agent model can be improved by a stronger proposer (today the LLM proposer uses the agent's model).
* **Postgres backend** for the journal, traces and proposals, for multi-machine deployments (the journal already sits behind the `JournalStore` protocol).
* **Larger task suites** for tighter confidence intervals.
* **More domains** beyond customer support (ShopDesk) and IT help desk (ITDesk).

## Documentation

Online at **[manobhisriram.github.io/Ratchet](https://manobhisriram.github.io/Ratchet/)**. Locally: `uv sync --group docs && uv run mkdocs serve`, or read [docs/](docs/index.md) directly: getting started, concepts, guides, [CLI reference](docs/cli.md), [configuration](docs/configuration.md), [known limitations](docs/known-limitations.md), [related work](docs/related-work-research.md).

## Development

```bash
uv sync --all-extras --group docs
uv run ruff check . && uv run ruff format --check . && uv run pyright
uv run pytest --cov                       # includes slow subprocess tests; coverage gate 90%
RATCHET_LIVE_TESTS=1 uv run pytest tests/live -m live    # real providers, needs keys
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
