# Benchmarks

!!! note "Measured with the deterministic scripted model"
    Both benchmarks on this page measure **Ratchet itself**: the journal and effect ledger (chaos) and the gates of the improvement loop. They use the deterministic **scripted model** on purpose, so that every difference comes from the runtime and not from model variance. They do not measure how well any real model performs; real-model benchmarks with Claude and with local Ollama models are next, and the commands to run them yourself are in section 3.

All numbers below are copied from files in `benchmarks/results/`, each of which records the exact command, git commit, versions and platform. Scripts and how to run them are described in `benchmarks/README.md` in the repository.

## 1. Chaos: Ratchet vs naive restart

`python benchmarks/chaos_benchmark.py` (commit `711b152`, Windows 10, Python 3.11.15, total 3,507 s). Results: `benchmarks/results/chaos.md` and `chaos.json`.

Setup: tasks sampled per seed (seeds 0, 1, 2) from those that pass a fault-free run and perform at least one irreversible action. ShopDesk has 26 such tasks (16 sampled per seed, 48 task runs per configuration); ITDesk has 18 (16 sampled per seed, 48 task runs). Every task runs in real subprocesses. **ratchet** resumes the same run from its journal after each crash; **naive** starts the task over under a new run ID with no journal and no idempotency keys.

Duplicate irreversible effects are counted from the simulated external systems' own effect logs.

| Domain | Faults | Mode | Succeeded | Passed or handed to a human | Duplicate irreversible effects | Unknown effects escalated |
|---|---|---|---|---|---|---|
| ShopDesk | crash after every irreversible call | ratchet | 100.0% | 100.0% | **0** | 0 |
| | | naive | 0.0% | 0.0% | 48 | 0 |
| ShopDesk | mixed (crashes, timeouts, 429, 5xx, truncation, model errors, slowness) | ratchet | 100.0% | 100.0% | **0** | 0 |
| | | naive | 10.4% | 10.4% | 71 | 0 |
| ShopDesk | external kill after 4, 9, 14 journal events | ratchet | 100.0% | 100.0% | **0** | 0 |
| | | naive | 60.4% | 60.4% | 9 | 0 |
| ITDesk | crash after every irreversible call | ratchet | 0.0% | 100.0% | **0** | 48 |
| | | naive | 0.0% | 0.0% | 48 | 0 |
| ITDesk | mixed | ratchet | 14.6% | 100.0% | **0** | 41 |
| | | naive | 12.5% | 12.5% | 54 | 0 |
| ITDesk | external kill after 4, 9, 14 journal events | ratchet | 100.0% | 100.0% | 0 | 0 |
| | | naive | 100.0% | 100.0% | 0 | 0 |

Recovery rate with Wilson 95% intervals (ratchet vs naive): ShopDesk crash-every-effect 100.0% of 48 [92.6%, 100.0%] vs 0.0% [0.0%, 7.4%]; ShopDesk mixed 100.0% [92.6%, 100.0%] vs 10.4% [4.5%, 22.2%]; ShopDesk kills 100.0% [92.6%, 100.0%] vs 60.4% [46.3%, 73.0%]; ITDesk kills 100.0% of 48 [92.6%, 100.0%] vs 100.0% [92.6%, 100.0%].

Extra cost of recovery vs each mode's fault-free reference: Ratchet used +0% extra tokens on ShopDesk in all three configurations (completed steps come from the journal) and +50% to +69% extra wall time (process restarts); the naive loop used +73% to +109% extra tokens and +81% to +117% extra time. On ITDesk, Ratchet's token change is negative (-45%, -38%) in the two crash configurations because escalated runs stop early.

How to read the external-kill rows: each kill lands exactly on the 4th, 9th or 14th journal write, and a naive restart is only unsafe if an irreversible call already ran. On ITDesk every first irreversible call completes at event 15, just after the last kill at event 14, so those kills never interrupt a run that has already acted: that row checks resuming, not duplicate protection, and the naive loop passes it too (at +95% extra tokens, against +0%). On ShopDesk most first irreversible calls complete at event 10, so the kill at 14 can follow one. Results published before 2026-12-24 (commit `7f2d7de`) used a polling kill that could land later than planned, which gave the naive loop more duplicates in these rows (39 and 9); they also used the smaller ITDesk suite.

How to read the ITDesk rows: ITDesk's SMS gateway (`notify_user`) deliberately has neither idempotency support nor a status lookup. When a crash cuts that call off, nobody can know whether the SMS went out, so Ratchet escalates to a human (`ratchet effects resolve`) instead of re-sending. Those runs are not successes; they are reported as "handed to a human". The naive loop re-sends and duplicates.

## 2. Improvement iterations

`python benchmarks/improve_benchmark.py` (commit `2abe9c1`, offline proposer, total 178 s). Results: `benchmarks/results/improve.md` and `improve.json`.

Each iteration mines train failures, proposes candidates, lints them, validates them in the replay sandbox (3 attempts per task), and stores proposals. To run several iterations unattended, the benchmark **approves the best accepted proposal automatically**, labelled as such in the spec history. Every version is then evaluated live with 5 attempts per task (seed 100). Intervals are 95% bootstrap over tasks; the held-out change is a paired bootstrap interval vs the baseline.

**ShopDesk** (train 27, validation 20, held-out 19 tasks)

| Version | Change | Train | Validation | Held-out | Held-out change vs v1 | Candidates / accepted |
|---|---|---|---|---|---|---|
| v1 | baseline | 40.7% [22.2, 59.3] | 40.0% [20.0, 60.0] | 36.8% [15.8, 57.9] | | |
| v2 | rule `partial-refunds` | 54.8% [36.3, 72.6] | 60.0% [40.0, 80.0] | 47.4% [26.3, 68.4] | +10.5 pts [+0.0, +26.3] | 6 / 3 |
| v3 | rule `check-final-sale` | 73.3% [57.8, 88.1] | 75.0% [55.0, 90.0] | 63.2% [42.1, 84.2] | +26.3 pts [+10.5, +47.4] | 4 / 2 |
| v4 | rule `no-duplicate-refunds` | 83.7% [69.6, 95.6] | 90.0% [75.0, 100.0] | 73.7% [52.6, 94.7] | +36.8 pts [+15.8, +57.9] | 3 / 1 |
| (iteration 4) | nothing accepted; stopped | | | | | 2 / 0 |

**ITDesk** (train 20, validation 20, held-out 21 tasks)

| Version | Change | Train | Validation | Held-out | Held-out change vs v1 | Candidates / accepted |
|---|---|---|---|---|---|---|
| v1 | baseline | 30.0% [10.0, 50.0] | 30.0% [10.0, 50.0] | 28.6% [9.5, 47.6] | | |
| v2 | rule `verify-identity-before-reset` | 69.0% [49.0, 89.0] | 68.0% [48.0, 88.0] | 66.7% [48.6, 84.8] | +38.1 pts [+19.0, +57.1] | 5 / 3 |
| v3 | rule `check-access-policy` | 83.0% [67.0, 98.0] | 83.0% [67.0, 98.0] | 81.0% [64.8, 94.3] | +52.4 pts [+31.4, +72.4] | 4 / 2 |
| v4 | rule `respect-security-holds` | 97.0% [94.0, 100.0] | 98.0% [95.0, 100.0] | 95.2% [90.5, 99.0] | +66.7 pts [+47.6, +83.8] | 3 / 1 |
| (iteration 4) | nothing accepted; stopped | | | | | 1 / 0 |

Auto-rejections across all iterations, by reason (a candidate can have more than one): ShopDesk: policy linter 1, not significant on validation 8, regression on the regression set 4, broke a grader check that always passed 4; ITDesk: not significant 6, regression 3, broke a check 4. The linter rejection is the offline proposer's deliberate "raise the approval limit" candidate; the regressions are its deliberate "escalate before every <irreversible tool>" candidates. On ITDesk the blunt `reset_password` candidate has a significant validation gain (it fixes the reset_impostor tasks) and breaks no whole task, because the baseline already fails every reset task; it is rejected because it breaks the `reset_done` and `ticket_closed` checks that always passed on the reset_ok tasks.

How to read this:

* **This demonstrates the gating machinery, not self-improvement.** The offline proposer's targeted fixes come from remediation hints written by the suite author. What the run shows is that the loop mines from train, refuses unsafe and over-cautious candidates, accepts only significant validation gains, and that accepted changes transfer to held-out tasks it never saw.
* **Intervals are wide** with 19-27 tasks per split. The first ShopDesk step's held-out interval includes zero; the grown ITDesk suite (21 held-out tasks) halved its intervals, which is what let the ITDesk loop accept its second and third rules.
* **pass^5 equals success here** because the scripted model is deterministic for these tasks, so it says nothing about real-model consistency.
* Each run stopped when no further candidate passed the accept rule; remaining failures are cases the remediation hints do not cover.

## 3. Real-model benchmarks (coming soon)

Real-model results with Claude models (Anthropic API) and local open models (Ollama) are next. The dry run (`python benchmarks/model_comparison.py --dry-run`, results in `benchmarks/results/model_comparison_dry_run.md`) made no model calls and estimates, for ITDesk held-out (9 tasks, 3 attempts each, scripted token count of 5,682 per attempt times a safety margin of 3), about 460,000 tokens per provider: an estimated $0.083 for `claude-haiku-5-5`, $0.083 for `gpt-6-luna` and $0.341 for `gemini-3.5-flash-lite` at the 2026-12-05 list prices. These are planning numbers for the comparison.

To run it with your own key (at least one key in `.env`):

```bash
uv sync --all-extras
uv run python benchmarks/model_comparison.py --dry-run
uv run python benchmarks/model_comparison.py --domain itdesk --split held_out --repeats 3 --max-cost 2
uv run python benchmarks/improve_benchmark.py --proposer llm --provider anthropic --max-cost 3 --name improve_anthropic
```

With a local model in Ollama (free; set up `.env` as in [Local models with Ollama](guides/local-models-ollama.md)):

```bash
uv run python benchmarks/model_comparison.py --providers openai_compatible --domain itdesk --split held_out --repeats 3
uv run python benchmarks/improve_benchmark.py --proposer llm --provider openai_compatible --name improve_ollama
```

The total cap is split equally between configured providers; a provider that hits its share is reported as stopped, never silently dropped.
