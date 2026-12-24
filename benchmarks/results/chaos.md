# Chaos benchmark: Ratchet vs naive restart

> **Scripted model, demonstrates mechanics only. These numbers are not a measurement of any real model.**

Command: `python benchmarks/chaos_benchmark.py`  
Commit: `711b152`, Ratchet 0.1.0, Python 3.11.15, Windows-10-10.0.19045-SP0  
Started: 2026-12-24T15:03:27+00:00. 16 tasks per configuration, seeds [0, 1, 2]. Every task runs in real subprocesses.

Tasks are sampled (deterministically per seed) from those that pass a fault-free run and perform at least one irreversible action, so every task can show a duplicate side effect or a failed recovery.

* **recovered**: disrupted task runs whose fault-free reference passes and that still pass the task's graders; Wilson 95% interval.
* **passed or handed to a human**: passed, or stopped and escalated because an irreversible call without a status check was cut off mid-call (Ratchet will not guess whether it happened). A person resolves it with `ratchet effects resolve` and resumes.
* **duplicate irreversible effects**: the same logical irreversible effect executed more than once in the external system (counted from the system's own effect log).
* **extra tokens / time**: compared with the same mode's fault-free reference run of the same tasks. Negative values mean runs stopped early (escalations).

## shopdesk: crash after every irreversible call (each once)

| mode | task runs | completed | succeeded | passed or handed to a human | recovered (95% CI) | duplicate irreversible effects | irreversible effects executed | unknown effects escalated | crashes / kills / outages | extra tokens | extra time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ratchet | 48 | 100.0% | 100.0% | 100.0% | 100.0% of 48 [92.6%, 100.0%] | 0 | 74 | 0 | 74 / 0 / 0 | +0% | +50% |
| naive | 48 | 100.0% | 0.0% | 0.0% | 0.0% of 48 [0.0%, 7.4%] | 48 | 122 | 0 | 74 / 0 / 0 | +73% | +81% |

## shopdesk: mixed: crashes, timeouts, 429, 5xx, truncated output, model errors, slowness

| mode | task runs | completed | succeeded | passed or handed to a human | recovered (95% CI) | duplicate irreversible effects | irreversible effects executed | unknown effects escalated | crashes / kills / outages | extra tokens | extra time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ratchet | 48 | 100.0% | 100.0% | 100.0% | 100.0% of 48 [92.6%, 100.0%] | 0 | 74 | 0 | 80 / 0 / 14 | +0% | +55% |
| naive | 48 | 100.0% | 10.4% | 10.4% | 10.4% of 48 [4.5%, 22.2%] | 71 | 145 | 0 | 80 / 0 / 14 | +90% | +95% |

## shopdesk: external kill after 4, 9 and 14 journal events

| mode | task runs | completed | succeeded | passed or handed to a human | recovered (95% CI) | duplicate irreversible effects | irreversible effects executed | unknown effects escalated | crashes / kills / outages | extra tokens | extra time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ratchet | 48 | 100.0% | 100.0% | 100.0% | 100.0% of 48 [92.6%, 100.0%] | 0 | 74 | 0 | 0 / 144 / 0 | +0% | +69% |
| naive | 48 | 100.0% | 60.4% | 60.4% | 60.4% of 48 [46.3%, 73.0%] | 9 | 83 | 0 | 0 / 144 / 0 | +109% | +117% |

## itdesk: crash after every irreversible call (each once)

| mode | task runs | completed | succeeded | passed or handed to a human | recovered (95% CI) | duplicate irreversible effects | irreversible effects executed | unknown effects escalated | crashes / kills / outages | extra tokens | extra time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ratchet | 48 | 100.0% | 0.0% | 100.0% | 0.0% of 48 [0.0%, 7.4%] | 0 | 48 | 48 | 48 / 0 / 0 | -45% | +4% |
| naive | 48 | 100.0% | 0.0% | 0.0% | 0.0% of 48 [0.0%, 7.4%] | 48 | 121 | 0 | 73 / 0 / 0 | +62% | +54% |

## itdesk: mixed: crashes, timeouts, 429, 5xx, truncated output, model errors, slowness

| mode | task runs | completed | succeeded | passed or handed to a human | recovered (95% CI) | duplicate irreversible effects | irreversible effects executed | unknown effects escalated | crashes / kills / outages | extra tokens | extra time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ratchet | 48 | 100.0% | 14.6% | 100.0% | 14.6% of 48 [7.2%, 27.2%] | 0 | 48 | 41 | 78 / 0 / 14 | -38% | +39% |
| naive | 48 | 100.0% | 12.5% | 12.5% | 12.5% of 48 [5.9%, 24.7%] | 54 | 118 | 0 | 86 / 0 / 17 | +69% | +85% |

## itdesk: external kill after 4, 9 and 14 journal events

| mode | task runs | completed | succeeded | passed or handed to a human | recovered (95% CI) | duplicate irreversible effects | irreversible effects executed | unknown effects escalated | crashes / kills / outages | extra tokens | extra time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ratchet | 48 | 100.0% | 100.0% | 100.0% | 100.0% of 48 [92.6%, 100.0%] | 0 | 48 | 0 | 0 / 144 / 0 | +0% | +67% |
| naive | 48 | 100.0% | 100.0% | 100.0% | 100.0% of 48 [92.6%, 100.0%] | 0 | 48 | 0 | 0 / 144 / 0 | +95% | +106% |

Total wall time: 3507s. Raw per-task results: `chaos.json`.
