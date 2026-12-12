# Chaos testing

`ratchet chaos` runs tasks in **real subprocesses** under a fault schedule and compares two runtimes:

* **ratchet**: after a crash, a new process resumes the same run from the journal (effect ledger, idempotency keys, status checks, escalation of unknown effects);
* **naive**: after a crash, a new process starts the task over under a new run ID, with no journal for recovery and no idempotency keys. This is what a typical agent loop does.

Crashes are real: the worker calls `os._exit` (no cleanup, no `finally`). With `--kill-after 6,14` the parent also kills workers from outside (`TerminateProcess` on Windows, `SIGKILL` on POSIX) once the run reaches that many journal events. The kill point is exact: the worker parks itself right after the journal write that reaches the count and signals the parent, which then kills it. A worker that crashes or finishes before reaching the count is not killed.

## Fault schedules

Schedules are data (`FaultSchedule`, loadable from YAML). Built in:

| Schedule | Faults |
|---|---|
| `none` | No faults (reference run). |
| `crash-mid-effect` | Crash right after the first irreversible call ran but before its result was recorded: the worst case for duplicate side effects. |
| `crash-every-effect` | The same after *every* irreversible call (each one once), so follow-ups such as the confirmation email are hit too. |
| `standard` | A mix: crash after an irreversible call (p=0.7), crash before a model call (0.15), crash after an idempotent-write intent (0.3), timeout after an irreversible call (0.5), rate limits (0.2), 5xx on reads (0.3), truncated read output (0.2), model errors (0.1), slow calls (0.1). |

Faults are **seedable** (whether a probabilistic fault fires is a pure function of seed, task, step and fault) and **fire once** (each firing is journaled before it takes effect, so a resumed run does not crash at the same point forever).

A schedule file:

```yaml
name: my-schedule
seed: 7
faults:
  - {id: crash-after-refund, kind: crash, tool: issue_refund, phase: after_call}
  - {id: flaky-lookup, kind: server_error, effect: read, probability: 0.3}
```

## Metrics

* **completed / succeeded**: per task run, after all restarts.
* **recovered**: among disrupted task runs whose fault-free reference run passes, the share that still pass the task's graders (Wilson 95% interval).
* **duplicate irreversible effects**: the same logical effect executed more than once *in the external system*, counted from the environment's own effect log, not from Ratchet's bookkeeping.
* **unknown effects escalated**: irreversible calls cut off mid-call on tools without a status check, handed to a human instead of guessed.
* **extra tokens / time** vs the same mode's fault-free reference.

```bash
ratchet chaos --schedule crash-mid-effect --tasks 10
ratchet chaos -d itdesk --schedule standard --kill-after 5,12 --report chaos.html
```

The full benchmark is `benchmarks/chaos_benchmark.py`; see [benchmarks](../benchmarks.md).
