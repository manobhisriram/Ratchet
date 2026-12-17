# Journal, effect ledger and resume

## The journal

Every run has an append-only list of events in `ratchet.db` (table `events`). Each model call and each tool call is written twice:

* an **intent** before it runs (`model_intent`, `tool_intent`), with a fingerprint of the request;
* a **result** after it runs (`model_result`, `tool_result`).

A tool intent and its pending effect-ledger entry are written in one transaction, so there is never an intent without a ledger entry or the other way round.

Other events record policy decisions, approvals, reconciliation, faults and the final status. `ratchet runs` lists runs; `ratchet traces show <run_id>` shows the spans built from the same run.

The SQLite database runs in WAL mode. Real runs use `synchronous=FULL`, so a committed event survives power loss; scratch journals (evals, replays, demos) use `NORMAL`, which is still safe when a process is killed. See [ADR 0003](../adr/0003-sqlite-journal.md).

## Resume

`ratchet resume RUN_ID` (or `Agent.resume(run_id)`) runs the loop again from the start. For each step:

* a step with a journaled **result** is answered from the journal: the model is not called and the tool is not run;
* a model step whose request fingerprint differs from the journal raises `NonDeterminismError` (code, tools or spec changed), so a run never silently continues on a different path;
* a step with an **intent but no result** was interrupted and is *reconciled* (below).

Resume also continues runs that stopped for other reasons: a pending human approval (`ratchet approvals`), a model outage, or an escalated unknown effect that a human has since resolved.

## Run leases

Only one worker executes a run at a time. Every execution (`run` and `resume`) takes a **lease** on the run with a fresh token, and every journal write it makes is checked against that token **in the same transaction**, which also renews the lease. So:

* a second `resume` while the lease is live fails at once with `LeaseHeldError`, before any model or tool call;
* an expired lease is taken over, and so is one held by a process on the same host that has exited (a crashed worker is resumable immediately);
* `ratchet resume RUN_ID --steal-lease` (`Agent.resume(run_id, steal_lease=True)`) takes over a live lease from a worker that is hung;
* every takeover is journaled as a `lease_taken_over` event;
* the old worker, if it comes back, has every write refused with `LeaseLostError` and stops. It cannot record a result, change the run's status or release the new worker's lease.

The lease is released when the execution ends, including when the run pauses for an approval. An expired lease that nobody has taken over still belongs to its holder: a slow model call is not a reason to stop. `Agent.start()` only creates the run and takes no lease.

## The effect ledger

Every call to a tool with side effects (`idempotent_write` or `irreversible`) gets a ledger entry keyed by its **idempotency key**:

```
rk_ + sha256(run_id, step, tool name, normalised arguments)[:40]
```

The key is deterministic, so a resumed run passes *the same key* to the external system. A tool can restrict which arguments define "the same effect" with `idempotent_args`.

Ledger statuses: `pending` (written before the call), `confirmed`, `failed`, `unknown`.

## Reconciliation of interrupted steps

| Effect class | What resume does |
|---|---|
| `read` | Runs it again. |
| `idempotent_write` | Runs it again with the same key; the target deduplicates. |
| `irreversible`, ledger already `confirmed` | Uses the recorded result. |
| `irreversible`, ledger `failed` and resolved by a human as "did not happen" | Runs it (same key). |
| `irreversible` with a **status check** | Asks the target system by key. Found: uses its result. Not found: runs it. |
| `irreversible` **without** a status check | Marks the effect `unknown` and escalates. |

An escalated run waits for a person:

```bash
ratchet effects list            # shows each effect's key and status
# check the external system, then one of:
ratchet effects resolve rk_9a1f... --happened
ratchet effects resolve rk_9a1f... --did-not-happen
ratchet resume RUN_ID
```

Ratchet never guesses whether money moved or a message went out.

## Retries

Inside a run, tool calls are retried per the spec's `retry` settings (attempts, exponential backoff with jitter). Model calls are retried by the provider layer (`RATCHET_MAX_RETRIES`, honouring `Retry-After`). SDK-level retries are disabled so that one retry policy is in charge and visible in traces. A tool that times out mid-call is treated exactly like a crash mid-call: retrying an irreversible effect goes through the status check first.
