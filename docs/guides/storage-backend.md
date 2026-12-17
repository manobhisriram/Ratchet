# Storage backends

The default backend is SQLite (`SQLiteJournal`): zero infrastructure, one file, WAL mode, `synchronous=FULL` for real runs ([ADR 0003](../adr/0003-sqlite-journal.md)). It is the right choice for one machine. For several machines writing to the same journal, implement the `JournalStore` protocol on a shared database such as Postgres.

## The protocol

`ratchet.journal.JournalStore` (see `src/ratchet/journal/store.py` for full docstrings):

| Group | Methods |
|---|---|
| Runs | `create_run`, `get_run`, `list_runs`, `set_status` |
| Events | `append`, `get_event`, `events` |
| Tool steps | `record_tool_intent(run_id, step, payload, effect)`, `record_tool_result(...)` |
| Effect ledger | `set_effect_status`, `get_effect`, `resolve_effect`, `effects` |
| Approvals | `request_approval`, `get_approval_for_step`, `decide_approval`, `list_approvals` |
| Leases | `acquire_lease(run_id, owner, ttl_s, steal=)`, `release_lease(run_id, token)`, `get_lease` |

The worker writes (`set_status`, `append`, `record_tool_intent`, `record_tool_result`, `set_effect_status`, `request_approval`) take a keyword `lease` token.

## Requirements a backend must meet

1. **Durability before return.** When `append`, `record_tool_intent` or `record_tool_result` returns, the write must survive a crash of this process (and ideally of the machine). Resume correctness depends on it.
2. **Atomic tool intent.** `record_tool_intent` writes the intent event and the pending effect-ledger entry in **one transaction**; likewise `record_tool_result` writes the result and the effect status together.
3. **Write-once steps.** `model_intent`, `model_result`, `tool_intent`, `tool_result` and `policy` events are unique per (run, step, kind); a second write is ignored, not duplicated (SQLite uses a partial unique index and `INSERT OR IGNORE`; in Postgres use `ON CONFLICT DO NOTHING`).
4. **Unique idempotency keys** in the effect ledger.
5. **Ordered reads.** `events(run_id)` returns events in insertion order.
6. **Fenced writes.** When a write is given a `lease` token, check that the token still holds the run's lease **in the same transaction** as the write, renew it, and raise `LeaseLostError` (writing nothing) otherwise. `acquire_lease` reads the clock only after taking the write lock. In Postgres, take the lease with `INSERT ... ON CONFLICT (run_id) DO UPDATE ... WHERE leases.expires_at <= now()`, use the database's `now()` rather than the worker's clock, and fence with `UPDATE leases SET expires_at = now() + ttl WHERE run_id = $1 AND token = $2` (zero rows means the lease was lost).

The test modules `tests/unit/test_journal.py` and `tests/unit/test_lease.py` exercise these properties against `SQLiteJournal`; run the same tests against your backend.

## Other stores

Traces, recordings and proposals use the shared `ratchet.storage.Database` wrapper (SQLite). Spec versions are plain files under `specs/`. Only the journal is behind a protocol today; see [known limitations](../known-limitations.md).
