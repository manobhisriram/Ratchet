"""The durable, append-only event journal, effect ledger and approval queue.

The journal is event-sourced: every model call and tool call is written as an
*intent* before it runs and as a *result* after it runs. On resume the agent
re-executes its loop from the start, and every step that already has a
recorded result is answered from the journal instead of being run again.

:class:`JournalStore` is the storage interface; :class:`SQLiteJournal` is the
default, zero-infrastructure implementation. A Postgres (or other) backend only
needs to implement the same protocol (see ``docs/guides/storage-backend.md``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from ratchet._util import canonical_json, now_iso
from ratchet.errors import NotFoundError, RatchetError
from ratchet.storage import Database, register_schema
from ratchet.tools.base import EffectClass, EffectStatus

register_schema(
    "journal",
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        input_json TEXT NOT NULL,
        meta_json TEXT NOT NULL,
        spec_name TEXT NOT NULL,
        spec_version INTEGER NOT NULL,
        spec_hash TEXT NOT NULL,
        status TEXT NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        final_text TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        step INTEGER NOT NULL,
        kind TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        ts TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS events_run ON events(run_id, step);
    CREATE UNIQUE INDEX IF NOT EXISTS events_once ON events(run_id, step, kind)
        WHERE kind IN ('model_intent', 'model_result', 'tool_intent', 'tool_result', 'policy');
    CREATE TABLE IF NOT EXISTS effects (
        idempotency_key TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        step INTEGER NOT NULL,
        tool TEXT NOT NULL,
        effect_class TEXT NOT NULL,
        args_json TEXT NOT NULL,
        status TEXT NOT NULL,
        result_json TEXT,
        error TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS effects_run ON effects(run_id);
    CREATE TABLE IF NOT EXISTS approvals (
        approval_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        step INTEGER NOT NULL,
        tool TEXT NOT NULL,
        args_json TEXT NOT NULL,
        reason TEXT NOT NULL,
        status TEXT NOT NULL,
        decided_by TEXT NOT NULL DEFAULT '',
        decision_reason TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        decided_at TEXT NOT NULL DEFAULT '',
        UNIQUE(run_id, step)
    );
    """,
)


class RunStatus(StrEnum):
    """Lifecycle status of a run."""

    RUNNING = "running"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    AWAITING_APPROVAL = "awaiting_approval"
    BUDGET_EXCEEDED = "budget_exceeded"
    FAILED = "failed"
    DIVERGED = "diverged"

    @property
    def is_final(self) -> bool:
        """True if the run will not continue without a human action."""
        return self not in (RunStatus.RUNNING, RunStatus.AWAITING_APPROVAL)


class ApprovalStatus(StrEnum):
    """Status of a pending human approval."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True)
class RunRecord:
    """A run as stored in the journal."""

    run_id: str
    input: dict[str, Any]
    meta: dict[str, Any]
    spec_name: str
    spec_version: int
    spec_hash: str
    status: RunStatus
    reason: str
    final_text: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Event:
    """One journal event."""

    seq: int
    run_id: str
    step: int
    kind: str
    payload: dict[str, Any]
    ts: str


@dataclass(frozen=True)
class EffectRecord:
    """One entry of the effect ledger."""

    idempotency_key: str
    run_id: str
    step: int
    tool: str
    effect_class: EffectClass
    args: dict[str, Any]
    status: EffectStatus
    result: Any
    error: str


@dataclass(frozen=True)
class ApprovalRecord:
    """A human approval request for one tool call."""

    approval_id: str
    run_id: str
    step: int
    tool: str
    args: dict[str, Any]
    reason: str
    status: ApprovalStatus
    decided_by: str
    decision_reason: str
    created_at: str


class JournalStore(Protocol):
    """Storage interface for the journal. Implement it to add a backend."""

    def create_run(
        self, run_id: str, input: dict[str, Any], meta: dict[str, Any], spec_name: str, spec_version: int, spec_hash: str
    ) -> None:
        """Create a run in ``running`` state."""
        ...

    def get_run(self, run_id: str) -> RunRecord:
        """Return a run or raise :class:`NotFoundError`."""
        ...

    def list_runs(self, limit: int = 50, status: RunStatus | None = None) -> list[RunRecord]:
        """Return recent runs, newest first."""
        ...

    def set_status(self, run_id: str, status: RunStatus, reason: str = "", final_text: str = "") -> None:
        """Update a run's status."""
        ...

    def append(self, run_id: str, step: int, kind: str, payload: dict[str, Any]) -> None:
        """Append an event. Intent/result events are written at most once per step."""
        ...

    def get_event(self, run_id: str, step: int, kind: str) -> Event | None:
        """Return the event of ``kind`` at ``step``, if any."""
        ...

    def events(self, run_id: str) -> list[Event]:
        """Return all events of a run in order."""
        ...

    def record_tool_intent(self, run_id: str, step: int, payload: dict[str, Any], effect: EffectRecord | None) -> bool:
        """Atomically write a tool intent and (for side effects) a ``pending`` effect.

        Must return ``False`` without writing anything if an intent for this
        step already exists, and ``True`` otherwise.
        """
        ...

    def record_tool_result(
        self, run_id: str, step: int, payload: dict[str, Any], effect_key: str | None, status: EffectStatus | None
    ) -> None:
        """Atomically write a tool result and update the effect's status."""
        ...

    def set_effect_status(self, key: str, status: EffectStatus, error: str = "") -> None:
        """Change an effect's status (for example to ``unknown`` after a timeout)."""
        ...

    def get_effect(self, key: str) -> EffectRecord | None:
        """Return an effect by idempotency key."""
        ...

    def resolve_effect(self, key: str, happened: bool, decided_by: str, result: Any = None) -> EffectRecord:
        """Record a human's decision about an effect left in ``unknown`` state."""
        ...

    def effects(self, run_id: str | None = None) -> list[EffectRecord]:
        """Return effects, optionally for one run."""
        ...

    def request_approval(self, approval_id: str, run_id: str, step: int, tool: str, args: dict[str, Any], reason: str) -> ApprovalRecord:
        """Create (or return the existing) approval request for a step."""
        ...

    def get_approval_for_step(self, run_id: str, step: int) -> ApprovalRecord | None:
        """Return the approval request for a step, if any."""
        ...

    def decide_approval(self, approval_id: str, approved: bool, decided_by: str, reason: str) -> ApprovalRecord:
        """Approve or reject a pending request."""
        ...

    def list_approvals(self, status: ApprovalStatus | None = None) -> list[ApprovalRecord]:
        """Return approval requests."""
        ...


class SQLiteJournal:
    """The default journal backend: one SQLite file, crash-safe by construction.

    Args:
        db: An open :class:`~ratchet.storage.Database`, or a path to one.

    """

    def __init__(self, db: Database | Path | str) -> None:
        self._owns_db = not isinstance(db, Database)
        self.db = db if isinstance(db, Database) else Database(db)

    def close(self) -> None:
        """Close the connection if this journal opened it; a shared :class:`Database` is closed by its owner."""
        if self._owns_db:
            self.db.close()

    def __enter__(self) -> SQLiteJournal:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- runs -----------------------------------------------------------------
    def create_run(
        self, run_id: str, input: dict[str, Any], meta: dict[str, Any], spec_name: str, spec_version: int, spec_hash: str
    ) -> None:
        """Create a run in ``running`` state."""
        ts = now_iso()
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO runs(run_id, input_json, meta_json, spec_name, spec_version, spec_hash, status, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (run_id, canonical_json(input), canonical_json(meta), spec_name, spec_version, spec_hash, RunStatus.RUNNING.value, ts, ts),
            )

    def get_run(self, run_id: str) -> RunRecord:
        """Return a run or raise :class:`NotFoundError`."""
        row = self.db.query_one("SELECT * FROM runs WHERE run_id=?", (run_id,))
        if row is None:
            raise NotFoundError(f"No run with id '{run_id}'.", hint="List runs with `ratchet runs`.")
        return _run(row)

    def list_runs(self, limit: int = 50, status: RunStatus | None = None) -> list[RunRecord]:
        """Return recent runs, newest first."""
        if status is None:
            rows = self.db.query("SELECT * FROM runs ORDER BY created_at DESC, run_id LIMIT ?", (limit,))
        else:
            rows = self.db.query("SELECT * FROM runs WHERE status=? ORDER BY created_at DESC LIMIT ?", (status.value, limit))
        return [_run(r) for r in rows]

    def set_status(self, run_id: str, status: RunStatus, reason: str = "", final_text: str = "") -> None:
        """Update a run's status."""
        self.db.execute(
            "UPDATE runs SET status=?, reason=?, final_text=?, updated_at=? WHERE run_id=?",
            (status.value, reason, final_text, now_iso(), run_id),
        )

    # -- events ---------------------------------------------------------------
    def append(self, run_id: str, step: int, kind: str, payload: dict[str, Any]) -> None:
        """Append an event. Intent/result events are written at most once per step."""
        self.db.execute(
            "INSERT OR IGNORE INTO events(run_id, step, kind, payload_json, ts) VALUES (?,?,?,?,?)",
            (run_id, step, kind, canonical_json(payload), now_iso()),
        )

    def get_event(self, run_id: str, step: int, kind: str) -> Event | None:
        """Return the first event of ``kind`` at ``step``, if any."""
        row = self.db.query_one("SELECT * FROM events WHERE run_id=? AND step=? AND kind=? ORDER BY seq LIMIT 1", (run_id, step, kind))
        return _event(row) if row else None

    def events(self, run_id: str) -> list[Event]:
        """Return all events of a run in order."""
        return [_event(r) for r in self.db.query("SELECT * FROM events WHERE run_id=? ORDER BY seq", (run_id,))]

    # -- tool intents and the effect ledger -------------------------------------
    def record_tool_intent(self, run_id: str, step: int, payload: dict[str, Any], effect: EffectRecord | None) -> bool:
        """Atomically write a tool intent and (for side effects) a ``pending`` effect.

        Returns ``False`` if an intent for this step already existed (another
        process got there first); the caller must then reconcile, not execute.
        """
        ts = now_iso()
        with self.db.transaction() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO events(run_id, step, kind, payload_json, ts) VALUES (?,?,?,?,?)",
                (run_id, step, "tool_intent", canonical_json(payload), ts),
            )
            if cur.rowcount == 0:
                return False
            if effect is not None:
                c.execute(
                    "INSERT OR IGNORE INTO effects(idempotency_key, run_id, step, tool, effect_class, args_json, status, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        effect.idempotency_key,
                        run_id,
                        step,
                        effect.tool,
                        effect.effect_class.value,
                        canonical_json(effect.args),
                        EffectStatus.PENDING.value,
                        ts,
                        ts,
                    ),
                )
        return True

    def record_tool_result(
        self, run_id: str, step: int, payload: dict[str, Any], effect_key: str | None, status: EffectStatus | None
    ) -> None:
        """Atomically write a tool result and update the effect's status.

        First write wins: if a result is already journaled for this step (a late
        worker after a takeover), neither the event nor the effect changes.
        """
        ts = now_iso()
        with self.db.transaction() as c:
            inserted = c.execute(
                "INSERT OR IGNORE INTO events(run_id, step, kind, payload_json, ts) VALUES (?,?,?,?,?)",
                (run_id, step, "tool_result", canonical_json(payload), ts),
            ).rowcount
            if inserted and effect_key is not None and status is not None:
                c.execute(
                    "UPDATE effects SET status=?, result_json=?, error=?, updated_at=? WHERE idempotency_key=?",
                    (status.value, canonical_json(payload.get("result")), str(payload.get("error", "")), ts, effect_key),
                )

    def set_effect_status(self, key: str, status: EffectStatus, error: str = "") -> None:
        """Change an effect's status (for example to ``unknown`` after a timeout)."""
        self.db.execute("UPDATE effects SET status=?, error=?, updated_at=? WHERE idempotency_key=?", (status.value, error, now_iso(), key))

    def resolve_effect(self, key: str, happened: bool, decided_by: str, result: Any = None) -> EffectRecord:
        """Record a human's decision about an effect left in ``unknown`` state.

        ``happened=True`` marks it ``confirmed`` (resume will use ``result`` and
        not run the tool again); ``happened=False`` marks it ``failed`` so resume
        may safely run it.
        """
        effect = self.get_effect(key)
        if effect is None:
            raise NotFoundError(f"No effect with key '{key}'.", hint="List effects with `ratchet effects list`.")
        if effect.status not in (EffectStatus.UNKNOWN, EffectStatus.PENDING):
            raise RatchetError(
                f"Effect '{key}' is already {effect.status.value}; only unknown or pending effects can be resolved.",
                hint="A recorded decision is never overwritten. Inspect it with `ratchet effects list`.",
            )
        status = EffectStatus.CONFIRMED if happened else EffectStatus.FAILED
        note = f"resolved: {'happened' if happened else 'did not happen'} (by {decided_by})"
        with self.db.transaction() as c:
            c.execute(
                "UPDATE effects SET status=?, result_json=?, error=?, updated_at=? WHERE idempotency_key=?",
                (status.value, canonical_json(result), note, now_iso(), key),
            )
            c.execute(
                "INSERT INTO events(run_id, step, kind, payload_json, ts) VALUES (?,?,?,?,?)",
                (
                    effect.run_id,
                    effect.step,
                    "effect_resolved",
                    canonical_json({"key": key, "happened": happened, "by": decided_by}),
                    now_iso(),
                ),
            )
        resolved = self.get_effect(key)
        assert resolved is not None
        return resolved

    def get_effect(self, key: str) -> EffectRecord | None:
        """Return an effect by idempotency key."""
        row = self.db.query_one("SELECT * FROM effects WHERE idempotency_key=?", (key,))
        return _effect(row) if row else None

    def effects(self, run_id: str | None = None) -> list[EffectRecord]:
        """Return effects, optionally for one run."""
        if run_id is None:
            rows = self.db.query("SELECT * FROM effects ORDER BY created_at, step")
        else:
            rows = self.db.query("SELECT * FROM effects WHERE run_id=? ORDER BY step", (run_id,))
        return [_effect(r) for r in rows]

    # -- approvals --------------------------------------------------------------
    def request_approval(self, approval_id: str, run_id: str, step: int, tool: str, args: dict[str, Any], reason: str) -> ApprovalRecord:
        """Create (or return the existing) approval request for a step."""
        with self.db.transaction() as c:
            c.execute(
                "INSERT OR IGNORE INTO approvals(approval_id, run_id, step, tool, args_json, reason, status, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (approval_id, run_id, step, tool, canonical_json(args), reason, ApprovalStatus.PENDING.value, now_iso()),
            )
        found = self.get_approval_for_step(run_id, step)
        assert found is not None
        return found

    def get_approval_for_step(self, run_id: str, step: int) -> ApprovalRecord | None:
        """Return the approval request for a step, if any."""
        row = self.db.query_one("SELECT * FROM approvals WHERE run_id=? AND step=?", (run_id, step))
        return _approval(row) if row else None

    def get_approval(self, approval_id: str) -> ApprovalRecord:
        """Return an approval request or raise :class:`NotFoundError`."""
        row = self.db.query_one("SELECT * FROM approvals WHERE approval_id=?", (approval_id,))
        if row is None:
            raise NotFoundError(f"No approval request '{approval_id}'.", hint="List them with `ratchet approvals list`.")
        return _approval(row)

    def decide_approval(self, approval_id: str, approved: bool, decided_by: str, reason: str) -> ApprovalRecord:
        """Approve or reject a pending request. Deciding twice is an error."""
        current = self.get_approval(approval_id)
        if current.status is not ApprovalStatus.PENDING:
            from ratchet.errors import RatchetError

            raise RatchetError(f"Approval '{approval_id}' was already {current.status.value}.")
        status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
        with self.db.transaction() as c:
            c.execute(
                "UPDATE approvals SET status=?, decided_by=?, decision_reason=?, decided_at=? WHERE approval_id=? AND status='pending'",
                (status.value, decided_by, reason, now_iso(), approval_id),
            )
            c.execute(
                "INSERT INTO events(run_id, step, kind, payload_json, ts) VALUES (?,?,?,?,?)",
                (
                    current.run_id,
                    current.step,
                    "approval_decided",
                    canonical_json({"approval_id": approval_id, "status": status.value, "by": decided_by, "reason": reason}),
                    now_iso(),
                ),
            )
        return self.get_approval(approval_id)

    def list_approvals(self, status: ApprovalStatus | None = None) -> list[ApprovalRecord]:
        """Return approval requests, oldest first."""
        if status is None:
            rows = self.db.query("SELECT * FROM approvals ORDER BY created_at")
        else:
            rows = self.db.query("SELECT * FROM approvals WHERE status=? ORDER BY created_at", (status.value,))
        return [_approval(r) for r in rows]


def _run(row: Any) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"],
        input=json.loads(row["input_json"]),
        meta=json.loads(row["meta_json"]),
        spec_name=row["spec_name"],
        spec_version=row["spec_version"],
        spec_hash=row["spec_hash"],
        status=RunStatus(row["status"]),
        reason=row["reason"],
        final_text=row["final_text"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _event(row: Any) -> Event:
    return Event(
        seq=row["seq"], run_id=row["run_id"], step=row["step"], kind=row["kind"], payload=json.loads(row["payload_json"]), ts=row["ts"]
    )


def _effect(row: Any) -> EffectRecord:
    return EffectRecord(
        idempotency_key=row["idempotency_key"],
        run_id=row["run_id"],
        step=row["step"],
        tool=row["tool"],
        effect_class=EffectClass(row["effect_class"]),
        args=json.loads(row["args_json"]),
        status=EffectStatus(row["status"]),
        result=json.loads(row["result_json"]) if row["result_json"] is not None else None,
        error=row["error"],
    )


def _approval(row: Any) -> ApprovalRecord:
    return ApprovalRecord(
        approval_id=row["approval_id"],
        run_id=row["run_id"],
        step=row["step"],
        tool=row["tool"],
        args=json.loads(row["args_json"]),
        reason=row["reason"],
        status=ApprovalStatus(row["status"]),
        decided_by=row["decided_by"],
        decision_reason=row["decision_reason"],
        created_at=row["created_at"],
    )
