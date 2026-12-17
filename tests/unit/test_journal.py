"""Journal store behaviour, plus the exactly-once property under arbitrary crashes."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import Bank, bank_spec, bank_tools, no_sleep, pay_model
from ratchet.chaos.faults import FaultInjector, FaultSchedule, FaultSpec, SimulatedCrash
from ratchet.core.agent import Agent
from ratchet.errors import NotFoundError, RatchetError
from ratchet.journal.store import ApprovalStatus, EffectRecord, RunStatus, SQLiteJournal
from ratchet.storage import Database
from ratchet.tools.base import EffectClass, EffectStatus


def test_runs_round_trip_and_list(journal: SQLiteJournal) -> None:
    journal.create_run("r1", {"text": "hi"}, {"task_id": "t"}, "spec", 1, "h")
    journal.create_run("r2", {"text": "yo"}, {}, "spec", 2, "h2")
    rec = journal.get_run("r1")
    assert rec.input == {"text": "hi"}
    assert rec.meta == {"task_id": "t"}
    assert rec.status is RunStatus.RUNNING
    journal.set_status("r1", RunStatus.COMPLETED, "done", "bye")
    assert journal.get_run("r1").final_text == "bye"
    assert {r.run_id for r in journal.list_runs()} == {"r1", "r2"}
    assert [r.run_id for r in journal.list_runs(status=RunStatus.COMPLETED)] == ["r1"]
    with pytest.raises(NotFoundError):
        journal.get_run("nope")


def test_run_status_finality() -> None:
    assert RunStatus.COMPLETED.is_final
    assert RunStatus.ESCALATED.is_final
    assert not RunStatus.RUNNING.is_final
    assert not RunStatus.AWAITING_APPROVAL.is_final


def test_step_events_are_written_once_first_write_wins(journal: SQLiteJournal) -> None:
    journal.create_run("r", {}, {}, "s", 1, "h")
    journal.append("r", 0, "model_intent", {"a": 1})
    journal.append("r", 0, "model_intent", {"a": 2})  # a replayed append is a no-op
    rows = journal.db.query("SELECT COUNT(*) AS n FROM events WHERE run_id='r' AND kind='model_intent'")
    assert rows[0]["n"] == 1
    journal.append("r", -1, "note", {"x": 1})
    journal.append("r", -1, "note", {"x": 2})  # non-step kinds may repeat
    assert journal.get_event("r", 0, "model_intent").payload == {"a": 1}  # type: ignore[union-attr]
    assert journal.get_event("r", 5, "model_intent") is None


def test_tool_intent_and_result_update_the_effect_atomically(journal: SQLiteJournal) -> None:
    journal.create_run("r", {}, {}, "s", 1, "h")
    eff = EffectRecord("rk_1", "r", 1, "pay", EffectClass.IRREVERSIBLE, {"amount": 5}, EffectStatus.PENDING, None, "")
    journal.record_tool_intent("r", 1, {"tool": "pay"}, eff)
    assert journal.get_effect("rk_1").status is EffectStatus.PENDING  # type: ignore[union-attr]
    journal.record_tool_result("r", 1, {"result": {"ok": True}}, "rk_1", EffectStatus.CONFIRMED)
    got = journal.get_effect("rk_1")
    assert got is not None
    assert got.status is EffectStatus.CONFIRMED
    assert got.result == {"ok": True}
    assert [e.idempotency_key for e in journal.effects("r")] == ["rk_1"]
    assert journal.effects("other") == []


def test_late_tool_result_does_not_overwrite_the_recorded_one(journal: SQLiteJournal) -> None:
    # Issue #7: a worker that comes back after another one took over must not
    # change the effect behind the journal's back (first write wins for both).
    journal.create_run("r", {}, {}, "s", 1, "h")
    eff = EffectRecord("rk_1", "r", 1, "pay", EffectClass.IRREVERSIBLE, {"amount": 5}, EffectStatus.PENDING, None, "")
    journal.record_tool_intent("r", 1, {"tool": "pay"}, eff)
    journal.record_tool_result("r", 1, {"result": {"by": "B"}}, "rk_1", EffectStatus.CONFIRMED)
    journal.record_tool_result("r", 1, {"result": None, "error": "late"}, "rk_1", EffectStatus.FAILED)
    got = journal.get_effect("rk_1")
    assert got is not None
    assert got.status is EffectStatus.CONFIRMED
    assert got.result == {"by": "B"}
    assert got.error == ""
    assert journal.get_event("r", 1, "tool_result").payload == {"result": {"by": "B"}}  # type: ignore[union-attr]


def test_approvals_lifecycle(journal: SQLiteJournal) -> None:
    journal.create_run("r", {}, {}, "s", 1, "h")
    a = journal.request_approval("apr_1", "r", 3, "pay", {"amount": 900}, "over 500")
    assert a.status is ApprovalStatus.PENDING
    assert journal.get_approval_for_step("r", 3) == a
    assert journal.get_approval("apr_1") == a
    decided = journal.decide_approval("apr_1", True, "boss", "fine")
    assert decided.status is ApprovalStatus.APPROVED
    assert decided.decided_by == "boss"
    assert journal.list_approvals(ApprovalStatus.PENDING) == []
    assert len(journal.list_approvals()) == 1
    with pytest.raises(RatchetError):
        journal.decide_approval("apr_1", False, "other", "")
    with pytest.raises(NotFoundError):
        journal.get_approval("apr_x")


def test_resolve_effect_errors(journal: SQLiteJournal) -> None:
    with pytest.raises(NotFoundError):
        journal.resolve_effect("rk_missing", True, "me")


def test_full_durability_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "j.db"
    j = SQLiteJournal(Database(path, durability="full"))
    j.create_run("r", {"text": "x"}, {}, "s", 1, "h")
    j.db.close()
    again = SQLiteJournal(Database(path))
    assert again.get_run("r").input == {"text": "x"}
    mode = again.db.query_one("PRAGMA journal_mode")
    assert mode is not None
    assert str(next(iter(dict(mode).values()))).lower() == "wal"
    again.db.close()


def test_database_transactions_roll_back(db: Database) -> None:
    db.execute("CREATE TABLE t (x INTEGER)")

    def failing_transaction() -> None:
        with db.transaction() as c:
            c.execute("INSERT INTO t VALUES (1)")
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        failing_transaction()
    assert db.query("SELECT * FROM t") == []
    with db.transaction() as c:
        c.execute("INSERT INTO t VALUES (2)")
        with db.transaction() as inner:  # re-entrant: joins the outer transaction
            inner.execute("INSERT INTO t VALUES (3)")
    assert [r["x"] for r in db.query("SELECT x FROM t ORDER BY x")] == [2, 3]


def test_database_rejects_unknown_durability(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="durability"):
        Database(tmp_path / "x.db", durability="sometimes")  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- property: exactly once

PHASES = ["before_intent", "after_intent", "after_call", "after_result"]
POINTS = [(None, "before_model")] + [(tool, phase) for tool in ("get_balance", "pay", "set_flag") for phase in PHASES]


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(crashes=st.lists(st.sampled_from(POINTS), min_size=1, max_size=4, unique=True), approval=st.booleans())
def test_any_crash_sequence_gives_exactly_one_payment(crashes: list[tuple[str | None, str]], approval: bool) -> None:
    """Whatever combination of crash points hits a run, every side effect happens exactly once."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "p.db", durability="normal")
        journal = SQLiteJournal(db)
        bank = Bank()
        faults = FaultInjector(
            FaultSchedule(
                name="prop",
                faults=[FaultSpec(id=f"c{i}", kind="crash", tool=t, phase=p) for i, (t, p) in enumerate(crashes)],  # type: ignore[arg-type]
            ),
            journal,
            crash_mode="raise",
        )
        rules: list[dict[str, Any]] = [{"tool": "pay", "approval_above": {"amount": 10}}] if approval else []
        spec = bank_spec(tool_rules=rules)

        def agent() -> Agent:
            return Agent(spec=spec, model=pay_model(), tools=bank_tools(), journal=journal, env=bank, faults=faults, sleep=no_sleep)

        run_id = agent().start("pay alice 30")
        result = None
        for _ in range(20):
            try:
                result = agent().resume(run_id)
            except SimulatedCrash:
                continue
            if result.status is RunStatus.AWAITING_APPROVAL:
                assert result.pending_approval is not None
                journal.decide_approval(result.pending_approval, True, "prop", "")
                continue
            break
        assert result is not None
        assert result.status is RunStatus.COMPLETED
        assert bank.calls.get("pay") == 1
        assert len(bank.payments) == 1
        assert bank.balance == 70.0
        assert bank.flags == {"paid"}
        statuses = {e.tool: e.status for e in journal.effects(run_id)}
        assert statuses == {"pay": EffectStatus.CONFIRMED, "set_flag": EffectStatus.CONFIRMED}
        db.close()
