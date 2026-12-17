"""Fault injection in-process, and real subprocess crash / kill tests (marked slow)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from helpers import Bank, bank_spec, bank_tools, no_sleep, pay_model
from ratchet.chaos.faults import FaultInjector, FaultSchedule, FaultSpec, SimulatedCrash
from ratchet.chaos.runner import ChaosRunner, pick_tasks
from ratchet.chaos.schedules import builtin_schedules, load_schedule
from ratchet.chaos.worker import WorkerJob
from ratchet.core.agent import Agent
from ratchet.domain import load_domain
from ratchet.errors import ConfigError, RateLimitError
from ratchet.journal.store import RunStatus, SQLiteJournal
from ratchet.tools.base import EffectStatus


def injector(journal: SQLiteJournal, *faults: FaultSpec, seed: int = 0, **kw: object) -> FaultInjector:
    return FaultInjector(FaultSchedule(name="t", seed=seed, faults=list(faults)), journal, crash_mode="raise", sleep=no_sleep, **kw)  # type: ignore[arg-type]


def agent(journal: SQLiteJournal, bank: Bank, faults: FaultInjector | None = None) -> Agent:
    return Agent(spec=bank_spec(), model=pay_model(), tools=bank_tools(), journal=journal, env=bank, faults=faults, sleep=no_sleep)


@pytest.mark.parametrize(
    ("kind", "tool"),
    [
        ("tool_timeout_before", "get_balance"),
        ("rate_limit", "get_balance"),
        ("server_error", "get_balance"),
        ("malformed_output", "get_balance"),
        ("slow", "pay"),
        ("tool_timeout_after", "set_flag"),
    ],
)
def test_transient_tool_faults_are_retried_and_fire_once(journal: SQLiteJournal, bank: Bank, kind: str, tool: str) -> None:
    faults = injector(journal, FaultSpec(id="f", kind=kind, tool=tool))  # type: ignore[arg-type]
    result = agent(journal, bank, faults).run("pay alice 30")
    assert result.status is RunStatus.COMPLETED
    assert faults.fired == ["f"]
    assert len(bank.payments) == 1
    assert bank.flags == {"paid"}


def test_timeout_after_an_irreversible_call_is_reconciled_not_repeated(journal: SQLiteJournal, bank: Bank) -> None:
    faults = injector(journal, FaultSpec(id="t", kind="tool_timeout_after", tool="pay"))
    result = agent(journal, bank, faults).run("pay alice 30")
    assert result.status is RunStatus.COMPLETED
    assert bank.calls["pay"] == 1
    assert len(bank.payments) == 1


def test_model_error_fault_fails_the_run_then_resume_completes(journal: SQLiteJournal, bank: Bank) -> None:
    faults = injector(journal, FaultSpec(id="m", kind="model_error"))
    first = agent(journal, bank, faults).run("pay alice 30")
    assert first.status is RunStatus.FAILED
    assert first.reason.startswith("model_error")
    # A model_error fault without a step filter fires once per model step, so each resume
    # gets one step further; the run always finishes and the payment happens exactly once.
    result = first
    for _ in range(6):
        result = agent(journal, bank, faults).resume(first.run_id)
        if result.status is RunStatus.COMPLETED:
            break
    assert result.status is RunStatus.COMPLETED
    assert len(bank.payments) == 1
    assert bank.calls["pay"] == 1


def test_crash_phases_and_per_step(journal: SQLiteJournal, bank: Bank) -> None:
    faults = injector(journal, FaultSpec(id="c", kind="crash", effect="irreversible", phase="after_call", per_step=True))
    a = agent(journal, bank, faults)
    run_id = a.start("pay alice 30")
    with pytest.raises(SimulatedCrash):
        a.resume(run_id)
    assert {e.tool: e.status for e in journal.effects(run_id)}["pay"] is EffectStatus.PENDING
    result = agent(journal, bank, faults).resume(run_id)
    assert result.status is RunStatus.COMPLETED
    assert bank.calls["pay"] == 1
    assert [c.reconciled for c in result.tool_calls if c.name == "pay"] == [True]


def _fires(sched: FaultSchedule) -> list[bool]:
    journal = SQLiteJournal(":memory:")
    out: list[bool] = []
    for i in range(40):
        journal.create_run(f"r{i}", {}, {}, "s", 1, "h")
        try:
            FaultInjector(sched, journal, crash_mode="raise").on_tool(f"r{i}", 1, "get_balance", "before_call", f"key{i}", "read")
            out.append(False)
        except RateLimitError:
            out.append(True)
    journal.close()
    return out


def test_filters_step_and_probability_are_deterministic(journal: SQLiteJournal) -> None:
    sched = FaultSchedule(seed=7, faults=[FaultSpec(id="p", kind="rate_limit", probability=0.5)])
    fires = _fires(sched)
    assert fires == _fires(sched)
    assert 5 < sum(fires) < 35
    assert fires != _fires(sched.model_copy(update={"seed": 8}))
    journal.create_run("x", {}, {}, "s", 1, "h")
    only_step_3 = FaultInjector(
        FaultSchedule(faults=[FaultSpec(id="s", kind="server_error", step=3, effect="read")]), journal, crash_mode="raise"
    )
    only_step_3.on_tool("x", 1, "get_balance", "before_call", "k", "read")
    only_step_3.on_tool("x", 3, "pay", "before_call", "k", "irreversible")
    with pytest.raises(Exception, match="503"):
        only_step_3.on_tool("x", 3, "get_balance", "before_call", "k", "read")


def test_true_effects_override_and_once_per_journal(journal: SQLiteJournal) -> None:
    spec = FaultSpec(id="c", kind="crash", effect="irreversible", phase="after_call")
    inj = injector(journal, spec, true_effects={"pay": "irreversible"}, once_per="journal")
    journal.create_run("r1", {}, {}, "s", 1, "h")
    journal.create_run("r2", {}, {}, "s", 1, "h")
    with pytest.raises(SimulatedCrash):
        inj.on_tool("r1", 1, "pay", "after_call", "k", "read")  # the runtime says read; the truth is irreversible
    inj.on_tool("r2", 1, "pay", "after_call", "k", "read")  # already fired in this journal: no second crash
    per_run = injector(journal, spec.model_copy(update={"id": "c2"}))
    with pytest.raises(SimulatedCrash):
        per_run.on_tool("r1", 1, "pay", "after_call", "k", "irreversible")
    with pytest.raises(SimulatedCrash):
        per_run.on_tool("r2", 1, "pay", "after_call", "k", "irreversible")


def test_schedules(tmp_path: Path) -> None:
    builtins = builtin_schedules(seed=3)
    assert set(builtins) == {"none", "crash-mid-effect", "crash-every-effect", "standard"}
    assert all(s.seed == 3 for s in builtins.values())
    assert load_schedule("standard").name == "standard"
    path = tmp_path / "s.yaml"
    path.write_text("name: mine\nfaults:\n  - {id: a, kind: slow, delay_s: 0}\n", encoding="utf-8")
    assert load_schedule(str(path)).faults[0].kind == "slow"
    with pytest.raises(ConfigError):
        load_schedule("nope")
    with pytest.raises(ValueError):
        FaultSpec(id="x", kind="explode")  # type: ignore[arg-type]


def test_pick_tasks_is_deterministic() -> None:
    tasks = load_domain("shopdesk").suite().tasks
    assert pick_tasks(tasks, 5, 1) == pick_tasks(tasks, 5, 1)
    assert len(pick_tasks(tasks, 5, 1)) == 5


# ----------------------------------------------------------------------------- real processes


def irreversible_tasks(domain_ref: str, n: int) -> list:  # type: ignore[type-arg]
    suite = load_domain(domain_ref).suite()
    return [t for t in suite.tasks if any(getattr(g, "path", "").startswith(("refund_totals", "password_resets")) for g in t.graders)][:n]


@pytest.mark.slow
def test_real_process_crashes_never_duplicate_effects_under_ratchet(tmp_path: Path) -> None:
    domain = load_domain("shopdesk")
    runner = ChaosRunner("shopdesk", domain.default_spec(), tmp_path, workers=2, timeout_s=90)
    tasks = irreversible_tasks("shopdesk", 3)
    report = runner.run(tasks, builtin_schedules()["crash-every-effect"], measure_overhead=False)
    ratchet, naive = report.summaries["ratchet"], report.summaries["naive"]
    assert ratchet.crashes > 0
    assert ratchet.processes > ratchet.tasks
    assert ratchet.duplicate_irreversible == 0
    assert ratchet.completion_rate == 1.0
    assert naive.duplicate_irreversible > 0  # the baseline really is vulnerable, so the test can tell the difference
    assert report.to_dict()["schedule"] == "crash-every-effect"


@pytest.mark.slow
def test_external_kills_at_planned_points_never_duplicate_effects(tmp_path: Path) -> None:
    domain = load_domain("shopdesk")
    runner = ChaosRunner("shopdesk", domain.default_spec(), tmp_path, workers=2, timeout_s=90)
    tasks = irreversible_tasks("shopdesk", 2)
    report = runner.run(tasks, builtin_schedules()["none"], modes=("ratchet",), kill_after_events=[3, 6, 9], measure_overhead=True)
    s = report.summaries["ratchet"]
    # The kill handshake makes kills exact: every planned kill lands, on every platform.
    assert s.kills == 3 * len(tasks)
    assert all(r.kills == 3 and r.processes == 4 for r in report.results)
    assert s.duplicate_irreversible == 0
    assert s.completion_rate == 1.0
    assert s.extra_tokens_pct is not None


def _open_after_kill(path: Path) -> SQLiteJournal:
    """Open a journal right after its writer was killed.

    On Windows CI runners, opening the WAL database in the same instant the
    killed process's handles are being torn down can fail with a transient
    "disk I/O error". A resuming worker is a new process and never sees this;
    the test opens the file at once, so it retries briefly.
    """
    last: sqlite3.OperationalError | None = None
    for _ in range(50):
        try:
            return SQLiteJournal(path)
        except sqlite3.OperationalError as exc:
            last = exc
            time.sleep(0.1)
    assert last is not None
    raise AssertionError(f"journal still unreadable after 5 s: {last} ({getattr(last, 'sqlite_errorname', '?')})") from last


@pytest.mark.slow
@pytest.mark.parametrize("kill_at", [1, 4, 7])
def test_external_kill_lands_exactly_at_the_planned_event(tmp_path: Path, kill_at: int) -> None:
    domain = load_domain("shopdesk")
    runner = ChaosRunner("shopdesk", domain.default_spec(), tmp_path, workers=1, timeout_s=90)
    task = irreversible_tasks("shopdesk", 1)[0]
    env_db, journal_db, ready = tmp_path / "env.db", tmp_path / "journal.db", tmp_path / "kill-ready"
    domain.create_environment(task, env_db).close()
    job = WorkerJob(
        domain="shopdesk",
        task_id=task.id,
        spec_path=str(runner._spec_path),  # pyright: ignore[reportPrivateUsage]
        journal_db=str(journal_db),
        env_db=str(env_db),
        run_id="run_exact",
        action="start",
        mode="ratchet",
        schedule=builtin_schedules()["none"].model_dump(mode="json"),
        kill_at_event=kill_at,
        kill_ready_path=str(ready),
    )
    job_path = tmp_path / "job.json"
    job_path.write_text(job.model_dump_json(), encoding="utf-8")
    code, _ = runner._spawn(job_path, ready)  # pyright: ignore[reportPrivateUsage]
    assert code == -9
    assert ready.read_text(encoding="utf-8") == str(kill_at)
    with _open_after_kill(journal_db) as journal:
        assert len(journal.events("run_exact")) == kill_at
