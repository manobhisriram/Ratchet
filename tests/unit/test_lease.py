"""Run leases (issue #7): one worker executes a run at a time, and a worker that lost its lease writes nothing."""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from helpers import Bank, bank_spec, bank_tools, no_sleep, pay_flow
from ratchet.core.agent import Agent
from ratchet.errors import LeaseHeldError, LeaseLostError, RatchetError
from ratchet.journal.store import EffectRecord, RunStatus, SQLiteJournal, _pid_alive, default_lease_owner
from ratchet.models.base import ModelRequest, ModelResponse
from ratchet.models.scripted import ScriptedModel
from ratchet.storage import Database
from ratchet.tools.base import EffectClass, EffectStatus, Tool, ToolContext


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def leased(db: Database, clock: Clock) -> SQLiteJournal:
    j = SQLiteJournal(db, clock=clock)
    j.create_run("r", {}, {}, "s", 1, "h")
    return j


def test_live_lease_blocks_a_second_worker_until_released(leased: SQLiteJournal) -> None:
    token = leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    with pytest.raises(LeaseHeldError, match="elsewhere:1"):
        leased.acquire_lease("r", "elsewhere:2", ttl_s=60)
    leased.release_lease("r", token)
    assert leased.get_lease("r") is None
    assert leased.acquire_lease("r", "elsewhere:2", ttl_s=60) != token
    assert [e.kind for e in leased.events("r")] == []  # a free run is acquired without a takeover event


def test_expired_lease_is_taken_over_and_journaled(leased: SQLiteJournal, clock: Clock) -> None:
    leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    clock.now += 61
    token = leased.acquire_lease("r", "elsewhere:2", ttl_s=60)
    lease = leased.get_lease("r")
    assert lease is not None
    assert (lease.token, lease.owner, lease.expires_at) == (token, "elsewhere:2", clock.now + 60)
    taken = [e.payload for e in leased.events("r") if e.kind == "lease_taken_over"]
    assert taken == [{"from": "elsewhere:1", "to": "elsewhere:2", "how": "expired"}]


def test_steal_takes_a_live_lease_and_fences_out_the_old_holder(leased: SQLiteJournal) -> None:
    old = leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    leased.acquire_lease("r", "elsewhere:2", ttl_s=60, steal=True)
    assert [e.payload["how"] for e in leased.events("r") if e.kind == "lease_taken_over"] == ["stolen"]
    with pytest.raises(LeaseLostError):
        leased.append("r", 0, "model_intent", {"a": 1}, lease=old)


def test_writes_with_a_lost_lease_are_refused_and_write_nothing(leased: SQLiteJournal) -> None:
    old = leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    eff = EffectRecord("rk_1", "r", 1, "pay", EffectClass.IRREVERSIBLE, {"amount": 5}, EffectStatus.PENDING, None, "")
    assert leased.record_tool_intent("r", 1, {"tool": "pay"}, eff, lease=old)
    leased.acquire_lease("r", "elsewhere:2", ttl_s=60, steal=True)
    events_before = len(leased.events("r"))
    attempts: list[Any] = [
        lambda: leased.append("r", 0, "model_intent", {}, lease=old),
        lambda: leased.set_status("r", RunStatus.FAILED, "late", lease=old),
        lambda: leased.record_tool_intent("r", 2, {"tool": "pay"}, None, lease=old),
        lambda: leased.record_tool_result("r", 1, {"result": "late"}, "rk_1", EffectStatus.CONFIRMED, lease=old),
        lambda: leased.set_effect_status("rk_1", EffectStatus.UNKNOWN, "late", lease=old),
        lambda: leased.request_approval("apr_1", "r", 3, "pay", {}, "late", lease=old),
    ]
    for attempt in attempts:
        with pytest.raises(LeaseLostError):
            attempt()
    assert len(leased.events("r")) == events_before
    assert leased.get_run("r").status is RunStatus.RUNNING
    effect = leased.get_effect("rk_1")
    assert effect is not None
    assert effect.status is EffectStatus.PENDING
    assert leased.get_approval_for_step("r", 3) is None


def test_release_only_drops_the_matching_token(leased: SQLiteJournal) -> None:
    old = leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    new = leased.acquire_lease("r", "elsewhere:2", ttl_s=60, steal=True)
    leased.release_lease("r", old)  # the old holder's cleanup must not free the new holder's lease
    lease = leased.get_lease("r")
    assert lease is not None
    assert lease.token == new


def test_every_fenced_write_renews_the_lease(leased: SQLiteJournal, clock: Clock) -> None:
    token = leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    clock.now += 50
    leased.append("r", 0, "model_intent", {}, lease=token)
    clock.now += 50  # 100 s after acquiring, but only 50 s after the last write
    with pytest.raises(LeaseHeldError):
        leased.acquire_lease("r", "elsewhere:2", ttl_s=60)


def test_an_expired_lease_nobody_took_still_belongs_to_its_holder(leased: SQLiteJournal, clock: Clock) -> None:
    token = leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    clock.now += 600  # a very slow model call; nobody else wanted the run
    leased.append("r", 0, "model_result", {}, lease=token)
    lease = leased.get_lease("r")
    assert lease is not None
    assert lease.expires_at == clock.now + 60


def test_unleased_writes_are_unconditional(leased: SQLiteJournal) -> None:
    leased.acquire_lease("r", "elsewhere:1", ttl_s=60)
    leased.append("r", -1, "note", {"by": "operator"})
    leased.set_status("r", RunStatus.ESCALATED, "by hand")
    assert leased.get_run("r").status is RunStatus.ESCALATED


def test_a_lease_held_by_an_exited_local_process_is_taken_over_at_once(leased: SQLiteJournal) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert not _pid_alive(proc.pid)
    leased.acquire_lease("r", f"{socket.gethostname()}:{proc.pid}", ttl_s=600)
    leased.acquire_lease("r", default_lease_owner(), ttl_s=600)
    assert [e.payload["how"] for e in leased.events("r") if e.kind == "lease_taken_over"] == ["holder exited"]


def test_a_live_local_holder_and_unknown_owners_keep_their_lease(leased: SQLiteJournal) -> None:
    assert _pid_alive(int(default_lease_owner().rpartition(":")[2]))
    for owner in (default_lease_owner(), "other-host:1", f"{socket.gethostname()}:not-a-pid"):
        token = leased.acquire_lease("r", owner, ttl_s=600)
        with pytest.raises(LeaseHeldError):
            leased.acquire_lease("r", "elsewhere:2", ttl_s=600)
        leased.release_lease("r", token)


# ----------------------------------------------------------------------------- agents


def _counting_model(calls: list[int]) -> ScriptedModel:
    def flow(request: ModelRequest) -> ModelResponse:
        calls.append(1)
        return pay_flow(request)

    return ScriptedModel(flow)


def test_a_hung_worker_cannot_overwrite_the_worker_that_took_over(tmp_path: Path, clock: Clock) -> None:
    """The regression proposed in #7: A hangs inside `pay`, B is refused, then takes over at expiry; A's late writes are refused."""
    path = tmp_path / "shared.db"
    journal_a = SQLiteJournal(Database(path, durability="normal"), clock=clock)
    journal_b = SQLiteJournal(Database(path, durability="normal"), clock=clock)
    bank = Bank()
    entered, release = threading.Event(), threading.Event()

    def hanging_pay(args: dict[str, Any], ctx: ToolContext) -> Any:
        entered.set()
        assert release.wait(30)
        return {"to": args["to"], "amount": args["amount"], "key": ctx.idempotency_key, "by": "A"}

    tools_a = [t if t.name != "pay" else Tool("pay", t.description, hanging_pay, t.effect, t.args_model) for t in bank_tools()]
    agent_a = Agent(
        spec=bank_spec(),
        model=_counting_model([]),
        tools=tools_a,
        journal=journal_a,
        env=bank,
        sleep=no_sleep,
        lease_owner="worker-a:1",
        lease_ttl_s=60,
    )
    run_id = agent_a.start("pay alice 30")
    outcome: dict[str, BaseException] = {}

    def run_a() -> None:
        try:
            agent_a.resume(run_id)
        except BaseException as exc:
            outcome["a"] = exc

    worker = threading.Thread(target=run_a)
    worker.start()
    assert entered.wait(30)

    b_calls: list[int] = []
    agent_b = Agent(
        spec=bank_spec(),
        model=_counting_model(b_calls),
        tools=bank_tools(),
        journal=journal_b,
        env=bank,
        sleep=no_sleep,
        lease_owner="worker-b:1",
        lease_ttl_s=60,
    )
    calls_before = dict(bank.calls)
    with pytest.raises(LeaseHeldError):
        agent_b.resume(run_id)
    assert b_calls == []
    assert bank.calls == calls_before

    clock.now += 61
    result = agent_b.resume(run_id)
    assert result.status is RunStatus.COMPLETED
    assert len(bank.payments) == 1

    release.set()
    worker.join(30)
    assert isinstance(outcome.get("a"), LeaseLostError)

    pay_step = next(e.step for e in journal_b.events(run_id) if e.kind == "tool_intent" and e.payload["tool"] == "pay")
    result_event = journal_b.get_event(run_id, pay_step, "tool_result")
    assert result_event is not None
    assert "by" not in (result_event.payload["result"] or {})  # B's result, not A's
    effect = next(e for e in journal_b.effects(run_id) if e.tool == "pay")
    assert effect.status is EffectStatus.CONFIRMED
    assert effect.result == result_event.payload["result"]
    assert journal_b.get_run(run_id).status is RunStatus.COMPLETED
    assert journal_b.get_lease(run_id) is None
    taken = [e.payload for e in journal_b.events(run_id) if e.kind == "lease_taken_over"]
    assert taken == [{"from": "worker-a:1", "to": "worker-b:1", "how": "expired"}]
    journal_a.db.close()
    journal_b.db.close()


def test_resume_can_steal_a_live_lease(journal: SQLiteJournal, bank: Bank) -> None:
    agent = Agent(spec=bank_spec(), model=_counting_model([]), tools=bank_tools(), journal=journal, env=bank, sleep=no_sleep)
    run_id = agent.start("pay alice 30")
    journal.acquire_lease(run_id, "hung-host:1", ttl_s=600)
    with pytest.raises(LeaseHeldError, match="hung-host:1") as held:
        agent.resume(run_id)
    assert "--steal-lease" in held.value.hint
    assert agent.resume(run_id, steal_lease=True).status is RunStatus.COMPLETED
    assert journal.get_lease(run_id) is None


def test_the_lease_is_released_when_a_run_pauses_for_approval(journal: SQLiteJournal, bank: Bank) -> None:
    spec = bank_spec(tool_rules=[{"tool": "pay", "approval_above": {"amount": 10}}])
    agent = Agent(spec=spec, model=_counting_model([]), tools=bank_tools(), journal=journal, env=bank, sleep=no_sleep)
    result = agent.run("pay alice 30")
    assert result.status is RunStatus.AWAITING_APPROVAL
    assert journal.get_lease(result.run_id) is None


class _PausingJournal(SQLiteJournal):
    """Parks the first ``acquire_lease`` for ``pause_run`` before it touches SQLite."""

    def __init__(self, db: Database) -> None:
        super().__init__(db)
        self.pause_run = ""
        self.entered, self.go_on = threading.Event(), threading.Event()

    def acquire_lease(self, run_id: str, owner: str, ttl_s: float = 60, *, steal: bool = False) -> str:
        if run_id == self.pause_run:
            self.entered.set()
            assert self.go_on.wait(30)
        return super().acquire_lease(run_id, owner, ttl_s, steal=steal)


def test_one_agent_cannot_execute_two_runs_at_once(db: Database, bank: Bank) -> None:
    """The agent is busy from before it acquires a lease, not only once it holds one.

    Otherwise two threads can both get in, and the first to finish clears the
    other's token, which makes the other's later writes unfenced.
    """
    journal = _PausingJournal(db)
    calls: list[int] = []
    agent = Agent(spec=bank_spec(), model=_counting_model(calls), tools=bank_tools(), journal=journal, env=bank, sleep=no_sleep)
    run_a, run_b = agent.start("pay alice 30"), agent.start("pay bob 20")
    journal.pause_run = run_a
    results: list[RunStatus] = []
    worker = threading.Thread(target=lambda: results.append(agent.resume(run_a).status))
    worker.start()
    try:
        assert journal.entered.wait(30)
        with pytest.raises(RatchetError, match="already executing"):
            agent.resume(run_b)
        assert calls == []
        assert journal.get_lease(run_b) is None
    finally:
        journal.go_on.set()
        worker.join(30)
    assert results == [RunStatus.COMPLETED]  # the refused call did not disturb the run in progress
    assert agent.resume(run_b).status is RunStatus.COMPLETED


def test_an_agent_is_reusable_after_acquiring_or_releasing_a_lease_fails(
    journal: SQLiteJournal, bank: Bank, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = Agent(spec=bank_spec(), model=_counting_model([]), tools=bank_tools(), journal=journal, env=bank, sleep=no_sleep)
    run_id = agent.start("pay alice 30")
    token = journal.acquire_lease(run_id, "elsewhere:1", ttl_s=600)
    with pytest.raises(LeaseHeldError):
        agent.resume(run_id)
    journal.release_lease(run_id, token)

    def failing_release(run_id: str, token: str) -> None:
        raise OSError("disk I/O error")

    with monkeypatch.context() as m:
        m.setattr(journal, "release_lease", failing_release)
        with pytest.raises(OSError, match="disk I/O error"):
            agent.resume(run_id)
    assert agent.run("pay bob 20").status is RunStatus.COMPLETED
