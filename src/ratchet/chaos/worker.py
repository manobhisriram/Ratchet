"""Subprocess entry point for chaos runs: ``python -m ratchet.chaos.worker <job.json>``.

The worker runs (or resumes) one task with fault injection in ``exit`` mode,
so an injected crash really ends this process. The parent then starts a new
worker to resume. The last line printed on stdout is a JSON summary.

When the job sets ``kill_at_event``, the worker takes part in a kill handshake:
right after the journal write that brings the run to at least that many
events, it creates ``kill_ready_path`` and blocks. The parent waits for that
file and then kills the process from outside, so every planned kill lands at a
known point instead of wherever a polling loop happened to notice it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from ratchet.chaos.faults import FaultInjector, FaultSchedule
from ratchet.core.agent import Agent, RunResult
from ratchet.domain import load_domain
from ratchet.journal.store import ApprovalRecord, EffectRecord, RunStatus, SQLiteJournal
from ratchet.models.base import ModelProvider
from ratchet.spec.model import load_spec
from ratchet.storage import Database
from ratchet.tools.base import EffectClass, EffectStatus, Tool


class WorkerJob(BaseModel):
    """Everything a worker needs; written to a JSON file by the parent."""

    domain: str
    task_id: str
    spec_path: str
    journal_db: str
    env_db: str
    run_id: str
    action: str  # "start" or "resume"
    mode: str  # "ratchet" or "naive"
    schedule: dict[str, Any]
    attempt: int = 0
    seed: int = 0
    provider: str = "scripted"
    kill_at_event: int | None = None
    kill_ready_path: str | None = None


class KillPointJournal(SQLiteJournal):
    """A journal that parks the process once a run reaches a planned kill point.

    After every method that writes events, it counts the run's events. Once the
    count reaches ``kill_at`` it creates ``ready_path`` (the signal to the
    parent) and blocks until the parent kills the process. The write that
    reached the threshold has already been committed.
    """

    def __init__(self, db: Database, run_id: str, kill_at: int, ready_path: Path) -> None:
        super().__init__(db)
        self._kill_run_id = run_id
        self._kill_at = kill_at
        self._ready_path = ready_path

    def _maybe_park(self) -> None:
        row = self.db.query_one("SELECT COUNT(*) AS n FROM events WHERE run_id=?", (self._kill_run_id,))
        if row is None or int(row["n"]) < self._kill_at:
            return
        self._ready_path.write_text(str(int(row["n"])), encoding="utf-8")
        while True:  # the parent kills this process; nothing after this line runs
            time.sleep(1)

    def append(self, run_id: str, step: int, kind: str, payload: dict[str, Any], *, lease: str | None = None) -> None:
        """Append an event, then park if the kill point is reached."""
        super().append(run_id, step, kind, payload, lease=lease)
        self._maybe_park()

    def record_tool_intent(
        self, run_id: str, step: int, payload: dict[str, Any], effect: EffectRecord | None, *, lease: str | None = None
    ) -> bool:
        """Write a tool intent, then park if the kill point is reached."""
        written = super().record_tool_intent(run_id, step, payload, effect, lease=lease)
        self._maybe_park()
        return written

    def record_tool_result(
        self,
        run_id: str,
        step: int,
        payload: dict[str, Any],
        effect_key: str | None,
        status: EffectStatus | None,
        *,
        lease: str | None = None,
    ) -> None:
        """Write a tool result, then park if the kill point is reached."""
        super().record_tool_result(run_id, step, payload, effect_key, status, lease=lease)
        self._maybe_park()

    def resolve_effect(self, key: str, happened: bool, decided_by: str, result: Any = None) -> EffectRecord:
        """Resolve an effect, then park if the kill point is reached."""
        resolved = super().resolve_effect(key, happened, decided_by, result)
        self._maybe_park()
        return resolved

    def decide_approval(self, approval_id: str, approved: bool, decided_by: str, reason: str) -> ApprovalRecord:
        """Decide an approval, then park if the kill point is reached."""
        decided = super().decide_approval(approval_id, approved, decided_by, reason)
        self._maybe_park()
        return decided


def naive_tools(tools: list[Tool]) -> list[Tool]:
    """Strip effect awareness, the way a runtime without an effect ledger behaves.

    Every tool is treated as safe to retry, receives no idempotency key and has
    no status check.
    """
    return [
        Tool(
            name=t.name,
            description=t.description,
            handler=t.handler,
            effect=EffectClass.READ,
            args_model=t.args_model,
            parameters=t.parameters,
        )
        for t in tools
    ]


def _model(job: WorkerJob, script: Any) -> ModelProvider:
    from ratchet.config import ProviderName, load_settings
    from ratchet.models.factory import create_provider

    settings = load_settings()
    return create_provider(settings, script=script, provider=cast("ProviderName", job.provider))


def run_job(job: WorkerJob) -> dict[str, Any]:
    """Run one worker job and return the summary."""
    domain = load_domain(job.domain)
    task = domain.suite().get(job.task_id)
    spec = load_spec(Path(job.spec_path))
    env = domain.open_environment(Path(job.env_db))
    db = Database(job.journal_db)
    journal = (
        KillPointJournal(db, job.run_id, job.kill_at_event, Path(job.kill_ready_path))
        if job.kill_at_event is not None and job.kill_ready_path is not None
        else SQLiteJournal(db)
    )
    real_tools = domain.tools()
    true_effects = {t.name: t.effect.value for t in real_tools}
    faults = FaultInjector(
        FaultSchedule.model_validate(job.schedule), journal, crash_mode="exit", true_effects=true_effects, once_per="journal"
    )
    tools = real_tools if job.mode == "ratchet" else naive_tools(real_tools)
    agent = Agent(spec=spec, model=_model(job, domain.scripted_policy()), tools=tools, journal=journal, env=env, faults=faults)
    meta = {"task_id": task.id, "attempt": job.attempt, "seed": job.seed, "suite": domain.suite().name}
    try:
        run = agent.resume(job.run_id) if job.action == "resume" else agent.run(task.input, metadata=meta, run_id=job.run_id)
        rounds = 0
        while run.status is RunStatus.AWAITING_APPROVAL and task.approval != "leave_pending" and rounds < 5:
            assert run.pending_approval is not None
            journal.decide_approval(
                run.pending_approval, task.approval == "approve", "chaos-simulated-human", f"task policy: {task.approval}"
            )
            run = agent.resume(run.run_id)
            rounds += 1
    finally:
        env.close()
    return summarise(run)


def summarise(run: RunResult) -> dict[str, Any]:
    """JSON summary of a run, for the parent process."""
    return {
        "run_id": run.run_id,
        "status": run.status.value,
        "reason": run.reason,
        "steps": run.steps,
        "tokens": run.tokens,
        "cost_usd": run.cost_usd,
        "policy_denials": run.policy_denials,
        "tool_calls": [{"name": c.name, "error": c.error, "policy": c.policy, "args": c.args} for c in run.tool_calls],
        "final_text": run.final_text,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = argv if argv is not None else sys.argv[1:]
    job = WorkerJob.model_validate_json(Path(args[0]).read_text(encoding="utf-8"))
    summary = run_job(job)
    sys.stdout.write(json.dumps(summary) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
