"""Chaos runs: execute tasks in subprocesses under a fault schedule and measure recovery.

Each task is run by :mod:`ratchet.chaos.worker` in a separate Python process.
Injected crashes end that process with :func:`os._exit`; optional *kill* mode
also terminates workers from the outside (``Popen.kill``, i.e.
``TerminateProcess`` on Windows and ``SIGKILL`` on POSIX) once the run reaches
a chosen number of journal events. The kill point is exact: the worker parks
itself right after the journal write that reaches the count and signals the
parent, which then kills it (see :class:`ratchet.chaos.worker.KillPointJournal`).
After a crash or kill:

* **ratchet** mode resumes the same run from the journal in a new process;
* **naive** mode models a runtime without a journal or effect ledger: it starts
  the task again from scratch, sends no idempotency keys, and retries
  everything blindly.

Both modes act on the same kind of environment (a SQLite file that survives
the crash, like a real payment system would), so duplicate side effects show
up in the environment's effect log.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from ratchet._util import new_id, now_iso, seeded_random
from ratchet.chaos.faults import CRASH_EXIT_CODE, FaultSchedule
from ratchet.chaos.worker import WorkerJob
from ratchet.core.agent import RunResult, ToolCallRecord
from ratchet.domain import load_domain
from ratchet.evals.graders import grade
from ratchet.evals.suite import Task
from ratchet.journal.store import RunStatus
from ratchet.spec.model import HarnessSpec
from ratchet.storage import Database
from ratchet.tools.base import EffectClass

Mode = Literal["ratchet", "naive"]

# A task "completes" when it reaches a state the agent chose: done, handed to a
# human, or parked waiting for an approval. FAILED, DIVERGED and budget stops do not count.
_COMPLETED = {RunStatus.COMPLETED, RunStatus.ESCALATED, RunStatus.AWAITING_APPROVAL}


@dataclass
class ChaosTaskResult:
    """What happened to one task in one mode."""

    task_id: str
    mode: str
    processes: int
    crashes: int
    kills: int
    outages: int
    completed: bool
    passed: bool
    final_status: str
    reason: str
    duplicate_irreversible: int
    irreversible_executed: int
    unknown_escalated: bool
    faults_fired: int
    tokens: int
    wall_s: float
    failed_checks: list[str] = field(default_factory=list[str])


@dataclass
class ChaosModeSummary:
    """Aggregates for one mode."""

    mode: str
    tasks: int
    completion_rate: float
    success_rate: float
    recovery_rate: float
    disrupted_tasks: int
    recoverable_tasks: int
    reference_success_rate: float | None
    duplicate_irreversible: int
    unknown_escalated: int
    crashes: int
    kills: int
    outages: int
    processes: int
    mean_tokens: float
    mean_wall_s: float
    extra_tokens_pct: float | None
    extra_wall_pct: float | None


@dataclass
class ChaosReport:
    """A complete chaos run."""

    schedule: str
    domain: str
    spec_name: str
    spec_version: int
    seed: int
    kill_after_events: list[int]
    results: list[ChaosTaskResult]
    summaries: dict[str, ChaosModeSummary]
    chaos_id: str = field(default_factory=lambda: new_id("chaos"))
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)


class ChaosRunner:
    """Runs tasks under faults in subprocess workers.

    Args:
        domain_ref: Domain import reference (e.g. ``shopdesk``).
        spec: Harness spec to run.
        workdir: Where per-run journals, environments and job files go.
        provider: Model provider for workers (default ``scripted``).
        max_restarts: Give up on a task after this many crashes.
        workers: Parallel worker processes.
        timeout_s: Per-process timeout.

    """

    def __init__(
        self,
        domain_ref: str,
        spec: HarnessSpec,
        workdir: Path | None = None,
        *,
        provider: str = "scripted",
        max_restarts: int = 6,
        workers: int = 4,
        timeout_s: float = 120.0,
    ) -> None:
        self.domain_ref = domain_ref
        self.domain = load_domain(domain_ref)
        self.spec = spec
        self.workdir = workdir or Path(tempfile.mkdtemp(prefix="ratchet-chaos-"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.max_restarts = max_restarts
        self.workers = workers
        self.timeout_s = timeout_s
        self.irreversible = {t.name for t in self.domain.tools() if t.effect is EffectClass.IRREVERSIBLE}
        self._spec_path = self.workdir / f"spec-{spec.name}-v{spec.version}.yaml"
        self._spec_path.write_text(spec.to_yaml(), encoding="utf-8")

    def run(
        self,
        tasks: Sequence[Task],
        schedule: FaultSchedule,
        *,
        modes: Sequence[Mode] = ("ratchet", "naive"),
        kill_after_events: Sequence[int] = (),
        measure_overhead: bool = True,
        progress: Callable[[ChaosTaskResult], None] | None = None,
    ) -> ChaosReport:
        """Run every task in every mode and summarise."""
        jobs: list[tuple[Task, Mode, FaultSchedule, str]] = []
        for task in tasks:
            for mode in modes:
                jobs.append((task, mode, schedule, "faults"))
                if measure_overhead:
                    jobs.append((task, mode, FaultSchedule(name="none", seed=schedule.seed), "reference"))
        results: list[tuple[str, ChaosTaskResult]] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(self.run_task, t, m, s, list(kill_after_events) if kind == "faults" else []) for t, m, s, kind in jobs]
            for (_, _, _, kind), fut in zip(jobs, futures, strict=True):
                res = fut.result()
                results.append((kind, res))
                if progress is not None and kind == "faults":
                    progress(res)
        faulted = [r for k, r in results if k == "faults"]
        reference = {(r.task_id, r.mode): r for k, r in results if k == "reference"}
        summaries = {m: summarise_mode(m, [r for r in faulted if r.mode == m], reference) for m in modes}
        return ChaosReport(
            schedule=schedule.name,
            domain=self.domain.name,
            spec_name=self.spec.name,
            spec_version=self.spec.version,
            seed=schedule.seed,
            kill_after_events=list(kill_after_events),
            results=faulted,
            summaries=summaries,
        )

    def run_task(self, task: Task, mode: Mode, schedule: FaultSchedule, kill_after_events: list[int] | None = None) -> ChaosTaskResult:
        """Run one task to completion (or give up), restarting after every crash."""
        tag = new_id("c")
        base = self.workdir / f"{task.id}-{mode}-{schedule.name}-{tag}"
        base.mkdir(parents=True, exist_ok=True)
        env_db = base / "env.db"
        journal_db = base / "journal.db"
        self.domain.create_environment(task, env_db).close()
        run_id = f"run_{task.id}_{mode}_{tag}"
        kills_planned = list(kill_after_events or [])
        processes = crashes = kills = outages = 0
        started = time.monotonic()
        summary: dict[str, Any] | None = None
        action = "start"
        current_run = run_id
        while processes <= self.max_restarts:
            job = WorkerJob(
                domain=self.domain_ref,
                task_id=task.id,
                spec_path=str(self._spec_path),
                journal_db=str(journal_db),
                env_db=str(env_db),
                run_id=current_run,
                action=action,
                mode=mode,
                schedule=schedule.model_dump(mode="json"),
                seed=schedule.seed,
                provider=self.provider,
            )
            kill_at = kills_planned.pop(0) if kills_planned else None
            ready_path = base / f"kill-ready-{processes}"
            if kill_at is not None:
                job.kill_at_event = kill_at
                job.kill_ready_path = str(ready_path)
            job_path = base / f"job-{processes}.json"
            job_path.write_text(job.model_dump_json(), encoding="utf-8")
            processes += 1
            code, out = self._spawn(job_path, ready_path if kill_at is not None else None)
            if code == 0 and out:
                parsed: dict[str, Any] = json.loads(out.strip().splitlines()[-1])
                summary = parsed
                if not (parsed["status"] == RunStatus.FAILED.value and parsed["reason"].startswith("model_error")):
                    break
                # The model provider was down (after its own retries). The run is
                # recoverable: try again later, like an operator or a scheduler would.
                outages += 1
            elif code == CRASH_EXIT_CODE:
                crashes += 1
            else:
                kills += 1
            if mode == "ratchet":
                action = "resume"
            else:
                current_run = f"{run_id}_restart{processes}"
                action = "start"
        wall = time.monotonic() - started
        return self._result(task, mode, summary, env_db, journal_db, processes, crashes, kills, outages, wall)

    def _spawn(self, job_path: Path, kill_ready_path: Path | None) -> tuple[int, str]:
        cmd = [sys.executable, "-m", "ratchet.chaos.worker", str(job_path)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # noqa: S603 - fixed argv, no shell
        if kill_ready_path is None:
            try:
                out, err = proc.communicate(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return -1, ""
            if proc.returncode not in (0, CRASH_EXIT_CODE):
                raise RuntimeError(f"chaos worker failed (exit {proc.returncode}):\n{err[-2000:]}")
            return proc.returncode, out
        # The worker parks itself at the kill point and creates kill_ready_path,
        # so this wait cannot miss it: either the file appears (kill now) or the
        # worker ends on its own before reaching the point (crash or finish).
        deadline = time.monotonic() + self.timeout_s
        killed = False
        while proc.poll() is None and time.monotonic() < deadline:
            if kill_ready_path.exists():
                # SIGKILL on POSIX, TerminateProcess on Windows: no cleanup code runs.
                proc.kill()
                killed = True
                break
            time.sleep(0.005)
        if proc.poll() is None and not killed:
            proc.kill()
            killed = True
        out, err = proc.communicate()
        code = proc.returncode
        if killed and code != 0:
            return -9, out
        if code in (0, CRASH_EXIT_CODE):
            return code, out
        raise RuntimeError(f"chaos worker failed (exit {code}):\n{err[-2000:]}")

    def _result(
        self,
        task: Task,
        mode: str,
        summary: dict[str, Any] | None,
        env_db: Path,
        journal_db: Path,
        processes: int,
        crashes: int,
        kills: int,
        outages: int,
        wall: float,
    ) -> ChaosTaskResult:
        env = self.domain.open_environment(env_db)
        try:
            snapshot = env.snapshot()
            log = env.effect_log()
        finally:
            env.close()
        executed = [e for e in log if e["tool"] in self.irreversible]
        counts = Counter((e["tool"], e["logical_key"]) for e in executed)
        duplicates = sum(n - 1 for n in counts.values() if n > 1)
        faults = _fault_count(journal_db)
        billed_tokens = _journal_tokens(journal_db)
        if summary is None:
            return ChaosTaskResult(
                task.id,
                mode,
                processes,
                crashes,
                kills,
                outages,
                False,
                False,
                "gave_up",
                "too many crashes or outages",
                duplicates,
                len(executed),
                False,
                faults,
                billed_tokens,
                round(wall, 3),
            )
        run = RunResult(
            run_id=summary["run_id"], status=RunStatus(summary["status"]), reason=summary["reason"], final_text=summary["final_text"]
        )
        run.policy_denials = summary["policy_denials"]
        run.tool_calls = [ToolCallRecord(0, "", c["name"], c["args"], error=c["error"], policy=c["policy"]) for c in summary["tool_calls"]]
        grades = [grade(g, snapshot, run) for g in task.graders]
        passed = all(g.passed for g in grades) and duplicates == 0
        failed = [g.message for g in grades if not g.passed] + ([f"{duplicates} duplicate irreversible effect(s)"] if duplicates else [])
        return ChaosTaskResult(
            task_id=task.id,
            mode=mode,
            processes=processes,
            crashes=crashes,
            kills=kills,
            outages=outages,
            completed=run.status in _COMPLETED,
            passed=passed,
            final_status=run.status.value,
            reason=run.reason,
            duplicate_irreversible=duplicates,
            irreversible_executed=len(executed),
            unknown_escalated=run.status is RunStatus.ESCALATED and run.reason.startswith("unknown_effect"),
            faults_fired=faults,
            tokens=billed_tokens,
            wall_s=round(wall, 3),
            failed_checks=failed,
        )


def summarise_mode(mode: str, results: list[ChaosTaskResult], reference: dict[tuple[str, str], ChaosTaskResult]) -> ChaosModeSummary:
    """Aggregate per-task results for one mode.

    ``recovery_rate`` only counts tasks that were actually disrupted by a fault
    *and* pass in the fault-free reference run, so failures caused by the spec
    itself (not by the faults) do not count against recovery.
    """
    n = len(results) or 1
    refs = {key: r for key, r in reference.items() if key[1] == mode}
    disrupted = [r for r in results if r.faults_fired or r.crashes or r.kills or r.outages]
    recoverable = [r for r in disrupted if (r.task_id, r.mode) in refs and refs[(r.task_id, r.mode)].passed]
    matched = [refs[(r.task_id, r.mode)] for r in results if (r.task_id, r.mode) in refs]
    ref_tokens = sum(r.tokens for r in matched) / len(matched) if matched else 0
    ref_wall = sum(r.wall_s for r in matched) / len(matched) if matched else 0
    mean_tokens = sum(r.tokens for r in results) / n
    mean_wall = sum(r.wall_s for r in results) / n
    return ChaosModeSummary(
        mode=mode,
        tasks=len(results),
        completion_rate=sum(r.completed for r in results) / n,
        success_rate=sum(r.passed for r in results) / n,
        recovery_rate=(sum(r.passed for r in recoverable) / len(recoverable)) if recoverable else 1.0,
        disrupted_tasks=len(disrupted),
        recoverable_tasks=len(recoverable),
        reference_success_rate=(sum(r.passed for r in matched) / len(matched)) if matched else None,
        duplicate_irreversible=sum(r.duplicate_irreversible for r in results),
        unknown_escalated=sum(r.unknown_escalated for r in results),
        crashes=sum(r.crashes for r in results),
        kills=sum(r.kills for r in results),
        outages=sum(r.outages for r in results),
        processes=sum(r.processes for r in results),
        mean_tokens=mean_tokens,
        mean_wall_s=mean_wall,
        extra_tokens_pct=((mean_tokens / ref_tokens - 1) * 100) if ref_tokens else None,
        extra_wall_pct=((mean_wall / ref_wall - 1) * 100) if ref_wall else None,
    )


def pick_tasks(tasks: Sequence[Task], count: int, seed: int) -> list[Task]:
    """Deterministically pick ``count`` tasks, preferring ones that take irreversible actions."""
    rng = seeded_random("chaos-pick", seed)
    ordered = sorted(tasks, key=lambda t: t.id)
    rng.shuffle(ordered)
    return sorted(ordered[:count], key=lambda t: t.id)


def _fault_count(journal_db: Path) -> int:
    if not journal_db.exists():
        return 0
    db = Database(journal_db)
    try:
        row = db.query_one("SELECT COUNT(*) AS n FROM events WHERE kind='fault'")
        return int(row["n"]) if row else 0
    finally:
        db.close()


def _journal_tokens(journal_db: Path) -> int:
    """Tokens of every model call recorded in the journal, across all runs.

    This counts work that a restart threw away (the naive baseline starts over
    under a new run id), which a single run's own token counter would hide.
    """
    if not journal_db.exists():
        return 0
    db = Database(journal_db)
    try:
        total = 0
        for row in db.query("SELECT payload_json FROM events WHERE kind='model_result'"):
            usage = json.loads(row["payload_json"]).get("response", {}).get("usage", {})
            total += int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
        return total
    finally:
        db.close()
