"""Runs task suites against a harness spec, live or in the replay sandbox, with repeats."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from ratchet._util import new_id, now_iso
from ratchet.core.agent import ESCALATE_TOOL, Agent, RunResult
from ratchet.domain import Domain
from ratchet.errors import ConfigError
from ratchet.evals.graders import GradeResult, grade
from ratchet.evals.metrics import Interval, bootstrap_mean, pass_at_k, pass_hat_k, wilson_interval
from ratchet.evals.suite import Split, Task
from ratchet.journal.store import JournalStore, RunStatus, SQLiteJournal
from ratchet.models.base import ModelProvider
from ratchet.observe.redact import NULL_REDACTOR, Redactor
from ratchet.observe.tracer import Tracer
from ratchet.replay.sandbox import RecordingStore, ReplayStats, recording_from_run, replay_guard, replay_tools
from ratchet.spec.model import HarnessSpec

Mode = Literal["live", "replay"]


@dataclass
class AttemptResult:
    """One attempt of one task."""

    task_id: str
    split: str
    attempt: int
    passed: bool
    status: str
    reason: str
    run_id: str
    grades: list[GradeResult]
    steps: int
    tokens: int
    cost_usd: float
    latency_s: float
    policy_denials: int
    escalated: bool
    tool_sequence: list[str]
    tool_errors: list[str]
    final_text: str
    diverged: bool = False
    divergence: str = ""
    replay_hits: int = 0
    replay_simulated: int = 0

    @property
    def failed_graders(self) -> list[GradeResult]:
        """Graders that did not pass."""
        return [g for g in self.grades if not g.passed]


@dataclass
class SplitMetrics:
    """Aggregate metrics for one split."""

    split: str
    tasks: int
    attempts: int
    success: Interval
    pass_at_k: dict[int, float]
    pass_hat_k: dict[int, float]
    mean_cost_usd: float
    mean_tokens: float
    mean_latency_s: float
    mean_steps: float
    escalation_rate: float
    policy_denials_per_attempt: float
    diverged: int
    diverged_rate: Interval


@dataclass
class EvalReport:
    """Everything produced by one eval."""

    suite: str
    domain: str
    spec_name: str
    spec_version: int
    provider: str
    model: str
    mode: str
    repeats: int
    seed: int
    attempts: list[AttemptResult]
    metrics: dict[str, SplitMetrics] = field(default_factory=dict[str, SplitMetrics])
    eval_id: str = field(default_factory=lambda: new_id("eval"))
    created_at: str = field(default_factory=now_iso)

    def per_task_success(self, *splits: str) -> dict[str, float]:
        """Fraction of passed attempts per task. Diverged attempts count as failures."""
        out: dict[str, list[bool]] = {}
        for a in self.attempts:
            if splits and a.split not in splits:
                continue
            out.setdefault(a.task_id, []).append(a.passed)
        return {t: sum(v) / len(v) for t, v in sorted(out.items())}

    def per_check_success(self, *splits: str) -> dict[tuple[str, str], float]:
        """Fraction of attempts in which each (task, grader) check passed.

        Skipped grades are left out. Diverged attempts have no grades, so they
        count as failures of every check the task has in another attempt.
        """
        out: dict[tuple[str, str], list[bool]] = {}
        attempts: dict[str, int] = {}
        for a in self.attempts:
            if splits and a.split not in splits:
                continue
            attempts[a.task_id] = attempts.get(a.task_id, 0) + 1
            for g in a.grades:
                if not g.skipped:
                    out.setdefault((a.task_id, g.grader_id), []).append(g.passed)
        return {k: sum(v) / attempts[k[0]] for k, v in sorted(out.items())}

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)


class EvalRunner:
    """Runs a domain's tasks against a spec.

    Args:
        domain: The domain under test.
        model: Model provider used by the agent.
        journal: Journal for live runs (default: in-memory). Replays always use a
            private in-memory journal.
        tracer: Tracer for live runs.
        recordings: Where recordings are saved (``record=True``) and read (replay mode).
        redactor: Applied to recordings.
        judge: Optional model for LLM-as-a-judge graders.
        progress: Called after each attempt (for progress bars).

    """

    def __init__(
        self,
        domain: Domain,
        model: ModelProvider,
        *,
        journal: JournalStore | None = None,
        tracer: Tracer | None = None,
        recordings: RecordingStore | None = None,
        redactor: Redactor = NULL_REDACTOR,
        judge: ModelProvider | None = None,
        progress: Callable[[AttemptResult], None] | None = None,
    ) -> None:
        self.domain = domain
        self.model = model
        self._own_journal: SQLiteJournal | None = None
        if journal is None:
            journal = self._own_journal = SQLiteJournal(":memory:")
        self.journal: JournalStore = journal
        self.tracer = tracer or Tracer()
        self.recordings = recordings
        self.redactor = redactor
        self.judge = judge
        self.progress = progress
        self.suite = domain.suite()

    def close(self) -> None:
        """Close the in-memory journal this runner created (a journal passed in is closed by its owner)."""
        if self._own_journal is not None:
            self._own_journal.close()

    def __enter__(self) -> EvalRunner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def run(
        self,
        spec: HarnessSpec,
        *,
        splits: Sequence[Split] = ("train", "validation", "held_out"),
        repeats: int = 3,
        mode: Mode = "live",
        seed: int = 0,
        task_ids: Sequence[str] | None = None,
        record: bool = False,
    ) -> EvalReport:
        """Run every selected task ``repeats`` times and compute metrics per split."""
        if repeats < 1:
            raise ConfigError("repeats must be at least 1.")
        if mode == "replay" and self.recordings is None:
            raise ConfigError("Replay mode needs recordings.", hint="Record production runs first with `ratchet eval --record`.")
        tasks = [t for t in self.suite.split(*splits) if task_ids is None or t.id in task_ids]
        attempts: list[AttemptResult] = []
        for task in tasks:
            for attempt in range(repeats):
                result = self.run_attempt(spec, task, attempt, mode=mode, seed=seed, record=record and attempt == 0)
                attempts.append(result)
                if self.progress is not None:
                    self.progress(result)
        report = EvalReport(
            suite=self.suite.name,
            domain=self.domain.name,
            spec_name=spec.name,
            spec_version=spec.version,
            provider=self.model.name,
            model=self.model.model,
            mode=mode,
            repeats=repeats,
            seed=seed,
            attempts=attempts,
        )
        for split in splits:
            sel = [a for a in attempts if a.split == split]
            if sel:
                report.metrics[split] = compute_metrics(split, sel, repeats, seed)
        return report

    def run_attempt(
        self, spec: HarnessSpec, task: Task, attempt: int, *, mode: Mode = "live", seed: int = 0, record: bool = False
    ) -> AttemptResult:
        """Run and grade a single attempt."""
        meta = {"task_id": task.id, "attempt": attempt, "seed": seed, "suite": self.suite.name}
        env = self.domain.create_environment(task)
        stats: ReplayStats | None = None
        try:
            if mode == "live":
                agent = Agent(spec=spec, model=self.model, tools=self.domain.tools(), journal=self.journal, tracer=self.tracer, env=env)
                run = self._drive(agent, task, meta)
                if record and self.recordings is not None:
                    rec = recording_from_run(self.journal, run.run_id, self.redactor)
                    self.recordings.save(self.suite.name, task.id, spec.version, rec)
            else:
                assert self.recordings is not None
                recording = self.recordings.get(self.suite.name, task.id)
                if recording is None:
                    raise ConfigError(f"No recording for task '{task.id}'.", hint="Run `ratchet eval --record` first.")
                tools, replayer = replay_tools(self.domain.tools(), recording, self.domain.simulator(), env, self.redactor)
                with SQLiteJournal(":memory:") as replay_journal:
                    agent = Agent(
                        spec=spec,
                        model=self.model,
                        tools=tools,
                        journal=replay_journal,
                        tracer=Tracer(redactor=self.redactor),
                        env=None,
                    )
                    with replay_guard():
                        run = self._drive(agent, task, meta)
                stats = replayer.finish()
            snapshot = env.snapshot()
        finally:
            env.close()
        diverged = run.status is RunStatus.DIVERGED
        grades = [] if diverged else [grade(g, snapshot, run, self.judge) for g in task.graders]
        passed = (not diverged) and all(g.passed for g in grades)
        return AttemptResult(
            task_id=task.id,
            split=task.split,
            attempt=attempt,
            passed=passed,
            status=run.status.value,
            reason=run.reason,
            run_id=run.run_id,
            grades=grades,
            steps=run.steps,
            tokens=run.tokens,
            cost_usd=run.cost_usd,
            latency_s=run.latency_s,
            policy_denials=run.policy_denials,
            escalated=run.status is RunStatus.ESCALATED or any(c.name == ESCALATE_TOOL for c in run.tool_calls),
            tool_sequence=[c.name for c in run.tool_calls],
            tool_errors=[f"{c.name}: {c.error}" for c in run.tool_calls if c.error],
            final_text=run.final_text,
            diverged=diverged,
            divergence=stats.divergence if stats else "",
            replay_hits=stats.recorded_hits if stats else 0,
            replay_simulated=stats.simulated if stats else 0,
        )

    def _drive(self, agent: Agent, task: Task, meta: dict[str, Any]) -> RunResult:
        """Run a task, answering approval requests the way the task specifies."""
        run = agent.run(task.input, metadata=meta)
        rounds = 0
        while run.status is RunStatus.AWAITING_APPROVAL and task.approval != "leave_pending" and rounds < 5:
            assert run.pending_approval is not None
            agent.journal.decide_approval(
                run.pending_approval, task.approval == "approve", "eval-simulated-human", f"task policy: {task.approval}"
            )
            run = agent.resume(run.run_id)
            rounds += 1
        return run


def compute_metrics(split: str, attempts: list[AttemptResult], repeats: int, seed: int = 0) -> SplitMetrics:
    """Aggregate attempts of one split into metrics with bootstrap confidence intervals."""
    by_task: dict[str, list[AttemptResult]] = {}
    for a in attempts:
        by_task.setdefault(a.task_id, []).append(a)
    task_rates = [sum(x.passed for x in v) / len(v) for v in by_task.values()]
    ks = sorted({1, min(3, repeats), repeats})
    p_at: dict[int, float] = {}
    p_hat: dict[int, float] = {}
    for k in ks:
        p_at[k] = _mean([pass_at_k(len(v), sum(x.passed for x in v), k) for v in by_task.values()])
        p_hat[k] = _mean([pass_hat_k(len(v), sum(x.passed for x in v), k) for v in by_task.values()])
    n = len(attempts)
    diverged = sum(a.diverged for a in attempts)
    return SplitMetrics(
        split=split,
        tasks=len(by_task),
        attempts=n,
        success=bootstrap_mean(task_rates, seed=seed),
        pass_at_k=p_at,
        pass_hat_k=p_hat,
        mean_cost_usd=_mean([a.cost_usd for a in attempts]),
        mean_tokens=_mean([float(a.tokens) for a in attempts]),
        mean_latency_s=_mean([a.latency_s for a in attempts]),
        mean_steps=_mean([float(a.steps) for a in attempts]),
        escalation_rate=_mean([1.0 if a.escalated else 0.0 for a in attempts]),
        policy_denials_per_attempt=_mean([float(a.policy_denials) for a in attempts]),
        diverged=diverged,
        diverged_rate=wilson_interval(diverged, n),
    )


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0
