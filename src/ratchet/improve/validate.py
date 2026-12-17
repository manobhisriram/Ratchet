"""Validation of candidate spec changes: linter, replay evals, regression set, accept rule.

**Accept rule.** A candidate is proposed for human approval only if all hold:

1. it applies cleanly and passes the policy linter;
2. on the ``validation`` split, the one-sided 95% lower confidence bound of the
   mean per-task success difference (candidate - current), from a paired
   percentile bootstrap over tasks, is above zero, and the mean difference is
   at least ``min_effect``;
3. no task in the regression set gets worse by more than ``regression_tolerance``
   (per-task success rate, same seeds), and no individual grader check on a
   train or validation task that passed in every attempt before fails in any
   attempt after. The second part catches blunt fixes such as "escalate
   instead of acting": they make an already failing task fail in a new way
   (the requested work is no longer done), which the task-level check
   cannot see;
4. mean tokens per attempt and mean cost per attempt on validation do not grow
   by more than ``max_cost_increase_pct``;
5. the candidate does not diverge in replay more often than the current spec.

Both versions are evaluated in the replay sandbox with the same seeds and the
same number of repeats, so the comparison is paired (common random numbers).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ratchet.errors import SpecValidationError
from ratchet.evals.metrics import Interval, paired_difference
from ratchet.evals.runner import EvalReport, EvalRunner
from ratchet.evals.suite import Split
from ratchet.improve.proposer import Candidate
from ratchet.policy.linter import LintFinding, lint_change
from ratchet.spec.changes import apply_changes
from ratchet.spec.model import HarnessSpec
from ratchet.tools.base import EffectClass


@dataclass(frozen=True)
class AcceptanceConfig:
    """Thresholds of the accept rule (see module docstring)."""

    repeats: int = 3
    min_effect: float = 0.05
    confidence: float = 0.90
    """Two-sided bootstrap level; 0.90 gives the one-sided 95% lower bound used by the test."""
    regression_tolerance: float = 0.0
    check_regressions: bool = True
    """Also reject a candidate that breaks a grader check that always passed before (rule 3)."""
    max_cost_increase_pct: float = 25.0
    bootstrap_iterations: int = 2000


@dataclass
class SplitComparison:
    """Before/after metrics for one split."""

    split: str
    tasks: int
    before: Interval
    after: Interval
    diff: Interval
    pass_hat_k_before: float
    pass_hat_k_after: float
    tokens_before: float
    tokens_after: float
    cost_before: float
    cost_after: float
    diverged_before: int
    diverged_after: int
    attempts: int


@dataclass
class Verdict:
    """Outcome of validating one candidate."""

    accepted: bool
    reasons: list[str] = field(default_factory=list[str])
    lint: list[LintFinding] = field(default_factory=list[LintFinding])
    regressions: list[str] = field(default_factory=list[str])
    check_regressions: list[str] = field(default_factory=list[str])
    """``task_id:grader_id`` checks that always passed before and now fail."""
    comparisons: dict[str, SplitComparison] = field(default_factory=dict[str, SplitComparison])
    fixed_tasks: list[str] = field(default_factory=list[str])


def compare(split: Split, before: EvalReport, after: EvalReport, cfg: AcceptanceConfig, seed: int = 0) -> SplitComparison:
    """Paired comparison of two reports on one split."""
    b = before.per_task_success(split)
    a = after.per_task_success(split)
    tasks = sorted(set(a) & set(b))
    bv = [b[t] for t in tasks]
    av = [a[t] for t in tasks]
    from ratchet.evals.metrics import bootstrap_mean

    mb, ma = before.metrics.get(split), after.metrics.get(split)
    k = before.repeats
    return SplitComparison(
        split=split,
        tasks=len(tasks),
        before=bootstrap_mean(bv, cfg.bootstrap_iterations, cfg.confidence, seed),
        after=bootstrap_mean(av, cfg.bootstrap_iterations, cfg.confidence, seed),
        diff=paired_difference(bv, av, cfg.bootstrap_iterations, cfg.confidence, seed),
        pass_hat_k_before=mb.pass_hat_k.get(k, 0.0) if mb else 0.0,
        pass_hat_k_after=ma.pass_hat_k.get(k, 0.0) if ma else 0.0,
        tokens_before=mb.mean_tokens if mb else 0.0,
        tokens_after=ma.mean_tokens if ma else 0.0,
        cost_before=mb.mean_cost_usd if mb else 0.0,
        cost_after=ma.mean_cost_usd if ma else 0.0,
        diverged_before=mb.diverged if mb else 0,
        diverged_after=ma.diverged if ma else 0,
        attempts=ma.attempts if ma else 0,
    )


class Validator:
    """Checks candidates against the current spec.

    Args:
        runner: Eval runner configured with recordings (replay mode is used).
        tool_effects: Effect class per tool, for the linter.
        config: Accept-rule thresholds.
        seed: Seed shared by every eval, so comparisons are paired.

    """

    def __init__(self, runner: EvalRunner, tool_effects: dict[str, EffectClass], config: AcceptanceConfig, seed: int = 0) -> None:
        self.runner = runner
        self.tool_effects = tool_effects
        self.config = config
        self.seed = seed

    def evaluate(self, spec: HarnessSpec, splits: tuple[Split, ...] = ("train", "validation")) -> EvalReport:
        """Replay-sandbox eval of ``spec`` on ``splits``."""
        return self.runner.run(spec, splits=splits, repeats=self.config.repeats, mode="replay", seed=self.seed)

    def validate(
        self, candidate: Candidate, base: HarnessSpec, base_report: EvalReport, regression_tasks: list[str]
    ) -> tuple[HarnessSpec | None, Verdict, EvalReport | None]:
        """Apply, lint, evaluate and judge one candidate."""
        verdict = Verdict(accepted=False)
        try:
            new = apply_changes(base, candidate.changes)
        except SpecValidationError as exc:
            verdict.reasons.append(f"change does not apply: {exc.message}")
            return None, verdict, None
        lint = lint_change(base, new, self.tool_effects)
        verdict.lint = lint.findings
        if not lint.ok:
            verdict.reasons.append("rejected by policy linter: " + "; ".join(f.message for f in lint.findings))
            return new, verdict, None

        report = self.evaluate(new)
        cfg = self.config
        for split in ("train", "validation"):
            verdict.comparisons[split] = compare(split, base_report, report, cfg, self.seed)
        val = verdict.comparisons["validation"]

        before = base_report.per_task_success("train", "validation")
        after = report.per_task_success("train", "validation")
        verdict.regressions = sorted(
            t for t in regression_tasks if t in before and after.get(t, 0.0) < before[t] - cfg.regression_tolerance
        )
        if cfg.check_regressions:
            checks_before = base_report.per_check_success("train", "validation")
            checks_after = report.per_check_success("train", "validation")
            verdict.check_regressions = [
                f"{task}:{check}"
                for (task, check), rate in checks_before.items()
                if rate == 1.0 and checks_after.get((task, check), 0.0) < 1.0
            ]
        verdict.fixed_tasks = sorted(t for t in after if after[t] > before.get(t, 0.0) and after[t] == 1.0)

        if not (val.diff.low > 0 and val.diff.mean >= cfg.min_effect):
            verdict.reasons.append(
                f"no significant validation improvement: diff {val.diff.mean * 100:+.1f} pts, "
                f"one-sided {100 - (1 - cfg.confidence) * 50:.0f}% lower bound {val.diff.low * 100:+.1f} "
                f"(need lower bound > 0 and mean >= {cfg.min_effect * 100:.0f})"
            )
        if verdict.regressions:
            verdict.reasons.append(
                f"regressions on {len(verdict.regressions)} previously passing task(s): {', '.join(verdict.regressions[:6])}"
            )
        if verdict.check_regressions:
            verdict.reasons.append(
                f"breaks {len(verdict.check_regressions)} check(s) that always passed before: "
                f"{', '.join(verdict.check_regressions[:6])}"
            )
        limit = 1 + cfg.max_cost_increase_pct / 100
        if val.tokens_before > 0 and val.tokens_after > val.tokens_before * limit:
            verdict.reasons.append(
                f"tokens per attempt grow {(val.tokens_after / val.tokens_before - 1) * 100:.0f}% (limit {cfg.max_cost_increase_pct:.0f}%)"
            )
        if val.cost_before > 0 and val.cost_after > val.cost_before * limit:
            verdict.reasons.append(
                f"cost per attempt grows {(val.cost_after / val.cost_before - 1) * 100:.0f}% (limit {cfg.max_cost_increase_pct:.0f}%)"
            )
        if val.diverged_after > val.diverged_before:
            verdict.reasons.append(f"more diverged replays ({val.diverged_after} vs {val.diverged_before})")
        verdict.accepted = not verdict.reasons
        return new, verdict, report
