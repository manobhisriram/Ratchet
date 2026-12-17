"""The ratchet loop: mine -> cluster -> propose -> validate -> report -> human approval.

Data hygiene, enforced here:

* failures are mined from the ``train`` split only;
* the accept rule uses the ``validation`` split;
* ``held_out`` is evaluated only for candidates that already passed every
  check, purely to *report* transfer; it never influences any decision and is
  never shown to the proposer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ratchet._util import new_id, now_iso
from ratchet.domain import Domain
from ratchet.errors import PolicyViolationError, RatchetError
from ratchet.evals.runner import EvalReport, EvalRunner
from ratchet.improve.cluster import Embedder, FailureCluster, cluster_failures
from ratchet.improve.mining import mine_failures
from ratchet.improve.proposer import Proposer
from ratchet.improve.store import APPROVED, AUTO_REJECTED, PROPOSED, REJECTED, ProposalRecord, ProposalStore
from ratchet.improve.validate import AcceptanceConfig, SplitComparison, Validator, compare
from ratchet.models.base import ModelProvider
from ratchet.policy.linter import lint_change
from ratchet.spec.changes import SPEC_CHANGES, apply_changes, describe_change
from ratchet.spec.model import HarnessSpec
from ratchet.spec.store import SpecStore, diff_specs
from ratchet.tools.base import EffectClass


@dataclass(frozen=True)
class ImproveConfig:
    """Settings for one improvement iteration."""

    acceptance: AcceptanceConfig = field(default_factory=AcceptanceConfig)
    max_clusters: int = 5
    max_candidates: int = 3
    cluster_threshold: float = 0.75
    seed: int = 0


@dataclass
class ImproveResult:
    """Everything one iteration produced."""

    spec_name: str
    base_version: int
    base_report: EvalReport
    clusters: list[FailureCluster]
    proposals: list[ProposalRecord]
    started_at: str
    finished_at: str = ""

    @property
    def accepted(self) -> list[ProposalRecord]:
        """Proposals waiting for human approval."""
        return [p for p in self.proposals if p.status == PROPOSED]


def tool_effects(domain: Domain) -> dict[str, EffectClass]:
    """Effect class of every tool of a domain."""
    return {t.name: t.effect for t in domain.tools()}


def run_improvement(
    domain: Domain,
    runner: EvalRunner,
    specs: SpecStore,
    proposals: ProposalStore,
    proposer: Proposer,
    *,
    config: ImproveConfig | None = None,
    embedder: Embedder | None = None,
    labeller: ModelProvider | None = None,
    spec: HarnessSpec | None = None,
) -> ImproveResult:
    """Run one improvement iteration and store every candidate as a proposal.

    Args:
        domain: The domain.
        runner: Eval runner with recordings (all evals run in the replay sandbox).
        specs: Spec store; the current version is the starting point.
        proposals: Where proposals and the regression set live.
        proposer: Offline or LLM proposer.
        config: Iteration settings.
        embedder: Embedding used for clustering (default: deterministic hashing).
        labeller: Optional real model to name clusters.
        spec: Override the starting spec (defaults to the store's current version).

    """
    cfg = config or ImproveConfig()
    suite = runner.suite
    base = spec or specs.current(domain.default_spec().name)
    effects = tool_effects(domain)
    validator = Validator(runner, effects, cfg.acceptance, cfg.seed)
    started = now_iso()

    base_report = validator.evaluate(base)
    if not proposals.regression_tasks(suite.name):
        passing = [t for t, r in base_report.per_task_success("train", "validation").items() if r == 1.0]
        proposals.add_regression_tasks(suite.name, passing, f"passing under {base.name} v{base.version} (initial)")
    regression = proposals.regression_tasks(suite.name)

    failures = mine_failures(base_report, suite)
    clusters = cluster_failures(failures, embedder, cfg.cluster_threshold, labeller)[: cfg.max_clusters]

    held_base: EvalReport | None = None
    out: list[ProposalRecord] = []
    seen: set[str] = set()
    for cluster in clusters:
        for cand in proposer.propose(cluster, base, cfg.max_candidates):
            fingerprint = SPEC_CHANGES.dump_json(cand.changes).decode()
            if fingerprint in seen:
                continue  # the same change was already validated for another cluster
            seen.add(fingerprint)
            new_spec, verdict, report = validator.validate(cand, base, base_report, regression)
            held: SplitComparison | None = None
            if verdict.accepted and new_spec is not None:
                if held_base is None:
                    held_base = validator.evaluate(base, ("held_out",))
                held_report = validator.evaluate(new_spec, ("held_out",))
                held = compare("held_out", held_base, held_report, cfg.acceptance, cfg.seed)
            passing_after = [t for t, r in report.per_task_success("train", "validation").items() if r == 1.0] if report else []
            evidence: dict[str, Any] = {
                "cluster": {
                    "id": cluster.cluster_id,
                    "name": cluster.name,
                    "description": cluster.description,
                    "count": cluster.count,
                    "task_ids": cluster.task_ids,
                    "categories": cluster.categories,
                    "example_run_ids": cluster.example_run_ids,
                    "examples": [
                        {"task_id": f.task_id, "input": f.task_input, "tools": f.tool_sequence, "failed": f.messages}
                        for f in cluster.failures[:3]
                    ],
                },
                "candidate": {"mechanism": cand.mechanism, "notes": cand.notes, "changes": [describe_change(c) for c in cand.changes]},
                "verdict": {
                    "accepted": verdict.accepted,
                    "reasons": verdict.reasons,
                    "lint": [asdict(f) for f in verdict.lint],
                    "regressions": verdict.regressions,
                    "check_regressions": verdict.check_regressions,
                    "fixed_tasks": verdict.fixed_tasks,
                },
                "comparisons": {k: asdict(v) for k, v in verdict.comparisons.items()},
                "held_out": asdict(held) if held else None,
                "passing_after": passing_after,
                "acceptance": asdict(cfg.acceptance),
                "model": {"provider": runner.model.name, "model": runner.model.model},
                "mode": "replay",
            }
            record = ProposalRecord(
                proposal_id=new_id("prop"),
                suite=suite.name,
                spec_name=base.name,
                base_version=base.version,
                status=PROPOSED if verdict.accepted else AUTO_REJECTED,
                title=cand.title,
                kind=cand.kind,
                changes=cand.changes,
                diff=diff_specs(base, new_spec) if new_spec is not None else "",
                evidence=evidence,
                created_at=now_iso(),
            )
            proposals.save(record)
            out.append(record)
    return ImproveResult(base.name, base.version, base_report, clusters, out, started, now_iso())


def approve_proposal(
    proposal_id: str,
    *,
    proposals: ProposalStore,
    specs: SpecStore,
    effects: dict[str, EffectClass],
    by: str,
    reason: str = "",
    override_linter: bool = False,
) -> HarnessSpec:
    """Apply a proposal's changes as a new spec version (human decision).

    If the spec moved on since the proposal was validated, the changes are
    re-applied to the current version and re-linted; the stored evidence then
    refers to the older base, which the version note records.

    Raises:
        RatchetError: If the proposal is not awaiting approval.
        PolicyViolationError: If the change weakens safety and ``override_linter`` is False.

    """
    if override_linter and not reason.strip():
        raise RatchetError("Overriding the automatic checks needs a written reason.", hint="Pass --reason '...'; it is recorded.")
    p = proposals.get(proposal_id)
    if p.status not in (PROPOSED, AUTO_REJECTED):
        raise RatchetError(f"Proposal {proposal_id} is already {p.status}.")
    if p.status == AUTO_REJECTED and not override_linter:
        raise RatchetError(
            f"Proposal {proposal_id} failed automatic checks: {'; '.join(p.evidence.get('verdict', {}).get('reasons', []))}",
            hint="Only approve it with --override-linter and a written --reason if you have independent evidence.",
        )
    current = specs.current(p.spec_name)
    new = apply_changes(current, p.changes)
    lint = lint_change(current, new, effects, override_by=by if override_linter else "")
    if not lint.ok:
        raise PolicyViolationError(
            "This change weakens safety: " + "; ".join(f.message for f in lint.findings),
            hint="A human can override with --override-linter --reason '...'; the override is recorded.",
        )
    rebased = "" if current.version == p.base_version else f" (rebased from v{p.base_version} onto v{current.version})"
    note = f"proposal {p.proposal_id}: {p.title}; approved by {by}{rebased}"
    if lint.findings:
        note += f"; LINTER OVERRIDDEN by {by}: {reason}"
    committed = specs.commit(new, note=note, action=f"approve:{p.proposal_id}")
    proposals.add_regression_tasks(p.suite, list(p.evidence.get("passing_after", [])), f"passing after {p.proposal_id}")
    p.status, p.decided_by, p.decision_reason, p.applied_version = APPROVED, by, reason, committed.version
    proposals.save(p)
    return committed


def reject_proposal(proposal_id: str, *, proposals: ProposalStore, by: str, reason: str) -> ProposalRecord:
    """Record a human rejection with its reason."""
    p = proposals.get(proposal_id)
    if p.status not in (PROPOSED, AUTO_REJECTED):
        raise RatchetError(f"Proposal {proposal_id} is already {p.status}.")
    p.status, p.decided_by, p.decision_reason = REJECTED, by, reason
    proposals.save(p)
    return p
