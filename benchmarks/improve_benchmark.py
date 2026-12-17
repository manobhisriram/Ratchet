"""Improvement benchmark: several iterations of the ratchet loop, measured on train, validation and held-out.

For each domain, in a fresh workspace:

1. record one live attempt per task (the "production traces" replays use);
2. evaluate the baseline spec on every split (live, ``--eval-repeats`` attempts
   per task, a seed different from the one used to validate candidates);
3. run ``--iterations`` improvement iterations. Each mines train failures,
   clusters them, proposes candidates (offline proposer), lints them, validates
   them in the replay sandbox and stores proposals. The best accepted proposal
   (largest validation gain) is approved **automatically, for the benchmark
   only**, and labelled as such in the spec history;
4. after every approval, evaluate the new version on every split exactly like
   the baseline, and compute a paired bootstrap interval of the held-out change
   vs the baseline.

Held-out is never mined and never used to accept a change.

Usage::

    uv run python benchmarks/improve_benchmark.py
    uv run python benchmarks/improve_benchmark.py --domains itdesk --iterations 2 --eval-repeats 3
    uv run python benchmarks/improve_benchmark.py --proposer llm --provider anthropic --max-cost 3   # real model, your own key
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import SCRIPTED_LABEL, metadata, pct, save, table

from ratchet.config import RatchetSettings, load_settings
from ratchet.domain import load_domain
from ratchet.evals.metrics import paired_difference
from ratchet.evals.runner import EvalReport
from ratchet.improve.loop import ImproveConfig, approve_proposal, run_improvement, tool_effects
from ratchet.improve.model_selection import proposer_override
from ratchet.improve.proposer import LLMProposer, OfflineProposer, Proposer
from ratchet.improve.validate import AcceptanceConfig
from ratchet.models.budget import BudgetedModel, CostBudget
from ratchet.models.scripted import ScriptedModel
from ratchet.workspace import Workspace

APPROVER = "improve_benchmark.py (automatic approval, benchmark only)"
EVAL_SEED = 100
SPLITS = ("train", "validation", "held_out")
REASONS = {
    "rejected by policy linter": "linter",
    "no significant validation improvement": "not significant",
    "regressions on": "regression",
    "breaks ": "broke a passing check",
    "tokens per attempt grow": "cost",
    "cost per attempt grows": "cost",
    "more diverged replays": "divergence",
    "change does not apply": "invalid",
}


def split_metrics(report: EvalReport) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, m in report.metrics.items():
        k = max(m.pass_hat_k)
        out[split] = {
            "tasks": m.tasks,
            "attempts": m.attempts,
            "success": m.success.mean,
            "success_ci95": [m.success.low, m.success.high],
            "k": k,
            "pass_hat_k": m.pass_hat_k[k],
            "pass_at_k": m.pass_at_k[k],
            "mean_tokens": m.mean_tokens,
            "escalation_rate": m.escalation_rate,
        }
    return out


def held_out_delta(base: EvalReport, new: EvalReport) -> dict[str, float]:
    b, a = base.per_task_success("held_out"), new.per_task_success("held_out")
    tasks = sorted(set(a) & set(b))
    d = paired_difference([b[t] for t in tasks], [a[t] for t in tasks], seed=EVAL_SEED)
    return {"mean": d.mean, "low": d.low, "high": d.high}


def reason_counts(proposals: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for p in proposals:
        for r in p.evidence.get("verdict", {}).get("reasons", []):
            key = next((v for k, v in REASONS.items() if r.startswith(k)), "other")
            counts[key] = counts.get(key, 0) + 1
    return counts


def proposer_settings(args: argparse.Namespace, settings: RatchetSettings) -> tuple[str, str]:
    """Resolve the proposer provider/model, including inherited defaults."""
    agent_model = settings.resolved_model()
    override = proposer_override(settings, args.provider, agent_model, args.proposer_provider, args.proposer_model)
    if override is None:
        return args.provider, agent_model
    provider, model = override
    resolved = settings.model_copy(update={"provider": provider, "model": model})
    return provider, resolved.resolved_model()


def run_domain(domain_ref: str, args: argparse.Namespace, home: Path) -> dict[str, Any]:
    domain = load_domain(domain_ref)
    settings = load_settings().model_copy(update={"provider": args.provider})
    ws = Workspace(home / domain_ref, settings).ensure()
    try:
        cost_budget = CostBudget(args.max_cost)
        if args.provider == "scripted":
            script = domain.scripted_policy()
            assert script is not None
            model: Any = ScriptedModel(script)
        else:
            model = BudgetedModel(ws.model(domain), budget=cost_budget)
        if args.proposer == "offline":
            proposer: Proposer = OfflineProposer(tool_effects(domain))
        else:
            override = proposer_override(ws.settings, args.provider, model.model, args.proposer_provider, args.proposer_model)
            if override is not None:
                proposer_llm = BudgetedModel(ws.model(domain, provider=override[0], model=override[1]), budget=cost_budget)
            else:
                proposer_llm = model
            if proposer_llm.name == "scripted":
                raise ValueError("--proposer llm needs a real --proposer-provider or --provider")
            proposer = LLMProposer(proposer_llm, redactor=ws.redactor)
        spec = ws.spec_for(domain)
        runner = ws.eval_runner(domain, model)
        runner.run(spec, repeats=1, record=True)
        baseline = runner.run(spec, repeats=args.eval_repeats, seed=EVAL_SEED)
        rows: list[dict[str, Any]] = [
            {"iteration": 0, "version": spec.version, "change": "baseline", "metrics": split_metrics(baseline), "held_out_delta": None}
        ]
        effects = tool_effects(domain)
        cfg = ImproveConfig(acceptance=AcceptanceConfig(repeats=args.validate_repeats))
        for i in range(1, args.iterations + 1):
            t0 = time.monotonic()
            res = run_improvement(domain, runner, ws.specs, ws.proposals, proposer, config=cfg)
            counts = {
                "clusters": len(res.clusters),
                "candidates": len(res.proposals),
                "accepted": len(res.accepted),
                "auto_rejected": len(res.proposals) - len(res.accepted),
                "rejection_reasons": reason_counts(res.proposals),
                "kinds": {k: sum(p.kind == k for p in res.proposals) for k in sorted({p.kind for p in res.proposals})},
            }
            if not res.accepted:
                rows.append({"iteration": i, "version": res.base_version, "change": "(nothing accepted; stopped)", "counts": counts})
                print(f"{domain_ref} iteration {i}: nothing accepted ({time.monotonic() - t0:.0f}s)", flush=True)
                break
            best = max(res.accepted, key=lambda p: p.evidence["comparisons"]["validation"]["diff"]["mean"])
            new = approve_proposal(best.proposal_id, proposals=ws.proposals, specs=ws.specs, effects=effects, by=APPROVER)
            report = runner.run(new, repeats=args.eval_repeats, seed=EVAL_SEED)
            rows.append(
                {
                    "iteration": i,
                    "version": new.version,
                    "change": best.title,
                    "proposal_id": best.proposal_id,
                    "validation_gain_at_accept": best.evidence["comparisons"]["validation"]["diff"],
                    "metrics": split_metrics(report),
                    "held_out_delta": held_out_delta(baseline, report),
                    "counts": counts,
                }
            )
            print(f"{domain_ref} iteration {i}: applied '{best.title}' as v{new.version} ({time.monotonic() - t0:.0f}s)", flush=True)
        final = ws.specs.current(spec.name)
        return {
            "domain": domain_ref,
            "suite_sizes": {s: len(domain.suite().split(s)) for s in SPLITS},
            "rows": rows,
            "spec_diff": ws.specs.diff(spec.name, spec.version, final.version),
            "history": [h.__dict__ for h in ws.specs.history(spec.name)],
        }
    finally:
        ws.close()


def markdown(meta: dict[str, Any], args: argparse.Namespace, results: list[dict[str, Any]]) -> str:
    proposer_label = args.proposer
    if args.proposer == "llm":
        proposer_label += f" ({meta['proposer_provider']}, {meta['proposer_model']})"
    md = [
        "# Improvement benchmark: iterations of the ratchet loop",
        "",
        f"> **{meta['label']}**" if args.provider == "scripted" else f"> {meta['label']}",
        "",
        f"Command: `{meta['command']}`  ",
        f"Commit: `{meta['git_commit']}`, Ratchet {meta['ratchet_version']}, Python {meta['python']}, {meta['platform']}  ",
        f"Started: {meta['started_at']}. Proposer: {proposer_label}. Candidates validated in the replay sandbox with "
        f"{args.validate_repeats} attempts per task; every version below evaluated live with {args.eval_repeats} attempts "
        f"per task (seed {EVAL_SEED}).",
        "",
        "Success = mean per-task pass rate with a 95% bootstrap interval over tasks. pass^k = chance that all k attempts of a task "
        "pass. Held-out change = paired bootstrap 95% interval of (version - baseline) over held-out tasks. Held-out tasks are "
        "never mined and never used to accept a change. Approvals here are automatic and labelled as such; in real use a human "
        "approves each change with `ratchet approve`.",
    ]
    for res in results:
        md += [
            "",
            f"## {res['domain']} (train {res['suite_sizes']['train']}, validation {res['suite_sizes']['validation']}, "
            f"held-out {res['suite_sizes']['held_out']} tasks)",
            "",
        ]
        trows = []
        for r in res["rows"]:
            if "metrics" not in r:
                c = r["counts"]
                trows.append(
                    [
                        r["iteration"],
                        f"v{r['version']}",
                        r["change"],
                        "",
                        "",
                        "",
                        "",
                        "",
                        f"{c['candidates']} / {c['accepted']} / {_reasons(c)}",
                    ]
                )
                continue
            m = r["metrics"]
            h = m["held_out"]
            delta = r["held_out_delta"]
            counts = r.get("counts")
            trows.append(
                [
                    r["iteration"],
                    f"v{r['version']}",
                    r["change"],
                    _ci(m["train"]),
                    _ci(m["validation"]),
                    _ci(h),
                    pct(h["pass_hat_k"]),
                    "-" if delta is None else f"{delta['mean'] * 100:+.1f} pts [{delta['low'] * 100:+.1f}, {delta['high'] * 100:+.1f}]",
                    "-" if counts is None else f"{counts['candidates']} / {counts['accepted']} / {_reasons(counts)}",
                ]
            )
        md.append(
            table(
                [
                    "iter",
                    "version",
                    "change applied",
                    "train success",
                    "validation success",
                    "held-out success",
                    f"held-out pass^{args.eval_repeats}",
                    "held-out change vs baseline",
                    "candidates / accepted / auto-rejected because",
                ],
                trows,
            )
        )
        md += [
            "",
            "<details><summary>Spec diff, baseline to final</summary>",
            "",
            "```diff",
            res["spec_diff"].rstrip() or "(no change)",
            "```",
            "",
            "</details>",
        ]
    md += ["", f"Total wall time: {meta['duration_s']:.0f}s. Raw data: `{args.name}.json`."]
    return "\n".join(md)


def _ci(m: dict[str, Any]) -> str:
    return f"{pct(m['success'])} [{pct(m['success_ci95'][0])}, {pct(m['success_ci95'][1])}]"


def _reasons(c: dict[str, Any]) -> str:
    r = c["rejection_reasons"]
    return ", ".join(f"{k} {v}" for k, v in sorted(r.items())) or "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domains", default="shopdesk,itdesk")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--eval-repeats", type=int, default=5)
    parser.add_argument("--validate-repeats", type=int, default=3)
    parser.add_argument("--proposer", choices=["offline", "llm"], default="offline")
    parser.add_argument("--provider", default="scripted", help="scripted (default) or a real provider (needs its API key).")
    parser.add_argument("--proposer-provider", default=None, help="LLM proposer provider (defaults to --provider).")
    parser.add_argument("--proposer-model", default=None, help="LLM proposer model (defaults to the agent model).")
    parser.add_argument("--max-cost", type=float, default=3.0, help="USD cap per domain for real providers.")
    parser.add_argument("--name", default="improve")
    args = parser.parse_args()
    meta = metadata(sys.argv, args.provider)
    settings = load_settings().model_copy(update={"provider": args.provider})
    if args.proposer == "llm":
        meta["proposer_provider"], meta["proposer_model"] = proposer_settings(args, settings)
        if meta["proposer_provider"] == "scripted":
            parser.error("--proposer llm needs a real --proposer-provider or --provider")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ratchet-improve-bench-") as tmp:
        results = [run_domain(d, args, Path(tmp)) for d in args.domains.split(",")]
    meta["duration_s"] = round(time.monotonic() - started, 1)
    if args.provider == "scripted":
        meta["label"] = SCRIPTED_LABEL
    jpath, mpath = save(args.name, {"meta": meta, "settings": vars(args), "results": results}, markdown(meta, args, results))
    print(f"Wrote {jpath} and {mpath}")


if __name__ == "__main__":
    main()
