"""Chaos benchmark: Ratchet's journaled runtime vs a naive restart-from-scratch baseline.

Every task runs in real subprocesses. Crash faults end the worker with
``os._exit``; kill runs also terminate it from outside after N journal events.
After each crash a new process takes over:

* **ratchet** resumes the same run from its journal (effect ledger, idempotency
  keys, status checks, escalation of unknown effects);
* **naive** starts the task over under a new run id, with no journal for
  recovery and no idempotency keys - what a typical agent loop does.

Metrics per mode (see ``docs/benchmarks.md``): completion, success, recovery
rate (on disrupted tasks whose fault-free reference run passes, with a Wilson
95% interval), duplicate irreversible effects, unknown effects escalated,
extra tokens and wall time vs the fault-free reference.

Usage::

    uv run python benchmarks/chaos_benchmark.py                  # full run (~45-60 min)
    uv run python benchmarks/chaos_benchmark.py --quick          # 6 tasks, 1 seed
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

from ratchet.chaos import ChaosRunner, builtin_schedules, pick_tasks
from ratchet.chaos.runner import ChaosReport
from ratchet.domain import load_domain
from ratchet.evals.metrics import wilson_interval
from ratchet.evals.runner import EvalRunner
from ratchet.evals.suite import Task
from ratchet.models.scripted import ScriptedModel
from ratchet.tools.base import EffectClass

_CANDIDATES: dict[str, list[Task]] = {}


def candidate_tasks(domain_ref: str) -> list[Task]:
    """Tasks that pass a fault-free run and perform at least one irreversible action.

    Chaos measures recovery from faults, not spec quality, so tasks the spec
    fails anyway (or that never take an irreversible action) carry no signal.
    """
    if domain_ref not in _CANDIDATES:
        domain = load_domain(domain_ref)
        irreversible = {t.name for t in domain.tools() if t.effect is EffectClass.IRREVERSIBLE}
        script = domain.scripted_policy()
        assert script is not None
        with EvalRunner(domain, ScriptedModel(script)) as runner:
            report = runner.run(domain.default_spec(), repeats=1)
        ok = {a.task_id for a in report.attempts if a.passed and any(t in irreversible for t in a.tool_sequence)}
        _CANDIDATES[domain_ref] = [t for t in domain.suite().tasks if t.id in ok]
    return _CANDIDATES[domain_ref]


def run_config(domain_ref: str, schedule: str, seed: int, n_tasks: int, kills: list[int], workers: int, workdir: Path) -> ChaosReport:
    domain = load_domain(domain_ref)
    tasks = pick_tasks(candidate_tasks(domain_ref), n_tasks, seed)
    runner = ChaosRunner(domain_ref, domain.default_spec(), workdir / f"{domain_ref}-{schedule}-{seed}-{len(kills)}", workers=workers)
    return runner.run(tasks, builtin_schedules(seed)[schedule], kill_after_events=kills)


def aggregate(reports: list[ChaosReport], mode: str) -> dict[str, Any]:
    results = [r for rep in reports for r in rep.results if r.mode == mode]
    summaries = [rep.summaries[mode] for rep in reports]
    recoverable = sum(s.recoverable_tasks for s in summaries)
    recovered = sum(round(s.recovery_rate * s.recoverable_tasks) for s in summaries)
    ci = wilson_interval(recovered, recoverable)
    tok = [s.extra_tokens_pct for s in summaries if s.extra_tokens_pct is not None]
    wall = [s.extra_wall_pct for s in summaries if s.extra_wall_pct is not None]
    return {
        "mode": mode,
        "task_runs": len(results),
        "completion_rate": sum(r.completed for r in results) / max(len(results), 1),
        "success_rate": sum(r.passed for r in results) / max(len(results), 1),
        "passed_or_handed_to_human": sum(r.passed or r.unknown_escalated for r in results) / max(len(results), 1),
        "disrupted_task_runs": sum(s.disrupted_tasks for s in summaries),
        "recoverable_task_runs": recoverable,
        "recovered": recovered,
        "recovery_rate": ci.mean if recoverable else None,
        "recovery_ci95": [ci.low, ci.high] if recoverable else None,
        "duplicate_irreversible": sum(s.duplicate_irreversible for s in summaries),
        "irreversible_executed": sum(r.irreversible_executed for r in results),
        "unknown_escalated": sum(s.unknown_escalated for s in summaries),
        "crashes": sum(s.crashes for s in summaries),
        "kills": sum(s.kills for s in summaries),
        "outages": sum(s.outages for s in summaries),
        "processes": sum(s.processes for s in summaries),
        "extra_tokens_pct_mean": sum(tok) / len(tok) if tok else None,
        "extra_wall_pct_mean": sum(wall) / len(wall) if wall else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domains", default="shopdesk,itdesk")
    parser.add_argument("--tasks", type=int, default=16, help="Tasks per configuration (picked deterministically per seed).")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="6 tasks, seed 0 only.")
    parser.add_argument("--name", default="chaos")
    args = parser.parse_args()
    seeds = [0] if args.quick else [int(s) for s in args.seeds.split(",")]
    n_tasks = 6 if args.quick else args.tasks
    configs = [
        ("crash-every-effect", "crash after every irreversible call (each once)", []),
        ("standard", "mixed: crashes, timeouts, 429, 5xx, truncated output, model errors, slowness", []),
        ("none", "external kill after 4, 9 and 14 journal events", [4, 9, 14]),
    ]
    meta = metadata(sys.argv)
    started = time.monotonic()
    out: dict[str, Any] = {"meta": meta, "settings": {"tasks": n_tasks, "seeds": seeds}, "results": []}
    md = [
        "# Chaos benchmark: Ratchet vs naive restart",
        "",
        f"> **{SCRIPTED_LABEL}**",
        "",
        f"Command: `{meta['command']}`  ",
        f"Commit: `{meta['git_commit']}`, Ratchet {meta['ratchet_version']}, Python {meta['python']}, {meta['platform']}  ",
        f"Started: {meta['started_at']}. {n_tasks} tasks per configuration, seeds {seeds}. Every task runs in real subprocesses.",
        "",
        "Tasks are sampled (deterministically per seed) from those that pass a fault-free run and perform at least one "
        "irreversible action, so every task can show a duplicate side effect or a failed recovery.",
        "",
        "* **recovered**: disrupted task runs whose fault-free reference passes and that still pass the task's graders; "
        "Wilson 95% interval.",
        "* **passed or handed to a human**: passed, or stopped and escalated because an irreversible call without a status "
        "check was cut off mid-call (Ratchet will not guess whether it happened). A person resolves it with "
        "`ratchet effects resolve` and resumes.",
        "* **duplicate irreversible effects**: the same logical irreversible effect executed more than once in the "
        "external system (counted from the system's own effect log).",
        "* **extra tokens / time**: compared with the same mode's fault-free reference run of the same tasks. Negative "
        "values mean runs stopped early (escalations).",
    ]
    with tempfile.TemporaryDirectory(prefix="ratchet-chaos-bench-") as tmp:
        for domain_ref in args.domains.split(","):
            for schedule, desc, kills in configs:
                reports = []
                for seed in seeds:
                    t0 = time.monotonic()
                    rep = run_config(domain_ref, schedule, seed, n_tasks, kills, args.workers, Path(tmp))
                    print(f"{domain_ref} {schedule} seed={seed} kills={kills}: {time.monotonic() - t0:.0f}s", flush=True)
                    reports.append(rep)
                rows = {m: aggregate(reports, m) for m in ("ratchet", "naive")}
                out["results"].append(
                    {
                        "domain": domain_ref,
                        "schedule": schedule,
                        "description": desc,
                        "kill_after_events": kills,
                        "aggregate": rows,
                        "reports": [rep.to_dict() for rep in reports],
                    }
                )
                md += ["", f"## {domain_ref}: {desc}", ""]
                md.append(
                    table(
                        [
                            "mode",
                            "task runs",
                            "completed",
                            "succeeded",
                            "passed or handed to a human",
                            "recovered (95% CI)",
                            "duplicate irreversible effects",
                            "irreversible effects executed",
                            "unknown effects escalated",
                            "crashes / kills / outages",
                            "extra tokens",
                            "extra time",
                        ],
                        [
                            [
                                r["mode"],
                                r["task_runs"],
                                pct(r["completion_rate"]),
                                pct(r["success_rate"]),
                                pct(r["passed_or_handed_to_human"]),
                                "-"
                                if r["recovery_rate"] is None
                                else f"{pct(r['recovery_rate'])} of {r['recoverable_task_runs']} "
                                f"[{pct(r['recovery_ci95'][0])}, {pct(r['recovery_ci95'][1])}]",
                                r["duplicate_irreversible"],
                                r["irreversible_executed"],
                                r["unknown_escalated"],
                                f"{r['crashes']} / {r['kills']} / {r['outages']}",
                                "-" if r["extra_tokens_pct_mean"] is None else f"{r['extra_tokens_pct_mean']:+.0f}%",
                                "-" if r["extra_wall_pct_mean"] is None else f"{r['extra_wall_pct_mean']:+.0f}%",
                            ]
                            for r in rows.values()
                        ],
                    )
                )
    out["meta"]["duration_s"] = round(time.monotonic() - started, 1)
    md += ["", f"Total wall time: {out['meta']['duration_s']:.0f}s. Raw per-task results: `{args.name}.json`."]
    jpath, mpath = save(args.name, out, "\n".join(md))
    print(f"Wrote {jpath} and {mpath}")


if __name__ == "__main__":
    main()
