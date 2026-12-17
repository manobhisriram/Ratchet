"""The ``ratchet`` command line.

Every command has ``--help`` with examples. Errors are printed as one readable
message with a hint; add ``--debug`` (or set ``RATCHET_DEBUG=1``) for the full
traceback.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sqlite3
import sys
import traceback
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from ratchet import __version__
from ratchet.cli._common import (
    console,
    domain_of,
    err_console,
    make_model,
    print_eval,
    print_markdown,
    print_run,
    provider_of,
    scripted_model,
    scripted_note,
    state,
    whoami,
)
from ratchet.errors import ConfigError, NotFoundError, RatchetError
from ratchet.models.budget import CostBudget

app = typer.Typer(
    name="ratchet",
    help=(
        "Ratchet: crash-safe agent runtime that improves its own harness from failures, safely.\n\n"
        "Runs work offline with a scripted model. Start with `ratchet demo`."
    ),
    no_args_is_help=True,
    rich_markup_mode="markdown",
    pretty_exceptions_enable=False,
    add_completion=False,
)
approvals_app = typer.Typer(
    help="List and decide human approvals for paused tool calls.", no_args_is_help=True, rich_markup_mode="markdown"
)
effects_app = typer.Typer(help="Inspect the effect ledger and resolve unknown effects.", no_args_is_help=True, rich_markup_mode="markdown")
traces_app = typer.Typer(help="Browse stored traces (spans with GenAI attributes).", no_args_is_help=True, rich_markup_mode="markdown")
spec_app = typer.Typer(help="Show, list and diff harness spec versions.", no_args_is_help=True, rich_markup_mode="markdown")
app.add_typer(approvals_app, name="approvals")
app.add_typer(effects_app, name="effects")
app.add_typer(traces_app, name="traces")
app.add_typer(spec_app, name="spec")

DomainOpt = Annotated[
    str, typer.Option("--domain", "-d", help="Domain name (shopdesk, itdesk) or module:attribute.", envvar="RATCHET_DOMAIN")
]
ProviderOpt = Annotated[
    str | None,
    typer.Option("--provider", "-p", help="scripted, anthropic, openai, gemini or openai_compatible (default: RATCHET_PROVIDER)."),
]
ModelOpt = Annotated[str | None, typer.Option("--model", "-m", help="Model ID (default: the provider's default from settings).")]
MaxCostOpt = Annotated[
    float | None, typer.Option("--max-cost", help="Stop real model calls after this many USD (default: RATCHET_MAX_COST_USD).")
]
SpecVersionOpt = Annotated[int | None, typer.Option("--spec-version", help="Spec version to use (default: current).")]


def _version(value: bool) -> None:
    if value:
        console.print(f"ratchet {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    home: Annotated[Path | None, typer.Option("--home", help="Workspace directory (default: RATCHET_HOME or .ratchet).")] = None,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="Read settings from this .env file.")] = None,
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on errors.")] = False,
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True, help="Print the version and exit.")] = False,
) -> None:
    state.home, state.env_file, state.debug = home, env_file, debug or state.debug


# ============================================================================ init / doctor
@app.command()
def init(domain: DomainOpt = "shopdesk") -> None:
    """Create the workspace and version 1 of a domain's harness spec.

    **Examples**

    ```
    ratchet init
    ratchet init --domain itdesk
    ratchet --home ./my-ratchet init
    ```
    """
    ws = state.workspace()
    d = domain_of(domain)
    spec = ws.spec_for(d)
    console.print(f"Workspace ready at [bold]{ws.home}[/bold]. Spec [bold]{spec.name}[/bold] is at v{spec.version}.")
    if not Path(".env").exists() and Path(".env.example").exists():
        console.print("Tip: copy .env.example to .env and add API keys to use a real model. Everything works offline without them.")
    console.print("Next: [bold]ratchet demo[/bold], or [bold]ratchet eval -d " + d.name + "[/bold].")


@app.command()
def doctor() -> None:
    """Check the installation, settings and workspace, and run one offline task.

    **Examples**

    ```
    ratchet doctor
    ratchet --env-file prod.env doctor
    ```
    """
    ws = state.workspace()
    s = ws.settings
    t = Table("check", "result", show_edge=False)
    t.add_row("ratchet", __version__)
    t.add_row("python", f"{platform.python_version()} ({sys.executable})")
    t.add_row("sqlite", sqlite3.sqlite_version)
    for extra, module in [
        ("anthropic", "anthropic"),
        ("openai", "openai"),
        ("gemini", "google.genai"),
        ("mcp", "mcp"),
        ("otel", "opentelemetry.sdk"),
    ]:
        t.add_row(f"extra: {extra}", "installed" if _has_module(module) else "not installed")
    keys = {
        "ANTHROPIC_API_KEY": s.anthropic_api_key,
        "OPENAI_API_KEY": s.openai_api_key,
        "GEMINI_API_KEY": s.gemini_api_key,
        "OPENAI_COMPAT_API_KEY": s.openai_compat_api_key,
    }
    for name, value in keys.items():
        t.add_row(name, "set" if value else "not set")
    t.add_row("provider", f"{s.provider} ({s.resolved_model()})")
    t.add_row("workspace", str(ws.home.resolve()))
    t.add_row("cost cap", f"${s.max_cost_usd:.2f}")
    t.add_row("opentelemetry", "enabled" if s.otel_enabled else "disabled")
    ollama_warning = None
    if s.provider == "openai_compatible" or s.openai_compat_model:
        from ratchet.models.ollama import check_ollama

        oc = check_ollama(s.openai_compat_base_url, s.openai_compat_model)
        if oc.reachable:
            t.add_row("ollama", f"{oc.version} at {oc.root}")
            t.add_row("ollama context length", f"{oc.context_length} ({oc.source})" if oc.context_length else "unknown")
        else:
            t.add_row("ollama", f"not reachable at {oc.root}")
        ollama_warning = oc.warning
    console.print(t)
    if ollama_warning:
        console.print(f"[yellow]Warning:[/yellow] {ollama_warning}")
    from ratchet.evals.runner import EvalRunner

    d = domain_of("shopdesk")
    task = d.suite().tasks[0]
    with EvalRunner(d, scripted_model(d)) as runner:
        report = runner.run(d.default_spec(), splits=(task.split,), repeats=1, task_ids=[task.id])
    ok = report.attempts[0].status == "completed"
    console.print(("[green]OK[/green]" if ok else "[red]FAILED[/red]") + f": offline smoke run of {task.id} ({report.attempts[0].status}).")
    if not ok:
        raise typer.Exit(1)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


# ============================================================================ run / resume / runs
@app.command()
def run(
    task: Annotated[str | None, typer.Argument(help="Free-text task. Omit when using --task.")] = None,
    task_id: Annotated[
        str | None, typer.Option("--task", "-t", help="Run a task from the domain's suite (sets up its environment).")
    ] = None,
    env_from: Annotated[str | None, typer.Option("--env-from", help="For free text: seed the environment from this suite task.")] = None,
    domain: DomainOpt = "shopdesk",
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    max_cost: MaxCostOpt = None,
    spec_version: SpecVersionOpt = None,
) -> None:
    """Run one task with the journaled runtime.

    The environment (the domain's database) is kept under the workspace so a
    crashed or paused run can be resumed with `ratchet resume RUN_ID`.

    **Examples**

    ```
    ratchet run --task sd-001-simple
    ratchet run -d itdesk --task it-001-reset_ok
    ratchet run "Ticket T-001 from customer C001: refund my Chef Knife from O1001" --env-from sd-001-simple
    ratchet run --task sd-053-high_value --provider anthropic
    ```
    """
    from ratchet.core.agent import Agent

    ws = state.workspace()
    d = domain_of(domain)
    suite = d.suite()
    seed_ref = task_id or env_from
    if seed_ref is None:
        raise ConfigError("Tell me which environment to use.", hint="Pass --task TASK_ID, or free text with --env-from TASK_ID.")
    seed_task = suite.get(seed_ref)
    text = task or seed_task.input
    spec = ws.specs.get(ws.spec_for(d).name, spec_version) if spec_version else ws.spec_for(d)
    m = make_model(ws, d, provider, model, max_cost)
    from ratchet._util import new_id

    run_id = new_id("run")
    env_path = ws.home / "envs" / f"{run_id}.db"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env = d.create_environment(seed_task, env_path)
    try:
        agent = Agent(spec=spec, model=m, tools=d.tools(), journal=ws.journal, tracer=ws.tracer, env=env, redactor=ws.redactor)
        meta = {"domain": domain, "task_id": seed_task.id, "env_path": str(env_path), "provider": m.name, "model": m.model}
        result = agent.run(text, metadata=meta, run_id=run_id)
    finally:
        env.close()
    scripted_note(m.name)
    print_run(result)


@app.command()
def resume(
    run_id: Annotated[str, typer.Argument(help="Run to continue.")],
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    max_cost: MaxCostOpt = None,
    steal_lease: Annotated[
        bool,
        typer.Option(
            "--steal-lease",
            help="Take the run over although another worker's lease is live (that worker is hung). Its later writes are refused.",
        ),
    ] = False,
) -> None:
    """Continue a run after a crash, an approval decision or a model outage.

    Completed steps are answered from the journal; nothing that already
    happened is done again. Irreversible calls whose outcome is unknown are
    checked with the tool's status check, or escalated.

    While another worker is executing the run (its lease is live), resume
    refuses to start. A lease held by a process on this machine that has
    exited is taken over at once.

    **Examples**

    ```
    ratchet resume run_6f1c2a...
    ratchet resume run_6f1c2a... --steal-lease
    ```
    """
    from ratchet.core.agent import Agent

    ws = state.workspace()
    rec = ws.journal.get_run(run_id)
    domain_ref = rec.meta.get("domain")
    env_path = rec.meta.get("env_path")
    if not domain_ref or not env_path:
        raise ConfigError(f"Run {run_id} was not started by `ratchet run`; resume it from the code that started it.")
    d = domain_of(domain_ref)
    spec = ws.specs.get(rec.spec_name, rec.spec_version)
    m = make_model(ws, d, provider or rec.meta.get("provider"), model or rec.meta.get("model"), max_cost)
    env = d.open_environment(Path(env_path))
    try:
        agent = Agent(spec=spec, model=m, tools=d.tools(), journal=ws.journal, tracer=ws.tracer, env=env, redactor=ws.redactor)
        result = agent.resume(run_id, steal_lease=steal_lease)
    finally:
        env.close()
    print_run(result)


@app.command()
def runs(limit: Annotated[int, typer.Option(help="How many runs to show.")] = 20) -> None:
    """List recent runs from the journal.

    **Examples**

    ```
    ratchet runs
    ratchet runs --limit 50
    ```
    """
    ws = state.workspace()
    t = Table("run", "status", "spec", "task", "reason", "updated", show_edge=False)
    for r in ws.journal.list_runs(limit):
        reason = ws.redactor.text(r.reason)[:50]
        t.add_row(r.run_id, r.status.value, f"{r.spec_name} v{r.spec_version}", str(r.meta.get("task_id", "")), reason, r.updated_at)
    console.print(t)


# ============================================================================ approvals / effects
@approvals_app.command("list")
def approvals_list(all_: Annotated[bool, typer.Option("--all", help="Include decided approvals.")] = False) -> None:
    """List pending approvals.

    **Examples**

    ```
    ratchet approvals list
    ratchet approvals list --all
    ```
    """
    from ratchet.journal.store import ApprovalStatus

    ws = state.workspace()
    items = ws.journal.list_approvals(None if all_ else ApprovalStatus.PENDING)
    t = Table("approval", "run", "tool", "arguments", "why", "status", show_edge=False)
    for a in items:
        t.add_row(a.approval_id, a.run_id, a.tool, json.dumps(ws.redactor.data(a.args)), ws.redactor.text(a.reason), a.status.value)
    console.print(t if items else "No approvals.")


def _decide(approval_id: str, approved: bool, by: str | None, reason: str) -> None:
    ws = state.workspace()
    a = ws.journal.decide_approval(approval_id, approved, by or whoami(), reason)
    console.print(f"{a.approval_id}: {a.status.value} by {a.decided_by}. Continue the run with [bold]ratchet resume {a.run_id}[/bold].")


@approvals_app.command("approve")
def approvals_approve(
    approval_id: str,
    by: Annotated[str | None, typer.Option(help="Who approves (default: your login name).")] = None,
    reason: Annotated[str, typer.Option(help="Why.")] = "",
) -> None:
    """Approve a paused tool call.

    **Examples**

    ```
    ratchet approvals approve apr_123 --reason "verified with the customer"
    ```
    """
    _decide(approval_id, True, by, reason)


@approvals_app.command("reject")
def approvals_reject(
    approval_id: str,
    by: Annotated[str | None, typer.Option(help="Who rejects (default: your login name).")] = None,
    reason: Annotated[str, typer.Option(help="Why.")] = "",
) -> None:
    """Reject a paused tool call (the agent is told it was rejected).

    **Examples**

    ```
    ratchet approvals reject apr_123 --reason "amount looks wrong"
    ```
    """
    _decide(approval_id, False, by, reason)


@effects_app.command("list")
def effects_list(run_id: Annotated[str | None, typer.Argument(help="Only this run.")] = None) -> None:
    """List side effects recorded in the effect ledger.

    **Examples**

    ```
    ratchet effects list
    ratchet effects list run_6f1c2a...
    ```
    """
    ws = state.workspace()
    t = Table("key", "run", "step", "tool", "class", "status", "error", show_edge=False)
    for e in ws.journal.effects(run_id):
        t.add_row(e.idempotency_key, e.run_id, str(e.step), e.tool, e.effect_class.value, e.status.value, e.error[:40])
    console.print(t)


@effects_app.command("resolve")
def effects_resolve(
    key: Annotated[str, typer.Argument(help="Idempotency key of the unknown effect.")],
    happened: Annotated[bool, typer.Option("--happened/--did-not-happen", help="What you found in the external system.")],
    by: Annotated[str | None, typer.Option(help="Who checked (default: your login name).")] = None,
) -> None:
    """Record what really happened to an effect whose outcome was unknown.

    After a crash, an irreversible call without a status check cannot be
    verified automatically; the run escalates. Check the external system, then
    record the answer here and resume the run.

    **Examples**

    ```
    ratchet effects resolve rk_9a1f... --happened
    ratchet effects resolve rk_9a1f... --did-not-happen
    ```
    """
    ws = state.workspace()
    e = ws.journal.resolve_effect(key, happened, by or whoami())
    console.print(
        f"{e.idempotency_key}: marked {'as done' if happened else 'as not done'}. Resume with [bold]ratchet resume {e.run_id}[/bold]."
    )


# ============================================================================ eval / replay
@app.command("eval")
def eval_cmd(
    domain: DomainOpt = "shopdesk",
    split: Annotated[
        list[str] | None, typer.Option("--split", "-s", help="train, validation, held_out (repeatable). Default: all.")
    ] = None,
    repeats: Annotated[int, typer.Option("--repeats", "-k", help="Attempts per task (for pass@k and pass^k).")] = 3,
    task: Annotated[list[str] | None, typer.Option("--task", "-t", help="Only these task IDs (repeatable).")] = None,
    record: Annotated[bool, typer.Option(help="Save tool traces for the replay sandbox (needed by `ratchet improve`).")] = False,
    replay: Annotated[bool, typer.Option(help="Run in the replay sandbox from recordings instead of live tools.")] = False,
    spec_version: SpecVersionOpt = None,
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    max_cost: MaxCostOpt = None,
    seed: Annotated[int, typer.Option(help="Seed (attempt numbering, bootstrap).")] = 0,
    report: Annotated[Path | None, typer.Option(help="Also write the report here (.html, .md or .json).")] = None,
) -> None:
    """Evaluate a harness spec on a domain's task suite.

    Each task runs in a fresh environment. Reports pass@k, pass^k and success
    with 95% bootstrap intervals per split, and saves HTML, Markdown and JSON
    reports in the workspace.

    **Examples**

    ```
    ratchet eval
    ratchet eval -d itdesk --repeats 5 --report itdesk.html
    ratchet eval --record                 # also save recordings for `improve`
    ratchet eval --replay --spec-version 2
    ratchet eval --provider anthropic --split held_out --max-cost 1.00
    ```
    """
    from ratchet.evals.suite import SPLITS

    ws = state.workspace()
    d = domain_of(domain)
    spec = ws.specs.get(ws.spec_for(d).name, spec_version) if spec_version else ws.spec_for(d)
    splits = tuple(split or SPLITS)
    for s in splits:
        if s not in SPLITS:
            raise ConfigError(f"Unknown split '{s}'.", hint=f"Use {', '.join(SPLITS)}.")
    m = make_model(ws, d, provider, model, max_cost)
    with console.status(f"Evaluating {spec.name} v{spec.version} on {d.name} ({'replay' if replay else 'live'})..."):
        runner = ws.eval_runner(d, m)
        rep = runner.run(spec, splits=splits, repeats=repeats, mode="replay" if replay else "live", seed=seed, task_ids=task, record=record)  # type: ignore[arg-type]
    scripted_note(m.name)
    console.print(
        f"Eval [bold]{rep.eval_id}[/bold]: {rep.suite}, spec {spec.name} v{spec.version}, {m.name}/{m.model}, {rep.mode}, k={repeats}"
    )
    print_eval(rep)
    paths = _save_eval(ws, rep, report)
    console.print(f"Reports: {', '.join(str(p) for p in paths)}")
    if record:
        console.print(f"Recorded {len(ws.recordings.tasks(rep.suite))} tasks for the replay sandbox.")


def _save_eval(ws: Any, rep: Any, extra: Path | None) -> list[Path]:
    from ratchet.report import eval_document, write_report

    doc = eval_document(rep)
    paths = [
        write_report(doc, rep.to_dict(), ws.reports_dir / f"{rep.eval_id}.{ext}", redactor=ws.redactor) for ext in ("html", "md", "json")
    ]
    if extra is not None:
        paths.append(write_report(doc, rep.to_dict(), extra, redactor=ws.redactor))
    return paths


@app.command()
def replay(
    task_id: Annotated[str, typer.Argument(help="Recorded task to replay.")],
    domain: DomainOpt = "shopdesk",
    spec_version: SpecVersionOpt = None,
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    max_cost: MaxCostOpt = None,
) -> None:
    """Replay one recorded task against a spec version in the sandbox.

    Tool calls are answered from the recording, then from the domain's
    simulator; anything else stops the attempt as *diverged*. Real tools are
    never called during replay (enforced in code, not by convention).

    **Examples**

    ```
    ratchet eval --record --task sd-001-simple
    ratchet replay sd-001-simple --spec-version 2
    ```
    """
    ws = state.workspace()
    d = domain_of(domain)
    t = d.suite().get(task_id)
    if ws.recordings.get(d.suite().name, task_id) is None:
        raise NotFoundError(f"No recording for {task_id}.", hint=f"Record it first: ratchet eval -d {domain} --record --task {task_id}")
    spec = ws.specs.get(ws.spec_for(d).name, spec_version) if spec_version else ws.spec_for(d)
    m = make_model(ws, d, provider, model, max_cost)
    rep = ws.eval_runner(d, m).run(spec, splits=(t.split,), repeats=1, mode="replay", task_ids=[task_id])
    a = rep.attempts[0]
    scripted_note(m.name)
    console.print(
        f"Replay of [bold]{task_id}[/bold] with {spec.name} v{spec.version}: {'[green]passed' if a.passed else '[red]failed'}[/] ({a.status})"
    )
    console.print(f"Tools: {' > '.join(a.tool_sequence) or '(none)'}")
    console.print(f"Answered from recording: {a.replay_hits}, from simulator: {a.replay_simulated}, diverged: {a.diverged}")
    if a.divergence:
        console.print(f"Divergence: {a.divergence}")
    for g in a.grades:
        if not g.passed:
            console.print(f"  failed {g.grader_id}: {g.message}")


# ============================================================================ chaos
@app.command()
def chaos(
    domain: DomainOpt = "shopdesk",
    schedule: Annotated[str, typer.Option(help="crash-mid-effect, standard, none, or a YAML file.")] = "crash-mid-effect",
    tasks: Annotated[int, typer.Option(help="How many tasks to run (picked deterministically).")] = 10,
    task: Annotated[list[str] | None, typer.Option("--task", "-t", help="Run these task IDs instead (repeatable).")] = None,
    seed: Annotated[int, typer.Option(help="Seed for task choice and probabilistic faults.")] = 0,
    kill_after: Annotated[str | None, typer.Option(help="Also kill the worker from outside after N journal events, e.g. 6,14.")] = None,
    modes: Annotated[str, typer.Option(help="Comma-separated: ratchet, naive.")] = "ratchet,naive",
    workers: Annotated[int, typer.Option(help="Parallel worker processes.")] = 4,
    spec_version: SpecVersionOpt = None,
    provider: ProviderOpt = None,
    report: Annotated[Path | None, typer.Option(help="Also write the report here (.html, .md or .json).")] = None,
) -> None:
    """Run tasks in real subprocesses under a fault schedule and measure recovery.

    Crashes end the worker with `os._exit`; `--kill-after` also kills it from
    outside. Ratchet resumes the same run from its journal; the naive baseline
    starts over without idempotency keys. Reports completion, recovery,
    duplicate irreversible effects (must be zero for ratchet), unknown effects
    escalated, and extra tokens and time caused by the faults.

    **Examples**

    ```
    ratchet chaos
    ratchet chaos --schedule standard --tasks 20 --seed 7
    ratchet chaos -d itdesk --kill-after 5,12 --report chaos.html
    ```
    """
    from ratchet.chaos import ChaosRunner, load_schedule, pick_tasks
    from ratchet.report import chaos_document, write_report

    ws = state.workspace()
    d = domain_of(domain)
    spec = ws.specs.get(ws.spec_for(d).name, spec_version) if spec_version else ws.spec_for(d)
    sched = load_schedule(schedule, seed)
    suite = d.suite()
    chosen = [suite.get(t) for t in task] if task else pick_tasks(suite.tasks, tasks, seed)
    mode_list = [m.strip() for m in modes.split(",") if m.strip()]
    for m in mode_list:
        if m not in ("ratchet", "naive"):
            raise ConfigError(f"Unknown mode '{m}'.", hint="Use ratchet, naive or both.")
    kills = [int(x) for x in kill_after.split(",")] if kill_after else []
    workdir = ws.home / "chaos"
    runner = ChaosRunner(domain, spec, workdir, provider=provider_of(provider) or ws.settings.provider, workers=workers)
    with console.status(f"Running {len(chosen)} tasks x {len(mode_list)} modes under '{sched.name}' in subprocesses..."):
        rep = runner.run(chosen, sched, modes=mode_list, kill_after_events=kills)  # type: ignore[arg-type]
    scripted_note(provider_of(provider) or ws.settings.provider)
    t = Table(
        "mode",
        "completed",
        "succeeded",
        "recovered",
        "duplicate irreversible",
        "unknown escalated",
        "crashes/kills/outages",
        "extra tokens",
        "extra time",
    )
    for s in rep.summaries.values():
        t.add_row(
            s.mode,
            f"{s.completion_rate * 100:.0f}%",
            f"{s.success_rate * 100:.0f}%",
            f"{s.recovery_rate * 100:.0f}% of {s.recoverable_tasks}",
            str(s.duplicate_irreversible),
            str(s.unknown_escalated),
            f"{s.crashes}/{s.kills}/{s.outages}",
            "-" if s.extra_tokens_pct is None else f"{s.extra_tokens_pct:+.0f}%",
            "-" if s.extra_wall_pct is None else f"{s.extra_wall_pct:+.0f}%",
        )
    console.print(t)
    doc = chaos_document(rep)
    paths = [
        write_report(doc, rep.to_dict(), ws.reports_dir / f"{rep.chaos_id}.{ext}", redactor=ws.redactor) for ext in ("html", "md", "json")
    ]
    if report is not None:
        paths.append(write_report(doc, rep.to_dict(), report, redactor=ws.redactor))
    console.print(f"Reports: {', '.join(str(p) for p in paths)}")
    ratchet_summary = rep.summaries.get("ratchet")
    if ratchet_summary is not None and ratchet_summary.duplicate_irreversible:
        err_console.print("[red]Ratchet mode produced duplicate irreversible effects. This is a bug; please report it.[/red]")
        raise typer.Exit(2)


# ============================================================================ improve / review / approve / reject / rollback
@app.command()
def improve(
    domain: DomainOpt = "shopdesk",
    proposer: Annotated[str, typer.Option(help="offline (deterministic, no model) or llm (uses the configured model).")] = "offline",
    repeats: Annotated[int, typer.Option("--repeats", "-k", help="Attempts per task when validating candidates.")] = 3,
    min_effect: Annotated[float, typer.Option(help="Minimum mean improvement on validation to accept.")] = 0.05,
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    proposer_provider: Annotated[
        str | None, typer.Option("--proposer-provider", help="Provider for the LLM proposer (defaults to the agent provider).")
    ] = None,
    proposer_model: Annotated[
        str | None, typer.Option("--proposer-model", help="Model for the LLM proposer (defaults to the agent model).")
    ] = None,
    max_cost: MaxCostOpt = None,
) -> None:
    """Run one improvement iteration: mine failures, propose spec changes, validate them.

    Failures are mined from the **train** split only. Each candidate is
    linted for safety, then evaluated in the replay sandbox on train and
    validation (paired bootstrap, regression set, cost check). Held-out is
    measured only for accepted candidates and never used to decide. Nothing is
    applied: review with `ratchet review`, then `ratchet approve` or `ratchet reject`.

    **Examples**

    ```
    ratchet improve
    ratchet improve -d itdesk --repeats 5
    ratchet improve --proposer llm --provider anthropic --max-cost 2
    ```
    """
    from ratchet.improve.loop import ImproveConfig, run_improvement, tool_effects
    from ratchet.improve.model_selection import proposer_override
    from ratchet.improve.proposer import LLMProposer, OfflineProposer, Proposer
    from ratchet.improve.validate import AcceptanceConfig

    ws = state.workspace()
    d = domain_of(domain)
    spec = ws.spec_for(d)
    cost_budget = CostBudget(max_cost if max_cost is not None else ws.settings.max_cost_usd)
    m = make_model(ws, d, provider, model, max_cost, budget=cost_budget)
    prop: Proposer
    if proposer == "offline":
        prop = OfflineProposer(tool_effects(d))
    elif proposer == "llm":
        agent_provider = provider_of(provider) or ws.settings.provider
        override = proposer_override(ws.settings, agent_provider, m.model, provider_of(proposer_provider), proposer_model)
        proposer_llm = make_model(ws, d, override[0], override[1], max_cost, budget=cost_budget) if override is not None else m
        if proposer_llm.name == "scripted":
            raise ConfigError(
                "The llm proposer needs a real model.", hint="Pass --provider anthropic (or openai, gemini) and set its API key."
            )
        prop = LLMProposer(proposer_llm, redactor=ws.redactor)
    else:
        raise ConfigError(f"Unknown proposer '{proposer}'.", hint="Use offline or llm.")
    runner = ws.eval_runner(d, m)
    suite = d.suite()
    missing = [t.id for t in suite.tasks if ws.recordings.get(suite.name, t.id) is None]
    if missing:
        with console.status(f"Recording {len(missing)} tasks (live run, one attempt each) for the replay sandbox..."):
            runner.run(spec, repeats=1, task_ids=missing, record=True)
    cfg = ImproveConfig(acceptance=AcceptanceConfig(repeats=repeats, min_effect=min_effect))
    with console.status(f"Improving {spec.name} v{spec.version}: evaluating, clustering failures, validating candidates..."):
        res = run_improvement(d, runner, ws.specs, ws.proposals, prop, config=cfg)
    scripted_note(m.name)
    console.print(f"Base: {spec.name} v{res.base_version}")
    print_eval(res.base_report)
    if res.clusters:
        t = Table("failure cluster", "failed attempts", "tasks", show_edge=False)
        for c in res.clusters:
            t.add_row(c.name, str(c.count), ", ".join(c.task_ids[:6]) + (" ..." if len(c.task_ids) > 6 else ""))
        console.print(t)
    _print_proposals(res.proposals)
    if res.accepted:
        console.print(
            "Review with [bold]ratchet review PROPOSAL_ID[/bold], then [bold]ratchet approve[/bold] or [bold]ratchet reject[/bold]."
        )
    else:
        console.print("No candidate passed the automatic checks.")


def _print_proposals(items: list[Any]) -> None:
    t = Table("proposal", "status", "kind", "title", "validation diff", "held-out diff", show_edge=False)
    for p in items:
        comps = p.evidence.get("comparisons", {})
        val = comps.get("validation", {}).get("diff")
        held = (p.evidence.get("held_out") or {}).get("diff")
        t.add_row(
            p.proposal_id,
            p.status,
            p.kind,
            p.title[:60],
            f"{val['mean'] * 100:+.1f} pts" if val else "-",
            f"{held['mean'] * 100:+.1f} pts" if held else "-",
        )
    console.print(t)


@app.command()
def review(
    proposal_id: Annotated[str | None, typer.Argument(help="Show this proposal in full. Omit to list proposals.")] = None,
    status: Annotated[str | None, typer.Option(help="Filter the list: proposed, auto_rejected, approved, rejected.")] = None,
    report: Annotated[Path | None, typer.Option(help="Write the proposal report here (.html, .md or .json).")] = None,
) -> None:
    """List improvement proposals, or show one with all of its evidence.

    **Examples**

    ```
    ratchet review
    ratchet review --status proposed
    ratchet review prop_123 --report prop_123.html
    ```
    """
    from ratchet.report import proposal_document, write_report

    ws = state.workspace()
    if proposal_id is None:
        _print_proposals(ws.proposals.list(status))
        return
    p = ws.proposals.get(proposal_id)
    doc = proposal_document(p)
    print_markdown(doc.to_markdown(ws.redactor))
    if report is not None:
        write_report(doc, p.__dict__ | {"changes": [c.model_dump() for c in p.changes]}, report, redactor=ws.redactor)
        console.print(f"Wrote {report}")


@app.command()
def approve(
    proposal_id: str,
    domain: DomainOpt = "shopdesk",
    by: Annotated[str | None, typer.Option(help="Who approves (default: your login name).")] = None,
    reason: Annotated[str, typer.Option(help="Why.")] = "",
    override_linter: Annotated[bool, typer.Option(help="Apply even though the policy linter found a safety weakening (recorded).")] = False,
) -> None:
    """Apply a proposal as a new spec version (human decision).

    The linter runs again against the current spec. A proposal that weakens
    safety is refused unless you pass --override-linter, which is recorded with
    your name. Tasks the change fixed join the regression set.

    **Examples**

    ```
    ratchet approve prop_123 --reason "matches the refund policy"
    ```
    """
    from ratchet.improve.loop import approve_proposal, tool_effects

    ws = state.workspace()
    d = domain_of(domain)
    spec = approve_proposal(
        proposal_id,
        proposals=ws.proposals,
        specs=ws.specs,
        effects=tool_effects(d),
        by=by or whoami(),
        reason=reason,
        override_linter=override_linter,
    )
    console.print(f"Approved. {spec.name} is now at v{spec.version}. Undo with [bold]ratchet rollback --to {spec.version - 1}[/bold].")


@app.command()
def reject(
    proposal_id: str,
    by: Annotated[str | None, typer.Option(help="Who rejects (default: your login name).")] = None,
    reason: Annotated[str, typer.Option(help="Why (kept with the proposal).")] = "",
) -> None:
    """Reject a proposal.

    **Examples**

    ```
    ratchet reject prop_123 --reason "too broad"
    ```
    """
    from ratchet.improve.loop import reject_proposal

    ws = state.workspace()
    p = reject_proposal(proposal_id, proposals=ws.proposals, by=by or whoami(), reason=reason)
    console.print(f"{p.proposal_id} rejected by {p.decided_by}.")


@app.command()
def rollback(
    to: Annotated[int, typer.Option("--to", help="Version to restore.")],
    domain: DomainOpt = "shopdesk",
    reason: Annotated[str, typer.Option(help="Why (kept in the spec history).")] = "",
) -> None:
    """Restore an earlier spec version. Rollback creates a new version; history is never rewritten.

    **Examples**

    ```
    ratchet rollback --to 1
    ratchet rollback -d itdesk --to 3 --reason "v4 escalates too often"
    ```
    """
    ws = state.workspace()
    d = domain_of(domain)
    name = ws.spec_for(d).name
    spec = ws.specs.rollback(name, to, reason or f"rollback by {whoami()}")
    console.print(f"{name} is now at v{spec.version} (content of v{to}).")


# ============================================================================ spec
@spec_app.command("show")
def spec_show(
    domain: DomainOpt = "shopdesk", version: Annotated[int | None, typer.Option(help="Version (default: current).")] = None
) -> None:
    """Print a spec version as YAML.

    **Examples**

    ```
    ratchet spec show
    ratchet spec show --version 1
    ```
    """
    ws = state.workspace()
    d = domain_of(domain)
    name = ws.spec_for(d).name
    spec = ws.specs.get(name, version) if version else ws.specs.current(name)
    console.print(spec.to_yaml(), markup=False)


@spec_app.command("history")
def spec_history(domain: DomainOpt = "shopdesk") -> None:
    """List spec versions with the action and note behind each.

    **Examples**

    ```
    ratchet spec history -d itdesk
    ```
    """
    ws = state.workspace()
    d = domain_of(domain)
    name = ws.spec_for(d).name
    t = Table("version", "action", "parent", "note", "hash", "created", show_edge=False)
    for v in ws.specs.history(name):
        t.add_row(str(v.version), v.action, str(v.parent or "-"), v.note[:60], v.content_hash[:10], v.created_at)
    console.print(t)


@spec_app.command("diff")
def spec_diff(a: int, b: int, domain: DomainOpt = "shopdesk") -> None:
    """Show the difference between two spec versions.

    **Examples**

    ```
    ratchet spec diff 1 3
    ```
    """
    ws = state.workspace()
    d = domain_of(domain)
    console.print(ws.specs.diff(ws.spec_for(d).name, a, b) or "(no differences)", markup=False)


# ============================================================================ traces / report
@traces_app.command("list")
def traces_list(limit: Annotated[int, typer.Option(help="How many traces.")] = 20) -> None:
    """List recent traces (one per run).

    **Examples**

    ```
    ratchet traces list
    ```
    """
    ws = state.workspace()
    t = Table("trace (run)", "spans", "errors", "started", "ended", show_edge=False)
    for s in ws.traces.list(limit):
        t.add_row(s.trace_id, str(s.spans), str(s.errors), s.start_ts, s.end_ts)
    console.print(t)


@traces_app.command("show")
def traces_show(trace_id: str) -> None:
    """Show the spans of one trace with their attributes (already redacted).

    **Examples**

    ```
    ratchet traces show run_6f1c2a...
    ```
    """
    ws = state.workspace()
    spans = ws.traces.get(trace_id)
    if not spans:
        raise NotFoundError(f"No trace {trace_id}.", hint="List traces with: ratchet traces list")
    t = Table("span", "kind", "started", "status", "attributes", show_edge=False)
    for s in spans:
        attrs = ", ".join(f"{k}={v}" for k, v in s.attributes.items() if k.startswith(("gen_ai.", "ratchet.status", "ratchet.effect")))
        t.add_row(s.name, s.kind, s.start_ts, s.status, attrs[:160])
    console.print(t)


@app.command()
def report(
    report_id: Annotated[str | None, typer.Argument(help="eval_..., chaos_... or prop_... ID. Omit to list saved reports.")] = None,
    out: Annotated[Path | None, typer.Option(help="Write to this file (.html, .md or .json).")] = None,
) -> None:
    """List saved reports, or export one.

    Eval and chaos reports are saved automatically under the workspace;
    proposal reports are generated from the proposal store.

    **Examples**

    ```
    ratchet report
    ratchet report eval_1a2b3c --out eval.html
    ratchet report prop_123 --out prop.md
    ```
    """
    from ratchet.report import proposal_document, write_report

    ws = state.workspace()
    if report_id is None:
        files = sorted(ws.reports_dir.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files:
            console.print(f"{f.stem}  {f}")
        if not files:
            console.print("No saved reports yet. Run `ratchet eval` or `ratchet chaos`.")
        return
    if report_id.startswith("prop_"):
        p = ws.proposals.get(report_id)
        target = out or ws.reports_dir / f"{report_id}.html"
        write_report(proposal_document(p), p.__dict__ | {"changes": [c.model_dump() for c in p.changes]}, target, redactor=ws.redactor)
        console.print(f"Wrote {target}")
        return
    suffix = (
        {".htm": "html", ".html": "html", ".md": "md", ".markdown": "md", ".json": "json"}.get(out.suffix.lower(), "html")
        if out
        else "html"
    )
    src = ws.reports_dir / f"{report_id}.{suffix}"
    if not src.exists():
        raise NotFoundError(f"No saved report {report_id} ({suffix}).", hint="List them with: ratchet report")
    if out is None:
        console.print(str(src))
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        console.print(f"Wrote {out}")


# ============================================================================ demo
@app.command()
def demo(
    part: Annotated[str, typer.Argument(help="all, crash or improve.")] = "all",
    domain: DomainOpt = "shopdesk",
    iterations: Annotated[int, typer.Option(help="Improvement iterations in the demo.")] = 3,
) -> None:
    """Run the offline story end to end (no API keys, a few minutes at most).

    1. **crash**: refund tasks run in subprocesses that are killed right after
       the payment call. Ratchet resumes with no duplicate refund; the naive
       runtime refunds twice.
    2. **improve**: record traces, mine failures, propose spec changes, validate
       them in the replay sandbox, and apply the best one per iteration. In the
       demo the approval is automatic and labelled as such; in real use a human
       approves with `ratchet approve`.

    The demo uses its own workspace (`<home>/demo`), so your real workspace is untouched.

    **Examples**

    ```
    ratchet demo
    ratchet demo crash
    ratchet demo improve -d itdesk --iterations 2
    ```
    """
    from ratchet.cli import _demo

    if part not in ("all", "crash", "improve"):
        raise ConfigError(f"Unknown demo part '{part}'.", hint="Use all, crash or improve.")
    ws = state.workspace()
    _demo.run(ws.home / "demo", domain, part, iterations, ws.settings)


# ============================================================================ entry point
def main() -> None:
    """Console-script entry point with readable errors."""
    state.debug = "--debug" in sys.argv or os.environ.get("RATCHET_DEBUG", "") not in ("", "0", "false")
    try:
        app()
    except RatchetError as exc:
        _fail(exc, f"Error: {exc.message}", exc.hint)
    except KeyboardInterrupt:
        err_console.print("Interrupted. Runs can be continued with `ratchet resume RUN_ID`.")
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001 - last-resort handler for a CLI
        _fail(exc, f"Unexpected error: {type(exc).__name__}: {exc}", "Re-run with --debug for the full traceback, and please report it.")
    finally:
        state.close()


def _fail(exc: BaseException, message: str, hint: str) -> None:
    from ratchet.observe.redact import NULL_REDACTOR

    redactor = state.workspace().redactor if state._ws is not None else NULL_REDACTOR  # pyright: ignore[reportPrivateUsage]
    if state.debug:
        err_console.print(redactor.text("".join(traceback.format_exception(exc))), markup=False)
    err_console.print(f"[red]{_escape(redactor.text(message))}[/red]")
    if hint:
        err_console.print(f"Hint: {_escape(redactor.text(hint))}")
    sys.exit(1)


def _escape(text: str) -> str:
    from rich.markup import escape

    return escape(text)


if __name__ == "__main__":
    main()
