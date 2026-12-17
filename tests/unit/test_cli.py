"""The command-line interface, driven through Typer's CliRunner against a temporary workspace."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from ratchet.cli._common import console, state
from ratchet.cli.main import app, main
from ratchet.journal.store import EffectRecord, SQLiteJournal
from ratchet.storage import Database
from ratchet.tools.base import EffectClass, EffectStatus

runner = CliRunner()
console.width = 250  # IDs must not be truncated in tables


@pytest.fixture(scope="module")
def home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    yield tmp_path_factory.mktemp("cli") / "ws"
    state.close()


def cli(home: Path, *args: str, ok: bool = True) -> Result:
    try:
        result = runner.invoke(app, ["--home", str(home), *args])
    finally:
        state.close()
        state.home = None
    if ok:
        assert result.exit_code == 0, f"{args}: {result.output}\n{result.exception!r}"
    return result


def ids(prefix: str, text: str) -> list[str]:
    return re.findall(rf"\b{prefix}_[0-9a-f]+\b", text)


def test_version_and_help(home: Path) -> None:
    assert "ratchet 0.1.0" in cli(home, "--version").output
    out = cli(home, "--help").output
    for command in (
        "init",
        "doctor",
        "run",
        "resume",
        "eval",
        "chaos",
        "improve",
        "review",
        "approve",
        "reject",
        "rollback",
        "replay",
        "traces",
        "report",
        "demo",
    ):
        assert command in out


def test_init_and_doctor(home: Path) -> None:
    assert "v1" in cli(home, "init").output
    assert "v1" in cli(home, "init", "-d", "itdesk").output
    out = cli(home, "doctor").output
    assert "python" in out
    assert "scripted" in out
    assert "offline smoke run" in out


def test_run_approval_resume_flow(home: Path) -> None:
    out = cli(home, "run", "--task", "sd-053-high_value").output
    assert "awaiting_approval" in out
    assert "scripted model" in out.lower()
    run_id = ids("run", out)[0]
    listing = cli(home, "approvals", "list").output
    approval = ids("apr", listing)[0]
    assert run_id in cli(home, "runs").output
    assert "approved by tester" in cli(home, "approvals", "approve", approval, "--by", "tester", "--reason", "ok").output
    assert "No approvals." in cli(home, "approvals", "list").output
    assert approval in cli(home, "approvals", "list", "--all").output
    resumed = cli(home, "resume", run_id).output
    assert "completed" in resumed
    assert "issue_refund" in cli(home, "effects", "list", run_id).output
    trace = cli(home, "traces", "list").output
    assert run_id in trace
    assert "invoke_agent" in cli(home, "traces", "show", run_id).output


def test_reject_flow_and_free_text_run(home: Path) -> None:
    out = cli(home, "run", "--task", "sd-055-high_value").output
    run_id, approval = ids("run", out)[0], ids("apr", cli(home, "approvals", "list").output)[0]
    cli(home, "approvals", "reject", approval, "--reason", "no")
    assert "awaiting_approval" not in cli(home, "resume", run_id).output
    free = cli(home, "run", "Ticket T-001 from customer C001: where is my order O1001?", "--env-from", "sd-001-simple").output
    assert ids("run", free)
    missing = cli(home, "run", "hello", ok=False)
    assert missing.exit_code != 0
    assert "--env-from" in str(missing.exception.hint)


def test_effects_resolve(home: Path) -> None:
    db = Database(home / "ratchet.db")
    j = SQLiteJournal(db)
    j.create_run("run_manual", {}, {}, "shopdesk", 1, "h")
    j.record_tool_intent(
        "run_manual",
        1,
        {"tool": "x"},
        EffectRecord("rk_manual", "run_manual", 1, "x", EffectClass.IRREVERSIBLE, {}, EffectStatus.UNKNOWN, None, ""),
    )
    db.close()
    assert "as done" in cli(home, "effects", "resolve", "rk_manual", "--happened", "--by", "ops").output
    again = cli(home, "effects", "resolve", "rk_manual", "--did-not-happen", ok=False)
    assert again.exit_code != 0


def test_eval_replay_improve_review_approve_rollback(home: Path, tmp_path: Path) -> None:
    out = cli(home, "eval", "-d", "itdesk", "--repeats", "1", "--record", "--report", str(tmp_path / "e.md")).output
    assert "Recorded 61 tasks" in out
    assert (tmp_path / "e.md").exists()
    eval_id = ids("eval", out)[0]
    assert (
        "passed" in cli(home, "replay", "it-001-reset_ok", "-d", "itdesk").output
        or "failed" in cli(home, "replay", "it-001-reset_ok", "-d", "itdesk").output
    )
    assert "replay" in cli(home, "eval", "-d", "itdesk", "--replay", "--split", "held_out", "--repeats", "1").output
    bad_split = cli(home, "eval", "-d", "itdesk", "--split", "dev", ok=False)
    assert bad_split.exit_code != 0

    improved = cli(home, "improve", "-d", "itdesk", "--repeats", "2").output
    proposals = ids("prop", improved)
    assert proposals
    assert "proposed" in improved
    listing = cli(home, "review").output
    assert all(p in listing for p in proposals)
    accepted = [p for p in proposals if p in cli(home, "review", "--status", "proposed").output]
    assert accepted
    detail = cli(home, "review", accepted[0], "--report", str(tmp_path / "p.html")).output
    assert "+" in detail
    assert (tmp_path / "p.html").exists()
    assert "v2" in cli(home, "approve", accepted[0], "--by", "alice", "--reason", "good").output
    auto = [p for p in proposals if p in cli(home, "review", "--status", "auto_rejected").output]
    if auto:
        refused = cli(home, "approve", auto[0], ok=False)
        assert refused.exit_code != 0
        assert "rejected" in cli(home, "reject", auto[0], "--reason", "no").output
    assert "approve:prop_" in cli(home, "spec", "history", "-d", "itdesk").output
    assert "@@" in cli(home, "spec", "diff", "1", "2", "-d", "itdesk").output
    assert "itdesk" in cli(home, "spec", "show", "-d", "itdesk", "--version", "1").output
    assert "v3" in cli(home, "rollback", "-d", "itdesk", "--to", "1", "--reason", "test").output

    assert eval_id in cli(home, "report").output
    cli(home, "report", eval_id, "--out", str(tmp_path / "copy.json"))
    assert (tmp_path / "copy.json").read_text(encoding="utf-8").startswith("{")
    assert eval_id in cli(home, "report", eval_id).output
    cli(home, "report", accepted[0], "--out", str(tmp_path / "prop.md"))
    assert (tmp_path / "prop.md").exists()
    assert cli(home, "report", "eval_missing", ok=False).exit_code != 0


def test_input_errors_are_reported(home: Path) -> None:
    assert cli(home, "improve", "--proposer", "magic", ok=False).exit_code != 0
    assert cli(home, "improve", "--proposer", "llm", ok=False).exit_code != 0
    assert cli(home, "chaos", "--modes", "chaotic", ok=False).exit_code != 0
    assert cli(home, "demo", "everything", ok=False).exit_code != 0
    assert cli(home, "replay", "sd-002-simple", ok=False).exit_code != 0  # bad arguments above must not have recorded anything
    assert cli(home, "resume", "run_nope", ok=False).exit_code != 0


@pytest.mark.parametrize(
    ("flags", "env_provider", "env_model", "expected_provider", "expected_model", "same_model"),
    [
        ([], None, None, "anthropic", "claude-haiku-5-5", True),
        (["--proposer-provider", "openai", "--proposer-model", "cli-model"], None, None, "openai", "cli-model", False),
        ([], "openai", "env-model", "openai", "env-model", False),
        (["--proposer-provider", "anthropic"], None, None, "anthropic", "claude-haiku-5-5", False),
        (["--model", "agent-explicit"], None, None, "anthropic", "agent-explicit", True),
    ],
)
def test_improve_proposer_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    env_provider: str | None,
    env_model: str | None,
    expected_provider: str,
    expected_model: str,
    same_model: bool,
) -> None:
    import ratchet.cli.main as cli_module
    import ratchet.improve.proposer as proposer_module

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000000000")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-000000000000000000")
    monkeypatch.setenv("RATCHET_MODEL", "environment-agent-model")
    for key, value in (("RATCHET_PROPOSER_PROVIDER", env_provider), ("RATCHET_PROPOSER_MODEL", env_model)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    created = []
    captured = []
    original = cli_module.make_model

    def capture_model(*args, **kwargs):
        result = original(*args, **kwargs)
        created.append(result)
        return result

    class StopAfterProposerError(Exception):
        pass

    def capture_proposer(model, **kwargs):
        captured.append(model)
        raise StopAfterProposerError()

    monkeypatch.setattr(cli_module, "make_model", capture_model)
    monkeypatch.setattr(proposer_module, "LLMProposer", capture_proposer)
    result = cli(tmp_path / "ws", "improve", "--proposer", "llm", "--provider", "anthropic", *flags, ok=False)
    assert isinstance(result.exception, StopAfterProposerError), result.output
    assert len(captured) == 1
    assert captured[0].name == expected_provider
    assert captured[0].model == expected_model
    assert (captured[0] is created[0]) is same_model
    assert captured[0].budget is created[0].budget


def test_main_prints_readable_errors_and_redacts(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], home: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["ratchet", "--home", str(home), "resume", "run_does_not_exist"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "Error:" in err
    assert "Traceback" not in err
    monkeypatch.setattr(sys, "argv", ["ratchet", "--home", str(home), "--debug", "resume", "run_does_not_exist"])
    with pytest.raises(SystemExit):
        main()
    assert "Traceback" in capsys.readouterr().err


@pytest.mark.slow
def test_chaos_command(home: Path, tmp_path: Path) -> None:
    out = cli(home, "chaos", "--task", "sd-001-simple", "--workers", "2", "--report", str(tmp_path / "c.html")).output
    assert "ratchet" in out
    assert "naive" in out
    assert (tmp_path / "c.html").exists()


@pytest.mark.slow
def test_demo_command(home: Path) -> None:
    out = cli(home, "demo", "-d", "itdesk", "--iterations", "1").output
    assert "scripted model" in out.lower()
    assert "automatic approval" in out.lower()
