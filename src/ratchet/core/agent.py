"""The agent runtime: a journaled, crash-safe, policy-checked tool-use loop.

The loop is:

1. build the context (system prompt from the spec, compacted conversation);
2. call the model (journaled: intent, then result);
3. validate each tool call, check policy, and execute it (journaled, with an
   effect-ledger entry and idempotency key for side effects);
4. feed results back and repeat until the model answers without tool calls,
   a budget is exhausted, a human approval is needed, or the run escalates.

**Resume.** :meth:`Agent.resume` re-runs the loop from the start. Every step that
already has a recorded result is answered from the journal, so completed
model calls and tool calls are never repeated. A step that has an intent but
no result was interrupted mid-flight; it is reconciled according to the tool's
effect class (see :meth:`Agent._reconcile`). An irreversible effect is never
blindly re-run.

The runtime is synchronous by design (simpler to reason about for crash
safety). Run several agents in threads or processes for concurrency.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ratchet._util import canonical_json, new_id, seeded_random, sha256_hex
from ratchet.core.context import compact
from ratchet.errors import (
    MalformedOutputError,
    ModelError,
    NonDeterminismError,
    RatchetError,
    RateLimitError,
    ReplayDivergedError,
    ReplaySafetyError,
    ToolArgumentError,
    ToolExecutionError,
)
from ratchet.journal.store import DEFAULT_LEASE_TTL_S, ApprovalStatus, EffectRecord, JournalStore, RunStatus, default_lease_owner
from ratchet.models.base import Message, ModelProvider, ModelRequest, ModelResponse, ToolCall, ToolResult, ToolSpec
from ratchet.observe.redact import Redactor
from ratchet.observe.tracer import Tracer
from ratchet.policy.engine import Decision, PolicyEngine, PriorCall
from ratchet.spec.model import HarnessSpec
from ratchet.tools.base import EffectClass, EffectStatus, StatusCheckResult, Tool, ToolContext, idempotency_key
from ratchet.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from ratchet.chaos.faults import FaultInjector

ESCALATE_TOOL = "escalate_to_human"
"""Name of the built-in escalation tool."""


class _EscalateArgs(BaseModel):
    reason: str


def escalation_tool() -> Tool:
    """The built-in tool the model calls to hand a conversation to a human."""
    return Tool(
        name=ESCALATE_TOOL,
        description="Hand this conversation to a human agent. Use it when you cannot resolve the request safely within the rules.",
        handler=lambda args, ctx: {"escalated": True, "reason": args["reason"]},
        effect=EffectClass.IDEMPOTENT_WRITE,
        args_model=_EscalateArgs,
        # It only returns a marker and touches no external system, so it is safe inside the replay sandbox.
        sandboxed=True,
    )


@dataclass
class ToolCallRecord:
    """What happened for one tool call."""

    step: int
    call_id: str
    name: str
    args: dict[str, Any]
    result: Any = None
    error: str = ""
    effect: str = ""
    idempotency_key: str | None = None
    policy: str = "allow"
    reconciled: bool = False

    @property
    def ok(self) -> bool:
        """True if the call succeeded."""
        return not self.error


@dataclass
class RunResult:
    """The outcome of a run (also returned for a resumed run)."""

    run_id: str
    status: RunStatus
    reason: str = ""
    final_text: str = ""
    steps: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    tool_calls: list[ToolCallRecord] = field(default_factory=list[ToolCallRecord])
    policy_denials: int = 0
    pending_approval: str | None = None
    resumed: bool = False

    @property
    def tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    def called(self, tool: str) -> list[ToolCallRecord]:
        """All successful calls to ``tool``."""
        return [c for c in self.tool_calls if c.name == tool and c.ok]


@dataclass
class _Outcome:
    result: ToolResult | None = None
    pause: str | None = None
    terminal: tuple[RunStatus, str] | None = None


class _Finish(Exception):  # noqa: N818 - internal control flow
    def __init__(self, status: RunStatus, reason: str, final_text: str = "") -> None:
        super().__init__(reason)
        self.status, self.reason, self.final_text = status, reason, final_text


class Agent:
    """A journaled agent.

    Args:
        spec: The harness spec (instructions, rules, policy, budgets...).
        model: Any :class:`~ratchet.models.ModelProvider`.
        tools: The tools the agent may call (the escalation tool is added automatically).
        journal: Durable journal. Use :class:`~ratchet.journal.SQLiteJournal`.
        tracer: Optional tracer; spans go to the local trace store.
        env: Domain object passed to tools as ``ctx.env``.
        faults: Optional fault injector (chaos testing).
        sleep: Injected for tests (retry backoff).
        redactor: Removes secrets and sensitive fields (``password``,
            ``temporary_password``, ``api_key``...) from tool results *before*
            they reach the model, the journal or traces. Defaults to the tracer's.
        lease_ttl_s: Length of the run lease taken by every execution (``run``
            and ``resume``). Each journal write renews it, so it must exceed the
            longest stretch without one: a model call, or a tool call with its
            retries. While it is live, a second worker cannot execute the run.
        lease_owner: Name recorded on the lease. Defaults to ``host:pid``, which
            lets a resume on the same host take over at once from a process that died.

    Example:
        ```python
        agent = Agent(spec=spec, model=model, tools=[lookup_order, issue_refund],
                      journal=SQLiteJournal(".ratchet/ratchet.db"))
        result = agent.run("Please refund order O1001")
        # ... process crashes ...
        result = agent.resume(result.run_id)
        ```

    """

    def __init__(
        self,
        *,
        spec: HarnessSpec,
        model: ModelProvider,
        tools: ToolRegistry | Iterable[Tool],
        journal: JournalStore,
        tracer: Tracer | None = None,
        env: Any = None,
        faults: FaultInjector | None = None,
        sleep: Callable[[float], None] = time.sleep,
        redactor: Redactor | None = None,
        lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
        lease_owner: str | None = None,
    ) -> None:
        self.spec = spec
        self.model = model
        self.tools = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
        if ESCALATE_TOOL not in self.tools:
            self.tools.add(escalation_tool())
        self.journal = journal
        self.tracer = tracer or Tracer()
        self.redactor = redactor or self.tracer.redactor
        self.env = env
        self.faults = faults
        self._sleep = sleep
        self.policy = PolicyEngine(spec.policy, always_allowed=[ESCALATE_TOOL])
        self.lease_ttl_s = lease_ttl_s
        self.lease_owner = lease_owner or default_lease_owner()
        self._lease: str | None = None
        self._busy = threading.Lock()

    # ------------------------------------------------------------------ public
    def run(self, task: str, *, metadata: dict[str, Any] | None = None, run_id: str | None = None) -> RunResult:
        """Start a new run for ``task`` and execute it until it stops."""
        run_id = self.start(task, metadata=metadata, run_id=run_id)
        return self._execute(run_id, resumed=False)

    def start(self, task: str, *, metadata: dict[str, Any] | None = None, run_id: str | None = None) -> str:
        """Create a run in the journal without executing it. Returns the run ID.

        The task text and metadata are redacted before they are stored. The model
        reads the task back from the journal, so it sees the same redacted text
        on the first run and on every resume.
        """
        run_id = run_id or new_id("run")
        self.journal.create_run(
            run_id,
            {"text": self.redactor.text(task)},
            self.redactor.data(metadata or {}),
            self.spec.name,
            self.spec.version,
            self.spec.content_hash(),
        )
        return run_id

    def resume(self, run_id: str, *, steal_lease: bool = False) -> RunResult:
        """Continue a run after a crash, an approval decision, or a failure.

        Completed steps are answered from the journal. Resuming a finished run is
        harmless: it reproduces the same result without calling anything.

        Args:
            run_id: The run to continue.
            steal_lease: Take the run over even though another worker's lease is
                still live (for a worker that is hung). That worker's later
                writes are refused; a call it already has in flight is not undone.

        Raises:
            NonDeterminismError: If the spec differs from the one the run started with.
            LeaseHeldError: If another worker holds a live lease on the run.

        """
        rec = self.journal.get_run(run_id)
        if rec.spec_hash != self.spec.content_hash():
            raise NonDeterminismError(
                f"Run {run_id} started with spec {rec.spec_name} v{rec.spec_version}, which differs from the spec now loaded.",
                hint=f"Resume with the spec version the run started with: v{rec.spec_version}.",
            )
        return self._execute(run_id, resumed=True, steal_lease=steal_lease)

    # ------------------------------------------------------------------ loop
    def _execute(self, run_id: str, resumed: bool, steal_lease: bool = False) -> RunResult:
        # Reserve the agent before acquiring: a second thread that got in while the
        # lease is being acquired would share ``_lease``, and whichever run finished
        # first would clear it, leaving the other run's writes unfenced.
        if not self._busy.acquire(blocking=False):
            raise RatchetError("This Agent is already executing a run; use one Agent per concurrent run.")
        try:
            lease = self.journal.acquire_lease(run_id, self.lease_owner, self.lease_ttl_s, steal=steal_lease)
            self._lease = lease
            try:
                return self._execute_leased(run_id, resumed)
            finally:
                self._lease = None
                self.journal.release_lease(run_id, lease)
        finally:
            self._busy.release()

    def _execute_leased(self, run_id: str, resumed: bool) -> RunResult:
        rec = self.journal.get_run(run_id)
        meta = rec.meta
        fault_key = f"{meta.get('task_id', run_id)}|{meta.get('attempt', 0)}"
        result = RunResult(run_id=run_id, status=RunStatus.RUNNING, resumed=resumed)
        history: list[PriorCall] = []
        messages = [Message(role="user", text=str(rec.input.get("text", "")))]
        started = time.monotonic()
        budgets = self.spec.budgets
        invalid_calls = 0
        attrs = {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": self.spec.name, "ratchet.spec.version": self.spec.version}
        with self.tracer.span(f"invoke_agent {self.spec.name}", run_id, attributes=attrs) as run_span:
            if resumed:
                self.journal.append(run_id, -1, "resumed", {"previous_status": rec.status.value}, lease=self._lease)
                self.tracer.event("ratchet.resume", run_id, {"ratchet.previous_status": rec.status.value})
            self.journal.set_status(run_id, RunStatus.RUNNING, lease=self._lease)
            step = 0
            try:
                while True:
                    self._check_budgets(result, started)
                    messages = compact(messages, self.spec.context)
                    request = ModelRequest(
                        model=self.model.model,
                        system=self.spec.render_system(),
                        messages=messages,
                        tools=self._tool_specs(),
                        metadata=meta,
                    )
                    response = self._model_step(run_id, step, request, fault_key)
                    result.model_calls += 1
                    result.input_tokens += response.usage.input_tokens
                    result.output_tokens += response.usage.output_tokens
                    result.cost_usd += response.cost_usd
                    result.latency_s += response.latency_s
                    step += 1
                    messages.append(Message(role="assistant", text=response.text, tool_calls=response.tool_calls))
                    if not response.tool_calls:
                        raise _Finish(RunStatus.COMPLETED, "completed", response.text)
                    tool_results: list[ToolResult] = []
                    for call in response.tool_calls:
                        outcome, record = self._tool_step(run_id, step, call, history, fault_key)
                        step += 1
                        if record is not None:
                            result.tool_calls.append(record)
                            if record.policy == Decision.DENY.value:
                                result.policy_denials += 1
                            if record.error.startswith("Invalid arguments"):
                                invalid_calls += 1
                                if invalid_calls > budgets.max_invalid_tool_calls:
                                    raise _Finish(RunStatus.FAILED, "too_many_invalid_tool_calls")
                        if outcome.pause is not None:
                            result.pending_approval = outcome.pause
                            raise _Finish(RunStatus.AWAITING_APPROVAL, f"awaiting approval {outcome.pause}")
                        if outcome.terminal is not None:
                            raise _Finish(*outcome.terminal)
                        assert outcome.result is not None
                        tool_results.append(outcome.result)
                        if call.name == ESCALATE_TOOL and record is not None and record.ok:
                            raise _Finish(RunStatus.ESCALATED, f"escalated: {call.arguments.get('reason', '')}")
                    messages.append(Message(role="user", tool_results=tool_results))
            except _Finish as fin:
                result.status, result.reason, result.final_text = fin.status, fin.reason, fin.final_text
            except ModelError as exc:
                result.status, result.reason = RunStatus.FAILED, f"model_error: {exc}"
            except ReplayDivergedError as exc:
                result.status, result.reason = RunStatus.DIVERGED, f"diverged: {exc}"
            result.steps = step
            result.reason, result.final_text = self.redactor.text(result.reason), self.redactor.text(result.final_text)
            self.journal.set_status(run_id, result.status, result.reason, result.final_text, lease=self._lease)
            self.journal.append(run_id, -1, "run_finished", {"status": result.status.value, "reason": result.reason}, lease=self._lease)
            run_span.set_many(
                {
                    "ratchet.status": result.status.value,
                    "ratchet.reason": result.reason,
                    "gen_ai.usage.input_tokens": result.input_tokens,
                    "gen_ai.usage.output_tokens": result.output_tokens,
                    "ratchet.cost_usd": round(result.cost_usd, 6),
                }
            )
        return result

    def _check_budgets(self, result: RunResult, started: float) -> None:
        b = self.spec.budgets
        if result.model_calls >= b.max_steps:
            raise _Finish(RunStatus.BUDGET_EXCEEDED, "max_steps")
        if result.tokens >= b.max_tokens:
            raise _Finish(RunStatus.BUDGET_EXCEEDED, "max_tokens")
        if result.cost_usd > b.max_cost_usd:
            raise _Finish(RunStatus.BUDGET_EXCEEDED, "max_cost_usd")
        if time.monotonic() - started > b.timeout_s:
            raise _Finish(RunStatus.BUDGET_EXCEEDED, "timeout")

    def _tool_specs(self) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for t in self.tools:
            if t.name != ESCALATE_TOOL and t.name not in self.spec.policy.allowed_tools:
                continue
            desc = self.spec.tool_descriptions.get(t.name, t.description)
            specs.append(ToolSpec(name=t.name, description=desc, parameters=t.parameters))
        return specs

    # ------------------------------------------------------------------ model step
    def _model_step(self, run_id: str, step: int, request: ModelRequest, fault_key: str) -> ModelResponse:
        fingerprint = sha256_hex(canonical_json(request.model_dump(mode="json")))
        intent = self.journal.get_event(run_id, step, "model_intent")
        if intent is not None and intent.payload.get("fingerprint") != fingerprint:
            raise NonDeterminismError(
                f"Run {run_id} step {step}: the model request differs from the journal.",
                hint="Code, tools or spec changed since the run started; start a new run instead of resuming.",
            )
        done = self.journal.get_event(run_id, step, "model_result")
        if done is not None:
            return ModelResponse.model_validate(done.payload["response"])
        if intent is None:
            self.journal.append(run_id, step, "model_intent", {"fingerprint": fingerprint, "model": request.model}, lease=self._lease)
        if self.faults is not None:
            self.faults.on_model(run_id, step, fault_key)
        name = f"chat {request.model}"
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": self.model.name,
            "gen_ai.request.model": request.model,
            "ratchet.step": step,
        }
        with self.tracer.span(name, run_id, kind="client", attributes=attrs) as span:
            response = self.model.complete(request)
            span.set_many(
                {
                    "gen_ai.response.model": response.model,
                    "gen_ai.usage.input_tokens": response.usage.input_tokens,
                    "gen_ai.usage.output_tokens": response.usage.output_tokens,
                    "gen_ai.response.finish_reasons": [response.stop_reason],
                    "ratchet.cost_usd": round(response.cost_usd, 6),
                    "ratchet.latency_s": response.latency_s,
                    "ratchet.tool_calls": [c.name for c in response.tool_calls],
                }
            )
        self.journal.append(run_id, step, "model_result", {"response": response.model_dump(mode="json")}, lease=self._lease)
        return response

    # ------------------------------------------------------------------ tool step
    def _tool_step(
        self, run_id: str, step: int, call: ToolCall, history: list[PriorCall], fault_key: str
    ) -> tuple[_Outcome, ToolCallRecord | None]:
        done = self.journal.get_event(run_id, step, "tool_result")
        if done is not None:
            record = _record_from_payload(step, done.payload)
            history.append(PriorCall(record.name, record.ok))
            return _Outcome(result=_to_result(call, record)), record

        if call.name not in self.tools:
            record = ToolCallRecord(step, call.id, call.name, call.arguments, error=f"Unknown tool '{call.name}'.")
            return self._finish_tool(run_id, step, call, record, None, None, history), record
        tool = self.tools.get(call.name)
        try:
            args = tool.validate(call.arguments)
        except ToolArgumentError as exc:
            record = ToolCallRecord(step, call.id, call.name, call.arguments, error=exc.message, effect=tool.effect.value)
            return self._finish_tool(run_id, step, call, record, None, None, history), record

        decision = self.policy.check(tool.name, args, history)
        self.journal.append(
            run_id, step, "policy", {"tool": tool.name, "decision": decision.decision.value, "reason": decision.reason}, lease=self._lease
        )
        if decision.decision is not Decision.ALLOW:
            self.tracer.event(
                "ratchet.policy",
                run_id,
                {"gen_ai.tool.name": tool.name, "ratchet.decision": decision.decision.value, "ratchet.reason": decision.reason},
            )
        if decision.decision is Decision.DENY:
            record = ToolCallRecord(
                step, call.id, tool.name, args, error=f"Denied by policy: {decision.reason}", effect=tool.effect.value, policy="deny"
            )
            return self._finish_tool(run_id, step, call, record, None, None, history), record
        if decision.decision is Decision.REQUIRE_APPROVAL:
            approval = self.journal.get_approval_for_step(run_id, step)
            if approval is None:
                approval = self.journal.request_approval(new_id("apr"), run_id, step, tool.name, args, decision.reason, lease=self._lease)
                self.tracer.event(
                    "ratchet.approval_requested", run_id, {"ratchet.approval_id": approval.approval_id, "gen_ai.tool.name": tool.name}
                )
            if approval.status is ApprovalStatus.PENDING:
                return _Outcome(pause=approval.approval_id), None
            if approval.status is ApprovalStatus.REJECTED:
                record = ToolCallRecord(
                    step,
                    call.id,
                    tool.name,
                    args,
                    error=f"Rejected by human reviewer: {approval.decision_reason or 'no reason given'}",
                    effect=tool.effect.value,
                    policy="rejected",
                )
                return self._finish_tool(run_id, step, call, record, None, None, history), record

        key = idempotency_key(run_id, step, tool, args) if tool.effect.has_side_effects else None
        ctx = ToolContext(run_id=run_id, step=step, idempotency_key=key, env=self.env)
        record = ToolCallRecord(
            step, call.id, tool.name, args, effect=tool.effect.value, idempotency_key=key, policy=decision.decision.value
        )
        status: EffectStatus | None = EffectStatus.CONFIRMED if key else None

        intent = self.journal.get_event(run_id, step, "tool_intent")
        if intent is not None:
            reconciled = self._reconcile(run_id, step, tool, ctx, record)
            if reconciled == "escalate":
                return _Outcome(terminal=(RunStatus.ESCALATED, f"unknown_effect: {tool.name} {key}")), record
            if reconciled == "confirmed":
                return self._finish_tool(run_id, step, call, record, key, status, history, fault_key, tool), record
        else:
            self._fault(run_id, step, tool.name, "before_intent", fault_key)
            effect = None
            if key is not None:
                effect = EffectRecord(key, run_id, step, tool.name, tool.effect, args, EffectStatus.PENDING, None, "")
            inserted = self.journal.record_tool_intent(
                run_id, step, {"call_id": call.id, "tool": tool.name, "args": args, "key": key}, effect, lease=self._lease
            )
            self._fault(run_id, step, tool.name, "after_intent", fault_key)
            if not inserted:
                # Another process wrote this intent between our check and our write (a concurrent resume).
                # Treat the step as interrupted: reconcile instead of executing a second time.
                reconciled = self._reconcile(run_id, step, tool, ctx, record)
                if reconciled == "escalate":
                    return _Outcome(terminal=(RunStatus.ESCALATED, f"unknown_effect: {tool.name} {key}")), record
                if reconciled == "confirmed":
                    return self._finish_tool(run_id, step, call, record, key, status, history, fault_key, tool), record

        outcome = self._execute_with_retries(run_id, step, tool, args, ctx, record, fault_key)
        if outcome == "escalate":
            return _Outcome(terminal=(RunStatus.ESCALATED, f"unknown_effect: {tool.name} {key}")), record
        if outcome == "unknown":
            status = EffectStatus.UNKNOWN
        elif record.error:
            status = EffectStatus.FAILED if key else None
        return self._finish_tool(run_id, step, call, record, key, status, history, fault_key, tool), record

    def _reconcile(self, run_id: str, step: int, tool: Tool, ctx: ToolContext, record: ToolCallRecord) -> str:
        """Decide what to do with a step that started but never recorded a result.

        Returns ``"confirmed"`` (the effect is known to have happened and
        ``record`` holds its result), ``"execute"`` (safe to run the tool), or
        ``"escalate"`` (an irreversible effect is in an unknown state and cannot
        be checked, so a human must decide).
        """
        self.journal.append(
            run_id, step, "reconcile", {"tool": tool.name, "effect": tool.effect.value, "key": ctx.idempotency_key}, lease=self._lease
        )
        self.tracer.event("ratchet.reconcile", run_id, {"gen_ai.tool.name": tool.name, "ratchet.effect_class": tool.effect.value})
        if tool.effect is not EffectClass.IRREVERSIBLE:
            return "execute"
        assert ctx.idempotency_key is not None
        existing = self.journal.get_effect(ctx.idempotency_key)
        if existing is not None and existing.status is EffectStatus.CONFIRMED:
            # A human (or an earlier reconciliation) confirmed the effect happened.
            record.result = existing.result
            record.reconciled = True
            return "confirmed"
        if existing is not None and existing.status is EffectStatus.FAILED and existing.error.startswith("resolved:"):
            # A human confirmed the effect did NOT happen, so running it is safe. Mark it pending again first:
            # if this re-run is interrupted too, the next resume must check or escalate, never re-run blindly.
            self.journal.set_effect_status(
                ctx.idempotency_key, EffectStatus.PENDING, f"re-executing after human resolution ({existing.error})", lease=self._lease
            )
            return "execute"
        self.journal.set_effect_status(
            ctx.idempotency_key, EffectStatus.UNKNOWN, "interrupted before result was recorded", lease=self._lease
        )
        return self._check_status(tool, ctx, record)

    def _check_status(self, tool: Tool, ctx: ToolContext, record: ToolCallRecord) -> str:
        if tool.status_check is None or ctx.idempotency_key is None:
            return "escalate"
        found: StatusCheckResult = tool.status_check(ctx.idempotency_key, ctx)
        if found.found:
            record.result = _jsonable(found.result)
            record.reconciled = True
            return "confirmed"
        return "execute"

    def _execute_with_retries(
        self, run_id: str, step: int, tool: Tool, args: dict[str, Any], ctx: ToolContext, record: ToolCallRecord, fault_key: str
    ) -> str:
        """Run the tool with the spec's retry policy.

        Returns ``"ok"`` (``record`` holds a result or a definite error),
        ``"unknown"`` (an idempotent write's outcome is unknown after all
        retries) or ``"escalate"`` (an irreversible effect is in an unknown state
        and has no status check).
        """
        attempts = self.spec.retry.max_attempts
        rng = seeded_random(run_id, step)
        for attempt in range(1, attempts + 1):
            last = attempt == attempts
            try:
                self._fault(run_id, step, tool.name, "before_call", fault_key)
                attrs = {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": tool.name,
                    "gen_ai.tool.call.id": record.call_id,
                    "ratchet.effect_class": tool.effect.value,
                    "ratchet.idempotency_key": ctx.idempotency_key or "",
                    "ratchet.tool.args": canonical_json(args),
                    "ratchet.attempt": attempt,
                    "ratchet.step": step,
                }
                with self.tracer.span(f"execute_tool {tool.name}", run_id, attributes=attrs):
                    raw = tool.invoke(args, ctx)
                    self._fault(run_id, step, tool.name, "after_call", fault_key)
                record.result = _jsonable(raw)
                record.error = ""
                return "ok"
            except (ReplayDivergedError, ReplaySafetyError):
                raise
            except RateLimitError as exc:
                record.error = f"Rate limited: {exc.message}"
            except ToolExecutionError as exc:
                record.error = exc.message
                if not exc.retryable:
                    return "ok"
            except Exception as exc:  # noqa: BLE001 - ambiguous failures are classified by effect class below
                record.error = f"{type(exc).__name__}: {exc}"
                if tool.effect is EffectClass.IRREVERSIBLE:
                    assert ctx.idempotency_key is not None
                    self.journal.set_effect_status(ctx.idempotency_key, EffectStatus.UNKNOWN, record.error, lease=self._lease)
                    verdict = self._check_status(tool, ctx, record)
                    if verdict == "confirmed":
                        record.error = ""
                        return "ok"
                    if verdict == "escalate":
                        return "escalate"
                elif tool.effect is EffectClass.IDEMPOTENT_WRITE and last:
                    if isinstance(exc, MalformedOutputError):
                        record.error = f"Malformed output from '{tool.name}'"
                    return "unknown"
                if isinstance(exc, MalformedOutputError) and last:
                    record.error = f"Malformed output from '{tool.name}'"
            if last:
                return "ok"
            base = self.spec.retry.backoff_base_s * (2 ** (attempt - 1))
            self._sleep(min(self.spec.retry.backoff_max_s, rng.uniform(0, base)))
        return "ok"

    def _finish_tool(
        self,
        run_id: str,
        step: int,
        call: ToolCall,
        record: ToolCallRecord,
        key: str | None,
        status: EffectStatus | None,
        history: list[PriorCall],
        fault_key: str = "",
        tool: Tool | None = None,
    ) -> _Outcome:
        if record.result is not None:
            record.result = self.redactor.data(record.result)
        if record.error:
            record.error = self.redactor.text(record.error)
        payload = {
            "call_id": record.call_id,
            "name": record.name,
            "args": record.args,
            "result": record.result,
            "error": record.error,
            "effect": record.effect,
            "key": key,
            "policy": record.policy,
            "reconciled": record.reconciled,
        }
        self.journal.record_tool_result(run_id, step, payload, key, status, lease=self._lease)
        history.append(PriorCall(record.name, record.ok))
        if tool is not None:
            self._fault(run_id, step, tool.name, "after_result", fault_key)
        return _Outcome(result=_to_result(call, record))

    def _fault(self, run_id: str, step: int, tool: str, phase: Any, fault_key: str) -> None:
        if self.faults is not None:
            effect = self.tools.get(tool).effect.value if tool in self.tools else None
            self.faults.on_tool(run_id, step, tool, phase, fault_key, effect)


def _jsonable(value: Any) -> Any:
    try:
        return json.loads(canonical_json(value))
    except (TypeError, ValueError) as exc:
        raise RatchetError(f"Tool returned a value that is not JSON-serialisable: {exc}") from exc


def _record_from_payload(step: int, p: dict[str, Any]) -> ToolCallRecord:
    return ToolCallRecord(
        step=step,
        call_id=p["call_id"],
        name=p["name"],
        args=p["args"],
        result=p.get("result"),
        error=p.get("error", ""),
        effect=p.get("effect", ""),
        idempotency_key=p.get("key"),
        policy=p.get("policy", "allow"),
        reconciled=p.get("reconciled", False),
    )


def _to_result(call: ToolCall, record: ToolCallRecord) -> ToolResult:
    if record.error:
        return ToolResult(call_id=call.id, name=call.name, content=record.error, is_error=True)
    return ToolResult(call_id=call.id, name=call.name, content=canonical_json(record.result))
