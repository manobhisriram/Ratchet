"""Exception types used across Ratchet.

Every error a user can hit carries a short ``hint`` with a suggested fix, so the
CLI can print something actionable instead of a stack trace.
"""

from __future__ import annotations


class RatchetError(Exception):
    """Base class for all Ratchet errors.

    Args:
        message: What went wrong.
        hint: A short suggestion for how to fix it.

    """

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return self.message


class ConfigError(RatchetError):
    """A configuration file, spec or setting is invalid or missing."""


class SpecValidationError(ConfigError):
    """A harness spec failed schema validation."""


class ToolArgumentError(RatchetError):
    """A tool was called with arguments that do not match its schema."""


class ToolExecutionError(RatchetError):
    """A tool failed in a way that is definitely final (the effect did not happen).

    Args:
        message: Description of the failure.
        retryable: Whether retrying the same call may succeed.

    """

    def __init__(self, message: str, hint: str = "", *, retryable: bool = False) -> None:
        super().__init__(message, hint)
        self.retryable = retryable


class ToolTimeoutError(RatchetError):
    """A tool call timed out. The effect may or may not have happened."""


class RateLimitError(RatchetError):
    """A provider or tool reported a rate limit. Safe to retry after a delay.

    Args:
        retry_after_s: Suggested wait before retrying, if known.

    """

    def __init__(self, message: str, hint: str = "", *, retry_after_s: float | None = None) -> None:
        super().__init__(message, hint)
        self.retry_after_s = retry_after_s


class TransientError(RatchetError):
    """A temporary failure (for example an HTTP 5xx) that is safe to retry for reads."""


class MalformedOutputError(RatchetError):
    """A tool or model returned output that could not be parsed."""


class ModelError(RatchetError):
    """A model provider call failed after retries."""


class ProviderNotInstalledError(ConfigError):
    """An optional provider SDK is not installed."""


class NonDeterminismError(RatchetError):
    """On resume, the agent produced a request that differs from the journal.

    This means the code, spec or tools changed between the crash and the resume,
    so recorded results can no longer be trusted for this run.
    """


class ReplaySafetyError(RatchetError):
    """Something tried to execute a real tool while a replay sandbox was active."""


class ReplayDivergedError(RatchetError):
    """A replayed agent made a tool call that has no recording and no simulator."""


class PolicyViolationError(RatchetError):
    """A harness change weakens a safety rule and no human override was given."""


class LeaseHeldError(RatchetError):
    """Another worker holds a live lease on the run, so this one must not execute it."""


class LeaseLostError(RatchetError):
    """Another worker took over this worker's lease on a run; this one must stop writing."""


class NotFoundError(RatchetError):
    """A run, proposal, trace or spec version does not exist."""


class CostCapExceededError(RatchetError):
    """The configured spending cap for real model calls was reached."""
