"""Typed exceptions for the FAIR-LLM framework.

Consumers catch these to route recovery distinctly. The framework raises
them instead of returning magic strings or untyped error messages, so
caller retry / fallback / escalation logic can respond appropriately to
the kind of failure that occurred.

Hierarchy:

    FairlibError
        AdapterError        — LLM adapter / provider failure
        ToolInvocationError — tool executor raised during tool.use()
        MaxStepsExceeded    — agent reached max_steps without a FinalAnswer

PlannerParseError lives in fairlib.core.interfaces.planner for backward
compatibility (it subclasses ValueError, which pre-dates this module) but
is re-exported here so all framework errors can be imported from one place.
"""

from typing import List, Optional

from fairlib.core.interfaces.planner import PlannerParseError

__all__ = [
    "FairlibError",
    "AdapterError",
    "ToolInvocationError",
    "MaxStepsExceeded",
    "PlannerParseError",
]


class FairlibError(Exception):
    """Base class for all framework-raised errors.

    Catch this to handle any fairlib-raised failure uniformly.
    """


class AdapterError(FairlibError):
    """Raised when an LLM adapter fails in a way the caller should know about.

    Examples: authentication failure, API timeout, quota exhaustion,
    structured-output retries exhausted, malformed provider response.

    Attributes:
        raw_output: The unparsed response text from the provider, if any,
            so callers can log or display it for debugging.
        provider: Short name of the adapter that raised (e.g. "openai",
            "anthropic", "huggingface"), for routing / observability.
    """

    def __init__(
        self,
        message: str,
        *,
        raw_output: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.provider = provider


class ToolInvocationError(FairlibError):
    """Raised when a tool's use() or ause() method fails.

    The agent catches this so tool failures can surface as a typed
    observation rather than a silently stringified "Error: ..." message.

    Attributes:
        tool_name: Which tool raised, so the agent can include it in the
            observation it hands back to the planner.
        raw_output: The original exception text or partial output, for
            debugging.
    """

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        raw_output: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.raw_output = raw_output


class MaxStepsExceeded(FairlibError):
    """Raised (or signalled) when the agent loop hits max_steps without
    arriving at a FinalAnswer.

    Attributes:
        max_steps: The configured limit that was reached.
        partial_history: The message list accumulated up to the point the
            limit was hit, so callers can inspect or resume.
    """

    def __init__(
        self,
        max_steps: int,
        *,
        partial_history: Optional[List] = None,
    ) -> None:
        super().__init__(
            f"Agent stopped after reaching max_steps={max_steps} without "
            f"producing a FinalAnswer."
        )
        self.max_steps = max_steps
        self.partial_history = partial_history
