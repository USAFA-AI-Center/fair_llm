# <REVIEWED_APPROVED>
"""Post-action verification interface for the agent ReAct loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from fairlib.core.interfaces.tools import ToolOutput

ActionVerifier = Callable[["VerificationContext"], Awaitable["VerificationResult"]]
"""An async callable from VerificationContext to VerificationResult.

The agent awaits it once for each successful tool outcome, before the
observation is committed to memory. A verifier that raises, or returns
anything other than a VerificationResult with str feedback, becomes an
ActionVerificationError; a FairlibError it raises propagates as raised.
"""


@dataclass(frozen=True)
class VerificationContext:
    """Inputs for verifying one tool outcome before it is committed to memory.

    output is a copy of the ToolOutput the tool returned, an instance of its
    output_schema, whole even when the observation was cut to the
    executor's cap. observation is the text the model reads, after any
    post-tool hook rewrote it. A verifier that checks the tool's result
    reads output and never parses the observation.
    """

    step: int
    tool_name: str
    tool_input: Any
    observation: str
    output: ToolOutput
    call_id: Optional[str] = None


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a post-action verification check."""

    passed: bool
    feedback: str = ""

    @classmethod
    def approve(cls) -> "VerificationResult":
        """Return a passing result with no feedback."""
        return cls(passed=True, feedback="")

    @classmethod
    def reject(cls, feedback: str = "") -> "VerificationResult":
        """Return a failing result carrying feedback for the model."""
        return cls(passed=False, feedback=feedback)
