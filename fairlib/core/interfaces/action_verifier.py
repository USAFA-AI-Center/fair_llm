# <NOT_REVIEWED>
"""Post-action verification interface for the agent ReAct loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

ActionVerifier = Callable[["VerificationContext"], Awaitable["VerificationResult"]]
"""An async callable from VerificationContext to VerificationResult.

The agent awaits it once for each successful tool outcome, before the
observation is committed to memory. A verifier that raises, or returns
anything other than a VerificationResult with str feedback, becomes an
ActionVerificationError; a FairlibError it raises propagates as raised. A
verifier that keeps state is an object with an async __call__.
"""


@dataclass(frozen=True)
class VerificationContext:
    """Inputs for verifying one tool outcome before it is committed to memory."""

    step: int
    tool_name: str
    tool_input: Any
    observation: str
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
