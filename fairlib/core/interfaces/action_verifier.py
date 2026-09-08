"""Post-action verification interface for the agent ReAct loop."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

ActionVerifier = Callable[["VerificationContext"], Awaitable["VerificationResult"]]


@dataclass(frozen=True)
class VerificationContext:
    """Inputs for verifying one tool outcome before it is committed to memory."""

    step: int
    tool_name: str
    tool_input: Any
    observation: str
    succeeded: bool
    call_id: Optional[str] = None


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a post-action verification check."""

    passed: bool
    feedback: str = ""

    @classmethod
    def approve(cls) -> "VerificationResult":
        return cls(passed=True, feedback="")

    @classmethod
    def reject(cls, feedback: str = "") -> "VerificationResult":
        return cls(passed=False, feedback=feedback)


class AbstractActionVerifier(abc.ABC):
    """Verify tool work after dispatch and before the observation is committed."""

    @abc.abstractmethod
    async def averify(self, context: VerificationContext) -> VerificationResult:
        """Run one verification check against a tool outcome.

        context.succeeded is False when the tool raised, and the observation
        is then the typed error text. Return approve unless the verifier
        cares about failures.
        """


class CallableActionVerifier(AbstractActionVerifier):
    """Adapter that wraps an async callable as an AbstractActionVerifier."""

    def __init__(self, verify_fn: ActionVerifier) -> None:
        self._verify_fn = verify_fn

    async def averify(self, context: VerificationContext) -> VerificationResult:
        return await self._verify_fn(context)
