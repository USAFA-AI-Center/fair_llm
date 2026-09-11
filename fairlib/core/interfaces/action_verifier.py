"""Post-action and pre-MUTATING verification interface for the agent ReAct loop."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

ActionVerifier = Callable[["VerificationContext"], Awaitable["VerificationResult"]]


@dataclass(frozen=True)
class VerificationContext:
    """Inputs for verifying one tool call.

    Post-dispatch checks see the tool observation. Pre-dispatch checks for
    MUTATING tools run before side effects with ``observation=""`` so a
    reject cannot land after disk/network effects.
    """

    step: int
    tool_name: str
    tool_input: Any
    observation: str
    succeeded: bool
    call_id: Optional[str] = None
    pre_dispatch: bool = False


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a verification check."""

    passed: bool
    feedback: str = ""

    @classmethod
    def approve(cls) -> "VerificationResult":
        return cls(passed=True, feedback="")

    @classmethod
    def reject(cls, feedback: str = "") -> "VerificationResult":
        return cls(passed=False, feedback=feedback)


class AbstractActionVerifier(abc.ABC):
    """Verify MUTATING intent before dispatch and observations before memory commit.

    For ``pre_dispatch=True`` contexts (MUTATING tools), approve or reject based
    on tool_name/tool_input only; ``observation`` is empty. Post-dispatch
    contexts still carry the observation string.
    """

    @abc.abstractmethod
    async def averify(self, context: VerificationContext) -> VerificationResult:
        """Run one verification check against a tool intent or observation."""


class CallableActionVerifier(AbstractActionVerifier):
    """Adapter that wraps an async callable as an AbstractActionVerifier."""

    def __init__(self, verify_fn: ActionVerifier) -> None:
        self._verify_fn = verify_fn

    async def averify(self, context: VerificationContext) -> VerificationResult:
        return await self._verify_fn(context)
