# <NOT_REVIEWED>
# fairlib/modules/agent/screening.py
"""Shared shapes for the post-dispatch screening of one tool call."""

from typing import NamedTuple, Optional

from fairlib.core.limits import bounded, limit

__all__ = ["ToolCallScreeningOutcome", "bound_feedback", "feedback_cap"]


class ToolCallScreeningOutcome(NamedTuple):
    """One tool call's outcome as the screening steps after dispatch consume it.

    Batch dispatch yields a ToolCallResult per call and a lifecycle-hook veto
    synthesizes one for a call that never ran; both convert to this shape so
    the post-tool hook, verification, observation build, loop guards, tallies,
    and memory commit are written once.
    """

    tool_name: str
    observation: str
    succeeded: bool
    tool_input: object
    call_id: Optional[str] = None
    dispatched: bool = True
    batch_index: Optional[int] = None


def feedback_cap() -> int:
    """limits.agent.max_verification_feedback_chars; 0 means unbounded."""
    return limit("limits", "agent", "max_verification_feedback_chars")


def bound_feedback(text: str) -> str:
    """Bound hook and verifier feedback carried on events and observations."""
    return bounded(text, feedback_cap())
