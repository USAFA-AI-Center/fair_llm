# <NOT_REVIEWED>
# fairlib/modules/agent/screening.py
"""Shared shapes for the post-dispatch screening of one tool call."""

from typing import NamedTuple, Optional

from fairlib.core.events import defensive_copy
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.core.limits import bounded, exact_isinstance, limit

__all__ = [
    "ToolCallScreeningOutcome",
    "bound_feedback",
    "copied_output",
    "feedback_cap",
]


class ToolCallScreeningOutcome(NamedTuple):
    """One tool call's outcome as the screening steps after dispatch consume it.

    Batch dispatch yields a ToolCallResult per call and a lifecycle-hook veto
    synthesizes one for a call that never ran; both convert to this shape so
    the post-tool hook, verification, observation build, loop guards, tallies,
    and memory commit are written once. output is the ToolOutput the call
    returned when it succeeded, and None for a call that failed, never ran,
    or a post-tool hook vetoed.
    """

    tool_name: str
    observation: str
    succeeded: bool
    tool_input: object
    call_id: Optional[str] = None
    dispatched: bool = True
    batch_index: Optional[int] = None
    output: Optional[ToolOutput] = None


def feedback_cap() -> int:
    """limits.agent.max_verification_feedback_chars; 0 means unbounded."""
    return limit("limits", "agent", "max_verification_feedback_chars")


def bound_feedback(text: str) -> str:
    """Bound hook and verifier feedback carried on events and observations."""
    return bounded(text, feedback_cap())


def copied_output(output: Optional[ToolOutput]) -> Optional[ToolOutput]:
    """A defensive copy of a call's output, so a hook or a verifier cannot change it.

    A copy that is not a ToolOutput (a deepcopy hook of the tool's own)
    leaves the original, as an uncopyable value is.
    """
    if output is None:
        return None
    copied = defensive_copy(output)
    if exact_isinstance(copied, ToolOutput):
        return copied
    return output
