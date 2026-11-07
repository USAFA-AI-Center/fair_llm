# <NOT_REVIEWED>
# fairlib/modules/agent/screening.py
"""Shared shapes for the post-dispatch screening of one tool call."""

from typing import NamedTuple, Optional, Tuple

from fairlib.core.events import defensive_copy
from fairlib.core.limits import bounded, exact_isinstance, limit
from fairlib.core.message import MediaBlock
from fairlib.core.types import Taint, ToolOutput

__all__ = [
    "ToolCallScreeningOutcome",
    "bound_feedback",
    "copied_output",
    "feedback_cap",
]


class ToolCallScreeningOutcome(NamedTuple):
    """One tool call's outcome as the screening steps after dispatch consume it.

    Batch dispatch yields a ToolCallResult per call, and an input refused
    before dispatch yields one for a call that never ran; both convert to this
    shape so the post-tool hook, verification, observation build, loop guard,
    tallies, and the commit to the log are written once. output is the
    ToolOutput the call returned when it succeeded, and None for a call that
    failed or never ran. call_id is fairlib's id for the call, the one the
    agent minted when the step entered its loop. taint is how far its
    observation can be trusted: the result's taint for a call the executor
    settled, CLEAN for an input refused before dispatch. media is the result's
    MediaBlocks, which the observation's text names.
    """

    tool_name: str
    observation: str
    succeeded: bool
    tool_input: object
    call_id: str
    dispatched: bool = True
    batch_index: Optional[int] = None
    output: Optional[ToolOutput] = None
    taint: Taint = Taint.UNTRUSTED
    media: Tuple[MediaBlock, ...] = ()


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
