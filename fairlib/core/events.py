"""
Typed event payloads.

Events are frozen dataclasses. Subscribers receive a value type they cannot
mutate, so a misbehaving subscriber cannot affect what other subscribers see
or what the framework does on subsequent calls.

Verdict is the one non-event value type that lives here too. It is the
return type from validators handed to SimpleAgent.arun via the optional
validator= kwarg; keeping it next to ResponseRepeatEvent (the event
arun emits on validator retries) avoids a separate one-class module and
keeps the validation surface in a single import location.
"""

from dataclasses import dataclass
from typing import Awaitable, Callable, Literal

from fairlib.core.message import Message

__all__ = [
    "MemorySummarizedEvent",
    "ResponseRepeatEvent",
    "Validator",
    "Verdict",
]


@dataclass(frozen=True)
class MemorySummarizedEvent:
    """Payload describing a single summarization pass on a memory implementation."""

    dropped: tuple[Message, ...]
    kept: tuple[Message, ...]
    summary: Message
    reason: Literal[
        "max_history_length_exceeded",
        "adapter_failure_fallback",
    ] = "max_history_length_exceeded"


@dataclass(frozen=True)
class Verdict:
    """The return type from a validator handed to SimpleAgent.arun(validator=).

    Boolean-discriminated frozen value. Construct via the factory
    classmethods Verdict.approve() and Verdict.reject(feedback) rather
    than the raw constructor; the factories make consumer code read like
    prose and document the contract.

    feedback is empty when approved=True. On reject, providing actionable
    feedback is recommended but not required — Verdict.reject("") is
    valid for validators that intentionally decline to explain. The
    framework still wraps an empty-feedback rejection in its standard
    corrective system message and retries; the LLM is given less to work
    with, which is the validator author's choice.

    Frozen so a subscriber that captures a Verdict cannot mutate it to
    affect later checks or framework state.
    """

    approved: bool
    feedback: str = ""

    @classmethod
    def approve(cls) -> "Verdict":
        """Construct an approved verdict. Approved verdicts carry no feedback."""
        return cls(approved=True, feedback="")

    @classmethod
    def reject(cls, feedback: str = "") -> "Verdict":
        """Construct a rejected verdict.

        feedback should describe why the response was rejected so the
        agent's retry attempt has actionable context. Empty feedback is
        permitted but discouraged.
        """
        return cls(approved=False, feedback=feedback)


# Public type alias for the validator contract handed to SimpleAgent.arun.
#
# The validator is async; sync validators wrap trivially in `async def`.
# The response string is the only argument — any extra context the
# validator needs is the consumer's closure. Returning a Verdict is the
# contract; raising a FairlibError propagates uncaught; raising anything
# else is treated as a validator bug and wrapped in ValidatorError.
Validator = Callable[[str], Awaitable[Verdict]]


@dataclass(frozen=True)
class ResponseRepeatEvent:
    """Payload fired when arun() detects two consecutive responses across
    validator retries above the configured similarity threshold.

    Detection-only: the framework does not abort the loop when this fires.
    Consumers decide what to do with it — typical handling is to record the
    event in the per-turn trace so a downstream telemetry layer can flag
    sessions where the agent is stuck producing near-duplicate output.

    Attributes:
        previous: The earlier response.
        current: The just-produced response that triggered the detection.
        similarity: difflib.SequenceMatcher(None, previous, current).ratio(),
            in the closed interval [0.0, 1.0].
        threshold: The similarity_threshold passed to arun(), carried so
            subscribers know how the comparison was made.
        attempt: Which retry attempt produced current. attempt=2 means the
            duplicate appeared on the first retry after the original
            response.
    """

    previous: str
    current: str
    similarity: float
    threshold: float
    attempt: int
