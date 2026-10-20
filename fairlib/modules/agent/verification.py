# <NOT_REVIEWED>
# fairlib/modules/agent/verification.py
"""Post-action verification of one tool observation."""

from typing import Optional, Tuple, Union

from fairlib.core.errors import ActionVerificationError, FairlibError
from fairlib.core.events import ActionVerificationEvent, defensive_copy
from fairlib.core.interfaces.action_verifier import (
    AbstractActionVerifier,
    ActionVerifier,
    CallableActionVerifier,
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.modules.agent.screening import ToolCallScreeningOutcome, bound_feedback

__all__ = ["coerce_action_verifier", "safe_action_verify", "verify_observation"]


def coerce_action_verifier(
    verifier: Optional[Union[AbstractActionVerifier, ActionVerifier]],
) -> Optional[AbstractActionVerifier]:
    """Wrap a bare async callable as a verifier; pass None and verifiers through."""
    if verifier is None:
        return None
    if isinstance(verifier, AbstractActionVerifier):
        return verifier
    return CallableActionVerifier(verifier)


async def verify_observation(
    *,
    events: AbstractEventBus,
    action_verifier: AbstractActionVerifier,
    step: int,
    outcome: ToolCallScreeningOutcome,
) -> Tuple[str, bool]:
    """Return (observation, verification_failed) for a successful outcome.

    A failed outcome is passed through untouched: there is no output to
    verify. A rejection appends the bounded feedback to the observation and
    emits ActionVerificationEvent either way; a verifier that raises emits
    the event before the error propagates.
    """
    observation = outcome.observation
    if not outcome.succeeded:
        return observation, False

    context = VerificationContext(
        step=step,
        tool_name=outcome.tool_name,
        tool_input=defensive_copy(outcome.tool_input),
        observation=observation,
        succeeded=True,
        call_id=outcome.call_id,
    )
    try:
        result = await safe_action_verify(action_verifier, context, step=step)
    except Exception as exc:
        events.emit(
            ActionVerificationEvent(
                step=step,
                tool_name=outcome.tool_name,
                passed=False,
                feedback=bound_feedback(exception_text(exc)),
                call_id=outcome.call_id,
            )
        )
        raise
    feedback = bound_feedback(result.feedback)
    events.emit(
        ActionVerificationEvent(
            step=step,
            tool_name=outcome.tool_name,
            passed=result.passed,
            feedback=feedback,
            call_id=outcome.call_id,
        )
    )
    if not result.passed:
        return f"{observation}\n\nVerification failed: {feedback}", True
    return observation, False


async def safe_action_verify(
    verifier: AbstractActionVerifier,
    context: VerificationContext,
    *,
    step: int,
) -> VerificationResult:
    """Invoke the verifier, wrapping consumer bugs in ActionVerificationError.

    A FairlibError raised inside the verifier propagates unwrapped; any other
    exception, or a return that is not a VerificationResult with str
    feedback, is a consumer bug.
    """
    try:
        result = await verifier.averify(context)
        if not isinstance(result, VerificationResult):
            raise ActionVerificationError(
                f"Action verifier returned {type(result).__name__} on "
                f"step {step} for tool '{context.tool_name}'; "
                f"expected VerificationResult.",
                step=step,
                tool_name=context.tool_name,
            )
        if not isinstance(result.feedback, str):
            raise ActionVerificationError(
                f"Action verifier returned non-str feedback "
                f"({type(result.feedback).__name__}) on step {step} "
                f"for tool '{context.tool_name}'.",
                step=step,
                tool_name=context.tool_name,
            )
        return result
    except FairlibError:
        raise
    except Exception as exc:
        raise ActionVerificationError(
            f"Action verifier raised on step {step} for tool "
            f"'{context.tool_name}': {exception_type_name(exc)}: "
            f"{exception_text(exc)}.",
            step=step,
            tool_name=context.tool_name,
        ) from exc
