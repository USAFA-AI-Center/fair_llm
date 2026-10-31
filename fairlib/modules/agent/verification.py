# <REVIEWED_APPROVED>
# fairlib/modules/agent/verification.py
"""Post-action verification of one tool observation."""

from typing import Tuple

from fairlib.core.errors import (
    ActionVerificationError,
    ConfigurationError,
    FairlibError,
)
from fairlib.core.events import ActionVerificationEvent, defensive_copy
from fairlib.core.interfaces.action_verifier import ActionVerifier
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.tool_observations import rejected_tool_observation
from fairlib.core.types import VerificationContext, VerificationResult
from fairlib.modules.agent.screening import (
    ToolCallScreeningOutcome,
    bound_feedback,
    copied_output,
)

__all__ = ["verify_observation"]


async def verify_observation(
    *,
    events: AbstractEventBus,
    action_verifier: ActionVerifier,
    step: int,
    outcome: ToolCallScreeningOutcome,
) -> Tuple[str, bool]:
    """Return (observation, verification_failed) for a successful outcome.

    A failed outcome is passed through untouched: there is no output to
    verify. The verifier reads a copy of the outcome's output. A rejection
    returns rejected_tool_observation over the observation and the bounded
    feedback. ActionVerificationEvent is emitted either way; a verifier that
    raises emits the event before the error propagates.
    """
    observation = outcome.observation
    if not outcome.succeeded:
        return observation, False
    output = copied_output(outcome.output)
    if output is None:
        raise ConfigurationError(
            f"The succeeded outcome of tool '{outcome.tool_name}' on step "
            f"{step} carries no ToolOutput to verify."
        )

    context = VerificationContext(
        step=step,
        tool_name=outcome.tool_name,
        tool_input=defensive_copy(outcome.tool_input),
        observation=observation,
        output=output,
        call_id=outcome.call_id,
    )
    try:
        result = await _safe_action_verify(action_verifier, context, step=step)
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
        return rejected_tool_observation(outcome.tool_name, observation, feedback), True
    return observation, False


async def _safe_action_verify(
    verifier: ActionVerifier,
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
        result = await verifier(context)
        if not exact_isinstance(result, VerificationResult):
            raise ActionVerificationError(
                f"Action verifier returned {type_name(result)} on "
                f"step {step} for tool '{context.tool_name}'; "
                f"expected VerificationResult.",
                step=step,
                tool_name=context.tool_name,
            )
        if not exact_isinstance(result.feedback, str):
            raise ActionVerificationError(
                f"Action verifier returned non-str feedback "
                f"({type_name(result.feedback)}) on step {step} "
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
