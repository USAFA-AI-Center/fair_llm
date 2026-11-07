# <NOT_REVIEWED>
# fairlib/modules/agent/hooks.py
"""The two lifecycle hook points the SimpleAgent loop runs.

Each function awaits the point's hook on the context it builds, ends the run
with LifecycleHookError on a hook's fault, emits one LifecycleHookEvent, and
applies the answer: a HookVeto becomes the run's final answer, and an
ObservationRewrite replaces the observation.
"""

from typing import Any, Awaitable, Callable, List, Optional

from fairlib.core.errors import ConfigurationError, FairlibError, LifecycleHookError
from fairlib.core.events import (
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
    defensive_copy,
)
from fairlib.core.interfaces.lifecycle_hooks import PostToolHook, PreModelHook
from fairlib.core.lifecycle_hooks import (
    HookVeto,
    LifecycleHooks,
    ObservationRewrite,
    PostToolHookContext,
    PreModelHookContext,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import FinalAnswer, Message
from fairlib.modules.agent.screening import (
    ToolCallScreeningOutcome,
    bound_feedback,
    copied_output,
    feedback_cap,
)

__all__ = ["apply_post_tool_hook", "checked_hooks", "run_pre_model_hook"]

_Emit = Callable[[LifecycleHookEvent], None]


def checked_hooks(hooks: object) -> Optional[LifecycleHooks]:
    """Return hooks when it is None or a LifecycleHooks, and refuse anything else."""
    if hooks is None or type(hooks) is LifecycleHooks:
        return hooks
    raise ConfigurationError(
        f"lifecycle_hooks must be a LifecycleHooks or None; got {type_name(hooks)}."
    )


async def _answer(
    hook: Callable[[Any], Awaitable[object]],
    context: object,
    allowed: type,
    point: LifecycleHookPoint,
    step: int,
) -> object:
    """Await the hook, and refuse a raise or an answer its point does not allow."""
    try:
        answer = await hook(context)
    except FairlibError:
        raise
    except Exception as exc:
        raise LifecycleHookError(
            f"Lifecycle hook raised on step {step} at {point.value}: "
            f"{exception_type_name(exc)}: {exception_text(exc)}.",
            step=step,
            hook_point=point.value,
        ) from exc
    if answer is not None and not exact_isinstance(answer, allowed):
        raise LifecycleHookError(
            f"Lifecycle hook returned a {type_name(answer)} on step {step} at "
            f"{point.value}; expected a {allowed.__name__} or None.",
            step=step,
            hook_point=point.value,
        )
    return answer


def _emit_event(
    emit: _Emit,
    point: LifecycleHookPoint,
    answer: object,
    *,
    step: int,
    original: Optional[str],
    outcome: Optional[ToolCallScreeningOutcome] = None,
) -> None:
    cap = feedback_cap()
    if exact_isinstance(answer, HookVeto):
        action, reason, modified = LifecycleHookAction.VETO, answer.reason, ""
    elif exact_isinstance(answer, ObservationRewrite):
        action, reason, modified = (
            LifecycleHookAction.MODIFY,
            answer.reason,
            answer.observation,
        )
    else:
        action, reason, modified = LifecycleHookAction.PROCEED, "", ""
    emit(
        LifecycleHookEvent(
            step=step,
            hook_point=point,
            action=action,
            reason=bounded(reason, cap),
            tool_name="" if outcome is None else outcome.tool_name,
            call_id=None if outcome is None else outcome.call_id,
            batch_index=None if outcome is None else outcome.batch_index,
            original_value=bounded(original or "", cap),
            modified_value=bounded(modified, cap),
        )
    )


async def run_pre_model_hook(
    hook: Optional[PreModelHook],
    *,
    emit: _Emit,
    step: int,
    history: List[Message],
    current_request: Optional[str],
) -> Optional[FinalAnswer]:
    """Return the final answer a veto ends the run with, or None to go on."""
    if hook is None:
        return None
    point = LifecycleHookPoint.PRE_MODEL
    context = PreModelHookContext(
        step=step, history=tuple(history), current_request=current_request
    )
    veto = await _answer(hook, context, HookVeto, point, step)
    _emit_event(emit, point, veto, step=step, original=current_request)
    if exact_isinstance(veto, HookVeto):
        return FinalAnswer(text=bound_feedback(veto.reason))
    return None


async def apply_post_tool_hook(
    hook: Optional[PostToolHook],
    *,
    emit: _Emit,
    step: int,
    outcome: ToolCallScreeningOutcome,
) -> ToolCallScreeningOutcome:
    """Return the outcome with its observation rewritten, or as it was.

    A rewrite changes what the model reads; the output stays the value the
    tool returned.
    """
    if hook is None:
        return outcome
    point = LifecycleHookPoint.POST_TOOL
    context = PostToolHookContext(
        step=step,
        tool_name=outcome.tool_name,
        tool_input=defensive_copy(outcome.tool_input),
        observation=outcome.observation,
        succeeded=outcome.succeeded,
        call_id=outcome.call_id,
        dispatched=outcome.dispatched,
        output=copied_output(outcome.output),
    )
    rewrite = await _answer(hook, context, ObservationRewrite, point, step)
    _emit_event(
        emit, point, rewrite, step=step, original=outcome.observation, outcome=outcome
    )
    if exact_isinstance(rewrite, ObservationRewrite):
        return outcome._replace(observation=rewrite.observation)
    return outcome
