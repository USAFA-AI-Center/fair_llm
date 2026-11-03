# <NOT_REVIEWED>
# fairlib/modules/agent/hooks.py
"""The three lifecycle hook points the SimpleAgent loop runs.

Each function builds the hook context, runs it through the LifecycleHookRunner
(which owns invocation, error wrapping, and the audit event), and applies the
HookResult to loop state: a veto becomes a final answer or a synthetic failed
observation, an override replaces the request, tool input, or observation.
"""

import dataclasses
from typing import List, Optional, Tuple

from fairlib.core.errors import LifecycleHookError
from fairlib.core.events import LifecycleHookPoint, defensive_copy
from fairlib.core.interfaces.lifecycle_hooks import (
    POST_TOOL_SPEC,
    PRE_MODEL_SPEC,
    PRE_TOOL_SPEC,
    AbstractLifecycleHooks,
    LifecycleHookRunner,
    PostToolHookContext,
    PreModelHookContext,
    PreToolHookContext,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Action, FinalAnswer, Message
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.modules.agent.screening import (
    ToolCallScreeningOutcome,
    bound_feedback,
    copied_output,
)
from fairlib.modules.agent.turn_normalize import tool_input_refusal

logger = get_logger(__name__)

__all__ = [
    "apply_post_tool_hook",
    "run_pre_model_hook",
    "run_pre_tool_hook",
    "warn_if_hooks_register_no_points",
]


def warn_if_hooks_register_no_points(hooks: Optional[AbstractLifecycleHooks]) -> None:
    """Warn when a hooks object registers no points, since it would never run.

    The usual cause is overriding an a-prefixed method name (apost_tool) when
    the interface names are pre_model, pre_tool, and post_tool.
    """
    if hooks is None or hooks.registered_points():
        return
    logger.warning(
        "Lifecycle hooks object %s registers no hook points, so it will "
        "never be invoked. The hook method names are pre_model, pre_tool, "
        "and post_tool (no 'a' prefix). Override those exact names, or "
        "override registered_points() if the object dispatches dynamically.",
        type(hooks).__name__,
    )


async def run_pre_model_hook(
    *,
    lifecycle_hooks: Optional[AbstractLifecycleHooks],
    hook_runner: LifecycleHookRunner,
    active_points: "frozenset[LifecycleHookPoint]",
    step: int,
    history: List[Message],
    current_request: Optional[str],
) -> Tuple[Optional[str], Optional[FinalAnswer]]:
    """Return (current_request, blocked_answer) after the pre-model hook."""
    if lifecycle_hooks is None or LifecycleHookPoint.PRE_MODEL not in active_points:
        return current_request, None
    context = PreModelHookContext(
        step=step,
        history=tuple(history),
        current_request=current_request,
    )
    result = await hook_runner.run(
        lifecycle_hooks,
        PRE_MODEL_SPEC,
        context,
        step=step,
        original_source=current_request,
    )
    if not result.proceed:
        blocked = bound_feedback(result.reason or "Blocked by lifecycle hook")
        return current_request, FinalAnswer(text=blocked)
    # An override applies only on a step carrying a real user request;
    # current_request is None on continuation steps and the planner needs
    # that signal verbatim.
    if result.override_request is not None and current_request:
        if not result.override_request.strip():
            raise LifecycleHookError(
                "pre_model hook returned an empty override_request; "
                "override with real text or veto the step instead.",
                step=step,
                hook_point=PRE_MODEL_SPEC.point.value,
            )
        return result.override_request, None
    return current_request, None


async def run_pre_tool_hook(
    *,
    lifecycle_hooks: Optional[AbstractLifecycleHooks],
    hook_runner: LifecycleHookRunner,
    active_points: "frozenset[LifecycleHookPoint]",
    step: int,
    action: Action,
    batch_index: Optional[int] = None,
) -> Tuple[Action, Optional[str]]:
    """Return (action, veto_observation) after the pre-tool hook.

    An override whose input is not JSON data settles the call as a failed
    call that never runs, as a refused planner input does.
    """
    if lifecycle_hooks is None or LifecycleHookPoint.PRE_TOOL not in active_points:
        return action, None
    context = PreToolHookContext(
        step=step,
        tool_name=action.tool_name,
        tool_input=defensive_copy(action.tool_input),
        call_id=action.call_id,
    )
    result = await hook_runner.run(
        lifecycle_hooks,
        PRE_TOOL_SPEC,
        context,
        step=step,
        original_source=action.tool_input,
        tool_name=action.tool_name,
        call_id=action.call_id,
        batch_index=batch_index,
    )
    if not result.proceed:
        reason = bound_feedback(result.reason or "blocked by lifecycle hook")
        return action, synthetic_tool_observation(
            action.tool_name, reason, dispatched=False
        )
    if result.override_tool_input is not None:
        refusal = tool_input_refusal(result.override_tool_input)
        if refusal is not None:
            return action, synthetic_tool_observation(
                action.tool_name,
                f"a lifecycle hook replaced its input, and {refusal}",
                dispatched=False,
            )
        return dataclasses.replace(
            action, tool_input=defensive_copy(result.override_tool_input)
        ), None
    return action, None


async def apply_post_tool_hook(
    *,
    lifecycle_hooks: Optional[AbstractLifecycleHooks],
    hook_runner: LifecycleHookRunner,
    active_points: "frozenset[LifecycleHookPoint]",
    step: int,
    outcome: ToolCallScreeningOutcome,
    batch_index: Optional[int] = None,
) -> ToolCallScreeningOutcome:
    """Return the outcome after the post-tool hook has vetoed or rewritten it.

    A veto fails the outcome and clears its output.
    """
    if lifecycle_hooks is None or LifecycleHookPoint.POST_TOOL not in active_points:
        return outcome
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
    result = await hook_runner.run(
        lifecycle_hooks,
        POST_TOOL_SPEC,
        context,
        step=step,
        original_source=outcome.observation,
        tool_name=outcome.tool_name,
        call_id=outcome.call_id,
        batch_index=batch_index,
    )
    if not result.proceed:
        reason = bound_feedback(result.reason or "blocked by lifecycle hook")
        return outcome._replace(
            observation=synthetic_tool_observation(
                outcome.tool_name, reason, dispatched=outcome.dispatched
            ),
            succeeded=False,
            output=None,
        )
    # A rewrite changes what the model reads; the output stays the value
    # the tool returned.
    if result.override_observation is not None:
        return outcome._replace(observation=result.override_observation)
    return outcome
