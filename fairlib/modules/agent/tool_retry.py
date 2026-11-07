# <NOT_REVIEWED>
# fairlib/modules/agent/tool_retry.py
"""Opt-in re-dispatch of retryable tool failures within one planner turn."""

import asyncio
import math
from typing import Dict, List, Mapping, Optional, Tuple

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallRetryEvent, defensive_copy
from fairlib.core.limits import (
    clamp_retry_after_seconds,
    exact_isinstance,
    exception_text,
    limit_float,
)
from fairlib.core.message import Action
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.types import SideEffect, Taint, ToolCallResult

__all__ = ["clamp_tool_retry_after", "retry_retryable_tool_failures"]

# Only idempotent reads are re-dispatched; a failed barrier may have partly
# mutated state, so nothing before a later barrier is retried either.
RETRYABLE_SIDE_EFFECTS = frozenset({SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ})
BARRIER_SIDE_EFFECTS = frozenset({SideEffect.MUTATING, SideEffect.EXTERNAL})


def clamp_tool_retry_after(retry_after: Optional[float]) -> Optional[float]:
    """A tool-supplied retry delay, clamped to limits.agent.max_tool_retry_after_seconds.

    The value is tool-authored: a header string, a bool, or an object whose
    conversion raises means no delay, never a crash in the step loop.
    """
    if retry_after is None or isinstance(retry_after, bool):
        return None
    try:
        value = float(retry_after)
    except Exception:  # not a number: the tool forwarded something else
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    cap = limit_float("limits", "agent", "max_tool_retry_after_seconds")
    return clamp_retry_after_seconds(value, cap)


def _retried_call_id(action: Action, failed: ToolCallResult) -> str:
    """The id of the call being retried: the Action's own, or the one its dispatch minted.

    Raises:
        ConfigurationError: When neither holds one: the executor names every
            call it settles by its id.
    """
    call_id = action.call_id if action.call_id is not None else failed.call_id
    if call_id is None:
        raise ConfigurationError(
            f"The failed call of tool '{action.tool_name}' names no call id, so "
            "its retry cannot be named; aexecute_batch names each result by "
            "its call's id."
        )
    return call_id


async def retry_retryable_tool_failures(
    *,
    run_id: str,
    tool_executor: ToolExecutor,
    events: AgentEventBus,
    max_tool_retries: int,
    dispatch_actions: List[Action],
    dispatch_indices: List[int],
    results: List[ToolCallResult],
    step: int,
    original_batch_size: int,
    taint: Taint,
    spent: Optional[Mapping[str, int]] = None,
) -> Tuple[List[ToolCallResult], Dict[str, int]]:
    """Re-dispatch retryable failures up to max_tool_retries times.

    Returns the results, one per action, and the retries each retried call
    spent, by call id. spent holds the retries calls spent before, as a
    resumed step's RunState holds them, and counts toward the limit.

    Each retry emits ToolCallRetryEvent per call, under run_id, the id of the
    executor run the step dispatches in, and the call's id, sleeps for the longest
    clamped retry_after among them, and re-enters aexecute_batch under taint,
    the taint of the step's own dispatch, so the executor's own pre and post
    events stay observable. Once any result of the turn carries a security
    refusal, no further attempt is dispatched.
    """
    updated = list(results)
    spent = spent or {}
    retries: Dict[str, int] = {}
    for retry_attempt in range(1, max_tool_retries + 1):
        # A refused call ends the retrying for the whole turn: the agent
        # raises the refusal, so no further attempt is dispatched.
        if any(result.security_refusal is not None for result in updated):
            break
        pending: List[Tuple[int, Action]] = []
        for pos, (action, result) in enumerate(zip(dispatch_actions, updated)):
            if (
                result.succeeded
                or result.error is None
                or not result.error.retryable
                or result.side_effect not in RETRYABLE_SIDE_EFFECTS
                or spent.get(_retried_call_id(action, result), 0) + retry_attempt
                > max_tool_retries
            ):
                continue
            if any(
                later.side_effect in BARRIER_SIDE_EFFECTS
                for later in updated[pos + 1 :]
            ):
                continue
            pending.append((pos, action))
        if not pending:
            break

        retry_actions = [action for _, action in pending]
        retry_call_indices = [dispatch_indices[pos] for pos, _ in pending]
        retry_errors = [updated[pos].error for pos, _ in pending]
        per_call_retry_afters = [
            clamp_tool_retry_after(error.retry_after if error is not None else None)
            for error in retry_errors
        ]
        clamped_retry_after = max(
            (value for value in per_call_retry_afters if value is not None),
            default=None,
        )
        for (pos, action), call_index, per_call_retry_after in zip(
            pending, retry_call_indices, per_call_retry_afters
        ):
            call_id = _retried_call_id(action, updated[pos])
            retries[call_id] = spent.get(call_id, 0) + retry_attempt
            events.emit(
                ToolCallRetryEvent(
                    run_id=run_id,
                    call_id=call_id,
                    step=step,
                    tool_name=action.tool_name,
                    tool_input=defensive_copy(action.tool_input),
                    call_index=call_index,
                    retry_attempt=retries[call_id],
                    max_tool_retries=max_tool_retries,
                    retry_after=per_call_retry_after,
                )
            )

        if clamped_retry_after is not None:
            await asyncio.sleep(clamped_retry_after)

        try:
            retry_results = await tool_executor.aexecute_batch(
                retry_actions,
                step=step,
                call_indices=retry_call_indices,
                original_batch_size=original_batch_size,
                taint=taint,
            )
        except Exception as exc:
            if exact_isinstance(exc, FairlibError):
                raise
            raise ConfigurationError(
                "Tool executor raised an untyped error during batch dispatch: "
                f"{exception_text(exc)}"
            ) from exc
        if len(retry_results) != len(retry_actions):
            raise ConfigurationError(
                f"Tool executor returned {len(retry_results)} results for "
                f"{len(retry_actions)} retry actions; aexecute_batch must "
                "return exactly one result per action, in order."
            )
        for (pos, _), new_result in zip(pending, retry_results):
            updated[pos] = new_result
    return updated, retries
