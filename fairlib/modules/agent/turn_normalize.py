# <NOT_REVIEWED>
# fairlib/modules/agent/turn_normalize.py
"""Normalization of a plan step entering the SimpleAgent loop."""

import copy
import dataclasses
import json
import uuid
from typing import Any, Dict, Optional, Tuple

from fairlib.core.errors import PlannerParseError, ToolInputValidationError
from fairlib.core.limits import exception_type_name, type_name
from fairlib.core.log import get_logger
from fairlib.core.message import ToolCallBatch

logger = get_logger(__name__)

__all__ = ["normalize_step", "step_to_store", "tool_input_refusal"]


def tool_input_refusal(tool_input: Any) -> Optional[str]:
    """Return why tool_input is not JSON data, or None when it is.

    JSON data is a value that can be deep-copied, whose repr returns, and that
    json.dumps writes with no float that is not finite. The copy is tried on its
    own because json.dumps writes a dict subclass that refuses a deep copy, and
    a hook, the verifier and an event would then hold the very object the tool
    runs on, since defensive_copy passes what it cannot copy by reference. The
    reason names the type of the failure, never the value's own text.
    """
    try:
        copy.deepcopy(tool_input)
        repr(tool_input)
        json.dumps(tool_input, allow_nan=False)
    except Exception as exc:
        return f"its input is not JSON data ({exception_type_name(exc)})"
    return None


def step_to_store(
    batch: ToolCallBatch, refusals: Dict[int, ToolInputValidationError]
) -> ToolCallBatch:
    """Return the step the loop hands the planner to format and store.

    batch is the one normalize_step returned, so each action carries the call
    id its observation is formatted with. A refused action's input is not
    JSON data, so a planner that stores its calls as tool-call data could not
    format it and the run would end. In its place the stored step holds a
    stand-in, an object naming the input's type under the key refused_input,
    and the model reads the refusal in the call's observation.
    """
    stored = tuple(
        (
            dataclasses.replace(
                action, tool_input={"refused_input": type_name(action.tool_input)}
            )
            if index in refusals
            else action
        )
        for index, action in enumerate(batch.actions)
    )
    return dataclasses.replace(batch, actions=stored)


def normalize_step(
    plan_result: object, *, max_actions_per_turn: Optional[int]
) -> Tuple[ToolCallBatch, Tuple[str, ...], Dict[int, ToolInputValidationError]]:
    """Return (batch, call_ids, refusals) for a non-final plan step.

    The planner contract is batch-only: every tool-calling turn is a
    ToolCallBatch, and a batch over max_actions_per_turn (None bounds
    nothing) or any other shape raises the PlannerParseError the corrective
    re-prompt path routes on. The oversized-turn refusal tells the model how
    many calls a turn may hold and carries the reply text as raw_output.

    batch is plan_result with a fresh uuid as each action's call_id, whatever
    the planner set, and each provider_call_id kept; call_ids holds those
    uuids in order. refusals maps the position of each action whose input is
    not JSON data to the ToolInputValidationError it settles with, as a
    failed call that never runs.
    """
    if isinstance(plan_result, ToolCallBatch):
        actions = plan_result.actions
        if max_actions_per_turn is not None and len(actions) > max_actions_per_turn:
            raise PlannerParseError(
                f"This turn holds {len(actions)} tool calls; a turn may hold "
                f"at most {max_actions_per_turn}. Issue at most "
                f"{max_actions_per_turn} calls in one turn.",
                raw_output=plan_result.raw_text,
            )
        call_ids = tuple(uuid.uuid4().hex for _ in actions)
        minted = tuple(
            dataclasses.replace(action, call_id=call_id)
            for action, call_id in zip(actions, call_ids)
        )
        refusals: Dict[int, ToolInputValidationError] = {}
        for index, action in enumerate(minted):
            reason = tool_input_refusal(action.tool_input)
            if reason is not None:
                refusals[index] = ToolInputValidationError(
                    f"The call to '{action.tool_name}' was not made: {reason}. "
                    "Send the input as a JSON value.",
                    tool_name=action.tool_name,
                )
        return dataclasses.replace(plan_result, actions=minted), call_ids, refusals
    logger.error(
        "Planner returned a value that is neither a FinalAnswer nor a "
        "ToolCallBatch: %r",
        plan_result,
    )
    raise PlannerParseError(
        "Planner returned a malformed plan_result. The planner contract "
        "requires a FinalAnswer or a ToolCallBatch (a single-action "
        "turn is a batch of one).",
        raw_output=repr(plan_result),
    )
