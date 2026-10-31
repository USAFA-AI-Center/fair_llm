# <NOT_REVIEWED>
# fairlib/modules/agent/turn_normalize.py
"""Normalization of a plan step entering the SimpleAgent loop."""

from typing import Optional, Tuple

from fairlib.core.errors import PlannerParseError
from fairlib.core.log import get_logger
from fairlib.core.message import (
    Action,
    Thought,
    ToolCallBatch,
)

logger = get_logger(__name__)

__all__ = ["normalize_step"]


def normalize_step(
    plan_result: object, *, max_actions_per_turn: Optional[int]
) -> Tuple[Thought, Tuple[Action, ...]]:
    """Return (thought, actions) for a non-final plan step.

    The planner contract is batch-only: every tool-calling turn is a
    ToolCallBatch, and a batch over max_actions_per_turn (None bounds
    nothing) or any other shape raises the PlannerParseError the corrective
    re-prompt path routes on. The oversized-turn refusal tells the model how
    many calls a turn may hold and carries the reply text as raw_output.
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
        return plan_result.thought, actions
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
