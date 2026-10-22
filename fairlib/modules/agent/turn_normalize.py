# <NOT_REVIEWED>
# fairlib/modules/agent/turn_normalize.py
"""Normalization of what enters the SimpleAgent loop: user input and plan steps."""

from typing import Optional, Tuple, Union

from fairlib.core.errors import InvalidAgentInputError, PlannerParseError
from fairlib.core.log import get_logger
from fairlib.core.message import (
    FRAMEWORK_MARKER_KEYS,
    Action,
    Message,
    Thought,
    ToolCallBatch,
)

logger = get_logger(__name__)

__all__ = ["normalize_step", "normalize_user_input"]


def normalize_user_input(user_input: Union[str, Message]) -> Tuple[Message, str]:
    """Return (user Message, request text) for the public user_input.

    Only a role="user" Message or a non-empty string is accepted: None is the
    planner's continuation signal, so an empty user turn would silently
    build a prompt with neither a request nor the continuation nudge. A
    Message whose metadata carries a framework marker key is refused, so user
    input never claims to be an observation, a correction, a summary or a
    re-grounded artifact.
    """
    if isinstance(user_input, Message):
        if user_input.role != "user":
            raise InvalidAgentInputError(
                f"SimpleAgent received a Message with role="
                f"{user_input.role!r}; the user-turn entry point "
                f"requires role='user'."
            )
        carried = [key for key in FRAMEWORK_MARKER_KEYS if key in user_input.metadata]
        if carried:
            raise InvalidAgentInputError(
                "SimpleAgent received a user Message whose metadata carries the "
                f"framework marker key {carried[0]!r}; markers are written by the "
                "framework only."
            )
        content = user_input.content
        if not isinstance(content, str) or not content.strip():
            raise InvalidAgentInputError(
                "SimpleAgent received a user Message with empty "
                "content; a user turn requires non-empty text."
            )
        return user_input, content
    if not isinstance(user_input, str) or not user_input.strip():
        raise InvalidAgentInputError(
            "SimpleAgent received empty user input; a user turn "
            "requires non-empty text."
        )
    return Message(role="user", content=user_input), user_input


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
