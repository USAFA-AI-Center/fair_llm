# <NOT_REVIEWED>
"""Helpers the planners and their stream filters share."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.core.model_invocation import resolve_model_identity

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel


def provider_from_llm(llm: AbstractChatModel | None) -> str:
    """Resolve the MAL provider name for audit events from an LLM adapter.

    The description is read through resolve_model_identity, the one place
    the model identity is resolved, so a failure surfaces as
    ConfigurationError at planner construction and never as a raw adapter
    exception.
    """
    if llm is None:
        return "mal"
    return resolve_model_identity(lambda: llm.describe_config())[1]


def names_final_answer(tool_name: str | None) -> bool:
    """Whether a tool name a reply wrote is the final_answer action.

    The match is exact: case and every character count, and None (no name
    read yet) is not the final answer. The planners' parsers and the
    final-answer stream filters both decide with this one predicate, so a
    stream shows answer text only for a name the parse reads as the final
    answer.
    """
    return tool_name == FINAL_ANSWER_TOOL
