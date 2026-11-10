# <NOT_REVIEWED>
# fairlib/conformance/_views.py
"""The session views the compactor and context provider suites read, kept here once."""

from __future__ import annotations

from typing import List

from fairlib.conformance.partners import MinimalNativePlanner, ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.message import Action, Observation, Thought, ToolCallBatch
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import Taint


def view_of(log: SessionLog) -> TranscriptView:
    """log as a model with tool calling is sent it; the planner's model is never called.

    MinimalNativePlanner renders a step as native tool calls and an
    observation as a tool result.
    """
    planner = MinimalNativePlanner(ChatModel(ScriptedAdapter([])), ToolRegistry())
    return TranscriptView(log, planner)


def lookup_step(call_id: str, settled: bool = True) -> List[Commit]:
    """A step calling lookup under call_id, followed by its result when settled."""
    call = ToolCallBatch(Thought(""), (Action("lookup", {}, call_id=call_id),))
    step = Commit("step", call, call_ids=(call_id,), taint=Taint.CLEAN)
    if not settled:
        return [step]
    result = Observation("lookup", f"the result of {call_id}")
    return [step, Commit("observation", result, call_ids=(call_id,), taint=Taint.CLEAN)]
