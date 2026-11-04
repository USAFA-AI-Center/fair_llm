# <NOT_REVIEWED>
"""The scripted run the trace replay and capture tests record.

An agent over one echo tool and a window of four messages runs twice on the
replies in SCRIPT. Run 1 calls the tool and answers. Run 2 calls the tool,
writes a reply the planner cannot read, answers with a draft the validator
rejects, and rewrites twice more on the validator's feedback before a rewrite
it approves. Each rejection's feedback names the answer it rejects, so each
rewrite request is built from its own draft and feedback.
"""

import json
from typing import Any

from fairlib.core.events import Verdict
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, StringInput, TextResult, ToolCallContext
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner

ROLE = "You answer questions with the echo tool."
ECHO = "Echoes its input back."

# The rejected draft and the two rejected rewrites, then the approved one.
MAX_RETRIES = 3


def plan(tool_name: str, tool_input: object) -> str:
    """A reply the planner reads as one call of tool_name."""
    return json.dumps(
        {"thought": "t", "action": {"tool_name": tool_name, "tool_input": tool_input}}
    )


def final(text: str) -> str:
    """A reply the planner reads as the final answer text."""
    return plan("final_answer", {"text": text})


SCRIPT = (
    plan("echo", {"input": "one"}),
    final("first"),
    plan("echo", {"input": "two"}),
    "this is not a plan",
    final("draft"),
    "rewrite one",
    "rewrite two",
    "rewritten",
)


async def validator(answer: str) -> Verdict:
    """Approve the last rewrite and reject any other answer, naming it."""
    if answer == "rewritten":
        return Verdict.approve()
    return Verdict.reject(f"'{answer}' does not name the word the tool echoed.")


def build(llm: Any, *, echo_description: str = ECHO, role: str = ROLE) -> SimpleAgent:
    """The build the run used: an agent over one echo tool and a small window."""

    class _Echo(AbstractTool):
        name = "echo"
        description = echo_description
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> TextResult:
            return TextResult(result=tool_input.input)

    registry = ToolRegistry()
    registry.register_tool(_Echo())
    planner = ReActPlanner(
        llm=llm, tool_registry=registry, stream=False, constrained_decoding=False
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(max_size=4),
        role_description=role,
        stream=False,
    )
