# <NOT_REVIEWED>
"""After a failed tool call, the agent loop's next prompt claims no success.

Drives a real SimpleAgent with a key-value ReActPlanner through a succeeding call,
a failing call, and a final answer, and reads the continuation turn the
model received on each follow-up step.
"""

from __future__ import annotations

import json

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ReplyFormat,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities


def _turn(tool_name: str, tool_input: dict) -> str:
    return (
        f"Thought: next step\nAction:\ntool_name: {tool_name}\n"
        f"tool_input: {json.dumps(tool_input)}\n"
    )


def _tool(tool_name: str, *, fails: bool) -> AbstractTool:
    class _Tool(AbstractTool):
        name = tool_name
        description = f"The {tool_name} step."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            if fails:
                raise ToolInvocationError("the check failed", tool_name=tool_name)
            return TextResult(result="looked fine")

    return _Tool()


@pytest.mark.asyncio
async def test_follow_up_prompts_claim_no_success_after_a_failed_call():
    registry = ToolRegistry()
    registry.register_tool(_tool("probe", fails=False))
    registry.register_tool(_tool("check", fails=True))
    adapter = FakeAdapter(
        [
            _turn("probe", {"input": "x"}),
            _turn("check", {"input": "x"}),
            _turn("final_answer", {"text": "The check still fails."}),
        ],
        capabilities=fake_capabilities(streaming=False),
    )
    llm = ChatModel(adapter)
    planner = ReActPlanner(
        llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
    )

    answer = await agent.arun("Run the probe, then the check.")

    assert answer == "The check still fails."
    assert len(adapter.requests) == 3
    after_success = adapter.requests[1].messages[-1]
    after_failure = adapter.requests[2].messages[-1]
    assert after_success.role == after_failure.role == "user"
    # The follow-up turn joins the observation with the continuation; the
    # continuation is the same whatever the last call did, and it never
    # tells the model the step went well.
    continuation = after_failure.text.split("\n\n")[-1]
    assert after_success.text.split("\n\n")[-1] == continuation
    assert after_success.text.startswith('<observation tool="probe">\nlooked fine')
    assert after_failure.text.startswith(
        "<observation tool=\"check\">\nError in tool 'check'"
    )
    assert "successful" not in continuation.lower()
    # The failure itself reaches the model through its observation.
    assert any("the check failed" in m.text for m in adapter.requests[2].messages)
