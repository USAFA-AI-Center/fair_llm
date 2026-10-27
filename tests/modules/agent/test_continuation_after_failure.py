# <NOT_REVIEWED>
"""After a failed tool call, the agent loop's next prompt claims no success.

Drives a real SimpleAgent with a key-value ReActPlanner through a succeeding call,
a failing call, and a final answer, and reads the continuation turn the
model received on each follow-up step.
"""

from __future__ import annotations

import json
from typing import Any, List

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.interfaces.planner import ReplyFormat
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Message
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner


def _turn(tool_name: str, tool_input: dict) -> str:
    return (
        f"Thought: next step\nAction:\ntool_name: {tool_name}\n"
        f"tool_input: {json.dumps(tool_input)}\n"
    )


class _RecordingModel(AbstractChatModel):
    """Plays scripted completions and records each call's messages."""

    def __init__(self, replies: List[str]) -> None:
        self.replies = replies
        self.calls: List[List[Message]] = []

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self.calls.append(list(messages))
        return Message(role="assistant", content=self.replies[len(self.calls) - 1])

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any):
        yield self.invoke(messages)

    async def astream(self, messages: List[Message], **kwargs: Any):
        yield self.invoke(messages)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="recording",
            model_name="recording",
            provider="test",
            adapter_kwargs={},
        )


def _tool(tool_name: str, *, fails: bool) -> AbstractTool:
    class _Tool(AbstractTool):
        name = tool_name
        description = f"The {tool_name} step."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: StringInput) -> ToolOutput:
            if fails:
                raise ToolInvocationError("the check failed", tool_name=tool_name)
            return TextResult(result="looked fine")

    return _Tool()


@pytest.mark.asyncio
async def test_follow_up_prompts_claim_no_success_after_a_failed_call():
    registry = ToolRegistry()
    registry.register_tool(_tool("probe", fails=False))
    registry.register_tool(_tool("check", fails=True))
    llm = _RecordingModel(
        [
            _turn("probe", {"input": "x"}),
            _turn("check", {"input": "x"}),
            _turn("final_answer", {"text": "The check still fails."}),
        ]
    )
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
    assert len(llm.calls) == 3
    after_success = llm.calls[1][-1]
    after_failure = llm.calls[2][-1]
    assert after_success.role == after_failure.role == "user"
    # The follow-up turn joins the observation with the continuation; the
    # continuation is the same whatever the last call did, and it never
    # tells the model the step went well.
    continuation = after_failure.content.split("\n\n")[-1]
    assert after_success.content.split("\n\n")[-1] == continuation
    assert after_success.content.startswith(
        '<observation tool="probe">\nlooked fine'
    )
    assert after_failure.content.startswith(
        '<observation tool="check">\nError in tool \'check\''
    )
    assert "successful" not in continuation.lower()
    # The failure itself reaches the model through its observation.
    assert any("the check failed" in m.content for m in llm.calls[2])
