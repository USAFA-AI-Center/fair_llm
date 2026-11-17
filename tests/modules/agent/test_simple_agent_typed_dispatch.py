# tests/modules/agent/test_simple_agent_typed_dispatch.py
"""Tests for SimpleAgent typed-error dispatch.

Covers four behaviors in arun():
  - AdapterError raised by the planner propagates to the caller.
  - ToolInvocationError raised by a tool surfaces as an observation to the
    planner; the loop continues.
  - bare Exception raised by a tool is wrapped to ToolInvocationError so
    the failure channel is uniform.
  - max_steps reached without a FinalAnswer raises MaxStepsExceeded.

PlannerParseError dispatch is covered separately in test_simple_agent_retry.

arun() returns the final-answer string on success and raises a typed
FairlibError subclass on failure. There is no apology copy and no
_last_error mirror - implementors catch the typed exception.
"""

import asyncio
from typing import List
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import (
    AdapterError,
    MaxStepsExceeded,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import Commit
from fairlib.core.types import Taint
from fairlib.modules.memory.compactors import WindowCompactor
from tests.modules.agent.conftest import observations
from tests.scripted_tool import ScriptedTool

# AdapterError dispatch


def test_adapter_error_propagates_with_typed_cause(agent_components, build_agent):
    """When the planner raises AdapterError, arun propagates it.

    Adapter outages are not re-prompt-able, so there is no retry. The
    caller catches the typed exception and inspects provider/raw_output.
    """
    agent = build_agent(agent_components)

    raised = AdapterError(
        "provider down",
        provider="openai",
        raw_output="HTTP 503",
    )
    agent_components["planner"].aplan = AsyncMock(side_effect=raised)

    with pytest.raises(AdapterError) as ei:
        asyncio.run(agent.arun("anything"))
    assert ei.value.provider == "openai"
    assert ei.value.raw_output == "HTTP 503"
    # No retry - adapter outage is not a re-prompt-able condition.
    assert agent_components["planner"].aplan.await_count == 1


# Tool failure dispatch


class _CurrencyInput(BaseModel):
    amount: float = Field(description="The amount to convert.")


@pytest.mark.parametrize(
    ("tool", "tool_input", "error_type", "calls", "expected"),
    [
        # A typed tool error reaches the planner as an observation naming the tool.
        (
            ScriptedTool(
                "calculator",
                ToolInvocationError("tool blew up", tool_name="calculator"),
            ),
            {"input": "2+2"},
            ToolInvocationError,
            1,
            "Error in tool 'calculator': tool blew up.",
        ),
        # Input the schema refuses is never dispatched; the observation echoes
        # the expected input so the model can correct the call.
        (
            ScriptedTool("currency_convert", input_schema=_CurrencyInput),
            {"amount": "oops"},
            ToolInputValidationError,
            0,
            "Expected input for 'currency_convert':\n"
            "    amount (number, required): The amount to convert.",
        ),
        # A bare exception from the tool is wrapped as ToolInvocationError.
        (
            ScriptedTool("web_search", ValueError("network is down")),
            {"input": "quantum"},
            ToolInvocationError,
            1,
            "Tool 'web_search' raised: network is down.",
        ),
    ],
    ids=["typed-error", "validation-error", "bare-exception"],
)
def test_a_failed_tool_call_is_a_typed_observation_and_the_loop_continues(
    agent_components, build_agent, tool, tool_input, error_type, calls, expected
):
    """A failed call becomes a typed post event and an observation; arun still answers."""
    agent = build_agent(agent_components, tools=[tool])
    post: List[ToolCallPostEvent] = []
    agent.events.subscribe(ToolCallPostEvent, post.append)
    action = Action(tool_name=tool.name, tool_input=tool_input)
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="call it"), actions=(action,)),
            FinalAnswer(text="Done despite tool failure."),
        ]
    )

    assert asyncio.run(agent.arun("go")) == "Done despite tool failure."

    (event,) = post
    assert event.succeeded is False
    assert event.error is not None and type(event.error) is error_type
    assert event.error.tool_name == tool.name
    assert expected in event.observation
    assert len(tool.inputs) == calls
    assert observations(agent_components) == [
        observation_text(tool.name, event.observation)
    ]


# MaxStepsExceeded dispatch


def test_max_steps_exhausted_raises_with_partial_history(agent_components, build_agent):
    """When the loop runs out of steps without a FinalAnswer, arun raises
    MaxStepsExceeded carrying the accumulated history on partial_history."""
    agent = build_agent(
        agent_components, tools=[ScriptedTool("noop", "ok")], max_steps=3
    )

    thought = Thought(text="step")
    action = Action(tool_name="noop", tool_input={"input": "x"})

    # Planner never produces a FinalAnswer - every step returns a batch of one.
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )

    with pytest.raises(MaxStepsExceeded) as ei:
        asyncio.run(agent.arun("loop forever"))
    assert ei.value.max_steps == 3
    assert ei.value.partial_history is not None
    # Loop ran exactly max_steps times before exhaustion.
    assert agent_components["planner"].aplan.await_count == 3


def test_an_agent_opened_on_a_stored_log_stops_at_its_own_max_steps(
    tmp_path, agent_components, build_agent
):
    """A SimpleAgent over a log opened on a store runs until its own max_steps ends the run."""
    store = FileSessionStore(tmp_path)
    # One executor serves one bus, so the two agents over it share a bus.
    bus = AgentEventBus()
    source = build_agent(agent_components, events=bus)
    source.session_log = asyncio.run(SessionLog.open(store, "s1"))
    before = Commit("user", Message.user("before"), taint=Taint.CLEAN)
    asyncio.run(source.session_log.append([before]))

    restored = build_agent(
        agent_components,
        tools=[ScriptedTool("noop", "ok")],
        events=bus,
        compactor=WindowCompactor(10),
        max_steps=2,
    )
    restored.session_log = asyncio.run(SessionLog.open(store, "s1"))
    assert [m.text for m in restored.transcript.messages] == ["before"]

    action = Action(tool_name="noop", tool_input={"input": "x"})
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=Thought(text="loop"), actions=(action,))
    )

    with pytest.raises(MaxStepsExceeded) as ei:
        asyncio.run(restored.arun("loop forever"))
    assert ei.value.max_steps == 2
    assert agent_components["planner"].aplan.await_count == 2
