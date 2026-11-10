# <NOT_REVIEWED>
# tests/modules/agent/test_simple_agent_typed_dispatch.py
"""Tests for SimpleAgent typed-error dispatch.

Covers four behaviors in arun():
  - AdapterError raised by the planner propagates to the caller.
  - ToolInvocationError raised by the executor surfaces as an observation
    to the planner; the loop continues.
  - bare Exception raised by the executor is wrapped to ToolInvocationError
    so the failure channel is uniform.
  - max_steps reached without a FinalAnswer raises MaxStepsExceeded.

PlannerParseError dispatch is covered separately in test_simple_agent_retry.

arun() returns the final-answer string on success and raises a typed
FairlibError subclass on failure. There is no apology copy and no
_last_error mirror - implementors catch the typed exception.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import (
    AdapterError,
    MaxStepsExceeded,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit
from fairlib.core.types import Taint
from fairlib.modules.memory.compactors import WindowCompactor

# AdapterError dispatch


def test_adapter_error_propagates_with_typed_cause(mock_components, build_agent):
    """When the planner raises AdapterError, arun propagates it.

    Adapter outages are not re-prompt-able, so there is no retry. The
    caller catches the typed exception and inspects provider/raw_output.
    """
    agent = build_agent(mock_components)

    raised = AdapterError(
        "provider down",
        provider="openai",
        raw_output="HTTP 503",
    )
    mock_components["planner"].aplan = AsyncMock(side_effect=raised)

    with pytest.raises(AdapterError) as ei:
        asyncio.run(agent.arun("anything"))
    assert ei.value.provider == "openai"
    assert ei.value.raw_output == "HTTP 503"
    # No retry - adapter outage is not a re-prompt-able condition.
    assert mock_components["planner"].aplan.await_count == 1


# ToolInvocationError dispatch


def test_tool_invocation_error_surfaces_tool_name_in_observation(
    mock_components, build_agent
):
    """When the executor raises ToolInvocationError, the observation
    written to memory carries the tool_name verbatim and the agent
    continues to the next step."""
    agent = build_agent(mock_components)

    thought = Thought(text="I'll use the calculator.")
    action = Action(tool_name="calculator", tool_input="2+2")

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="Done despite tool failure."),
        ]
    )
    mock_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )
    # SimpleAgent prefers aexecute when present; spec-based MagicMock
    # exposes it, so we configure that path.
    mock_components["tool_executor"].aexecute = AsyncMock(
        side_effect=ToolInvocationError(
            "tool blew up",
            tool_name="calculator",
            raw_output="ZeroDivisionError",
        )
    )

    result = asyncio.run(agent.arun("compute"))

    assert result == "Done despite tool failure."
    # Tool failures surface as observations in-loop; arun returns normally.

    # Inspect every Message added to memory for the typed observation
    # carrying the tool_name. We do not assume position because the
    # exact memory-write sequence is owned by the planner contract.
    added_contents = [
        message.text
        for message in TranscriptView(
            mock_components["session_log"], mock_components["planner"]
        ).messages
    ]
    assert any("calculator" in c and "Error" in c for c in added_contents), (
        f"Expected typed observation referencing 'calculator'; got {added_contents}"
    )


def test_validation_error_echoes_expected_input_into_observation(
    mock_components, build_agent
):
    """A ToolInputValidationError carries a schema_hint; the loop appends the
    tool's expected input shape to the observation so the model can self-correct
    rather than retry the same malformed call. An in-tool failure (no hint) does
    not get this treatment - covered by the test above."""
    agent = build_agent(mock_components)

    thought = Thought(text="Convert the money.")
    action = Action(tool_name="currency_convert", tool_input={"amount": "oops"})

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="Recovered after seeing the schema."),
        ]
    )
    mock_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )
    mock_components["tool_executor"].aexecute = AsyncMock(
        side_effect=ToolInputValidationError(
            "Input for tool 'currency_convert' did not match its schema",
            tool_name="currency_convert",
            raw_output="{'amount': 'oops'}",
            schema_hint="    amount (number, required): The amount to convert.",
        )
    )

    result = asyncio.run(agent.arun("convert 250 usd"))

    assert result == "Recovered after seeing the schema."
    added_contents = [
        message.text
        for message in TranscriptView(
            mock_components["session_log"], mock_components["planner"]
        ).messages
    ]
    # The observation carries the typed error AND the echoed expected-input shape.
    assert any(
        "Expected input for 'currency_convert'" in c
        and "amount (number, required)" in c
        for c in added_contents
    ), f"Expected the schema hint echoed into the observation; got {added_contents}"


def test_bare_executor_exception_is_wrapped_as_tool_invocation_error(
    mock_components, build_agent
):
    """When the executor raises a bare Exception, the agent must wrap
    it as ToolInvocationError so the failure channel is uniform."""
    agent = build_agent(mock_components)

    thought = Thought(text="Try the search tool.")
    action = Action(tool_name="web_search", tool_input="quantum")

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="Recovered."),
        ]
    )
    mock_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )
    mock_components["tool_executor"].aexecute = AsyncMock(
        side_effect=ValueError("network is down")
    )

    result = asyncio.run(agent.arun("research"))

    assert result == "Recovered."
    # The observation must reference the tool_name (the wrapping carries
    # action.tool_name through), proving the bare Exception was wrapped.
    added_contents = [
        message.text
        for message in TranscriptView(
            mock_components["session_log"], mock_components["planner"]
        ).messages
    ]
    assert any("web_search" in c and "network is down" in c for c in added_contents), (
        f"Expected wrapped observation referencing 'web_search'; got {added_contents}"
    )


# MaxStepsExceeded dispatch


def test_max_steps_exhausted_raises_with_partial_history(mock_components, build_agent):
    """When the loop runs out of steps without a FinalAnswer, arun raises
    MaxStepsExceeded carrying the accumulated history on partial_history."""
    agent = build_agent(mock_components, max_steps=3)

    thought = Thought(text="step")
    action = Action(tool_name="noop", tool_input="x")

    # Planner never produces a FinalAnswer - every step returns a batch of one.
    mock_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )
    mock_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value="ok")

    with pytest.raises(MaxStepsExceeded) as ei:
        asyncio.run(agent.arun("loop forever"))
    assert ei.value.max_steps == 3
    assert ei.value.partial_history is not None
    # Loop ran exactly max_steps times before exhaustion.
    assert mock_components["planner"].aplan.await_count == 3


def test_an_agent_opened_on_a_stored_log_stops_at_its_own_max_steps(
    tmp_path, mock_components, build_agent
):
    """A SimpleAgent over a log opened on a store runs until its own max_steps ends the run."""
    store = FileSessionStore(tmp_path)
    source = build_agent(mock_components)
    source.session_log = asyncio.run(SessionLog.open(store, "s1"))
    before = Commit("user", Message.user("before"), taint=Taint.CLEAN)
    asyncio.run(source.session_log.append([before]))

    restored = build_agent(mock_components, compactor=WindowCompactor(10), max_steps=2)
    restored.session_log = asyncio.run(SessionLog.open(store, "s1"))
    assert [m.text for m in restored.transcript.messages] == ["before"]

    action = Action(tool_name="noop", tool_input="x")
    mock_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=Thought(text="loop"), actions=(action,))
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value="ok")

    with pytest.raises(MaxStepsExceeded) as ei:
        asyncio.run(restored.arun("loop forever"))
    assert ei.value.max_steps == 2
    assert mock_components["planner"].aplan.await_count == 2
