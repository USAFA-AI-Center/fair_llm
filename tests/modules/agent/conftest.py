# tests/modules/agent/conftest.py
"""Shared agent-test fixtures (task 9.9, finding F6).

One mock_components fixture and one build_agent factory replace the six
near-identical per-file copies. Two memory flavors exist because the files
split on what they assert: mock_components carries a spec'd AbstractMemory
mock (tests inspect add_message.call_args_list), real_memory_components
carries a real list-backed memory (tests inspect stored history contents).

The mock tool executor's aexecute_batch default is load-bearing: it
bridges a stubbed aexecute into the batch contract (one ToolCallResult per
call, raises converted to failed results the way the real executor
converts them), so a test that stubs only aexecute keeps working when
every turn dispatches through aexecute_batch. Tests that assert batch
behavior override the stub explicitly.
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.executor import AbstractToolExecutor, ToolCallResult
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Message
from fairlib.modules.agent.simple_agent import SimpleAgent


def make_list_memory():
    """A minimal real memory the agent can write to.

    MagicMock(spec=AbstractMemory) does not preserve add_message side
    effects, which memory-state assertions need to inspect. This stand-in
    stores messages in a list and returns them on aget_history.
    """

    class _ListMemory:
        def __init__(self):
            self.history = []

        def add_message(self, message):
            self.history.append(message)

        def get_history(self):
            return list(self.history)

        async def aget_history(self):
            return list(self.history)

        def clear(self):
            self.history = []

    return _ListMemory()


def _bridge_aexecute_to_batch(executor_mock):
    """The batch-contract default for a mock executor.

    Dispatches each call through the (usually stubbed) aexecute and wraps
    the outcome as the real executor would: a returned string becomes a
    succeeded ToolCallResult, a ToolInvocationError becomes a failed one
    carrying the rendered observation, and an untyped raise is wrapped via
    ToolInvocationError.wrap - mirroring ToolExecutor._arun_one so
    error-injection tests keep their meaning. Accepts and ignores extra
    keyword arguments so contract widenings do not break the bridge.
    """

    async def _fallback(calls, **_kwargs):
        results = []
        for call in calls:
            try:
                observation = await executor_mock.aexecute(
                    call.tool_name, call.tool_input
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err = (
                    exc
                    if isinstance(exc, ToolInvocationError)
                    else ToolInvocationError.wrap(call.tool_name, exc)
                )
                results.append(
                    ToolCallResult(
                        tool_name=call.tool_name,
                        observation=err.render_observation(),
                        succeeded=False,
                        side_effect=SideEffect.READ_ONLY,
                        error=err,
                        call_id=call.call_id,
                    )
                )
                continue
            results.append(
                ToolCallResult(
                    tool_name=call.tool_name,
                    observation=observation,
                    succeeded=True,
                    side_effect=SideEffect.READ_ONLY,
                    call_id=call.call_id,
                )
            )
        return results

    return _fallback


def _make_components(memory):
    components = {
        "planner": MagicMock(spec=AbstractPlanner),
        "tool_executor": MagicMock(spec=AbstractToolExecutor),
        "memory": memory,
        "llm": MagicMock(spec=AbstractChatModel),
    }
    if isinstance(memory, MagicMock):
        components["memory"].aget_history = AsyncMock(return_value=[])
    # The spec'd planner mock would return child MagicMocks for the
    # concrete defaults; give both memory formatters the real shape. The
    # tagged observation format is the superset the assertion styles
    # share: multitool asserts the "Observation: [tool]" prefix, the
    # others assert observation substrings.
    components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="system", content=f"Observation: [{tool_name}] {observation}"
        )
    )
    components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    executor = components["tool_executor"]
    executor.aexecute_batch = AsyncMock(
        side_effect=_bridge_aexecute_to_batch(executor)
    )
    return components


@pytest.fixture
def mock_components():
    """Spec'd mocks for all four agent dependencies (mock memory)."""
    return _make_components(MagicMock(spec=AbstractMemory))


@pytest.fixture
def real_memory_components():
    """Same mocks, but a real list-backed memory for history assertions."""
    return _make_components(make_list_memory())


@pytest.fixture
def build_agent():
    """Factory building a SimpleAgent from a components dict plus overrides."""

    def _build(components, **overrides):
        return SimpleAgent(
            llm=components["llm"],
            planner=components["planner"],
            tool_executor=components["tool_executor"],
            memory=components["memory"],
            **overrides,
        )

    return _build
