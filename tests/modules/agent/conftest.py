# <NOT_REVIEWED>
# tests/modules/agent/conftest.py
"""Shared agent-test fixtures.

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
import copy
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ToolInvocationError
from fairlib.core.events import ToolCallPostEvent, ToolCallPreEvent
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    Message,
    Provenance,
    observation_text,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.types import SideEffect, TextResult, ToolCallResult
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.fake_adapter import FakeAdapter, fake_capabilities


def emit_batch_tool_events(executor_mock, calls, results, *, step, call_indices):
    """Emit the per-call pre/post pair a real executor emits, if a bus is bound.

    The executor owns tool-event emission (the agent binds its bus into the
    executor at construction). A spec'd executor mock must emulate that to keep
    the loop's tool-event contract observable in tests, the same way the batch
    bridge already emulates the executor's result-wrapping. The bound bus is
    captured by the bind_event_bus side effect wired in _make_components.
    """
    bus = getattr(executor_mock, "_bound_event_bus", None)
    if bus is None:
        return

    def _copy_best_effort(value):
        # Mirrors the real executor's defensive copy: an uncopyable input
        # is passed by reference, never raised across the batch boundary.
        try:
            return copy.deepcopy(value)
        except Exception:
            return value

    for i, call in enumerate(calls):
        index = call_indices[i] if call_indices is not None else i
        bus.emit(
            ToolCallPreEvent(
                step=step,
                tool_name=call.tool_name,
                tool_input=_copy_best_effort(call.tool_input),
                call_index=index,
            )
        )
    for i, (call, result) in enumerate(zip(calls, results)):
        index = call_indices[i] if call_indices is not None else i
        bus.emit(
            ToolCallPostEvent(
                step=step,
                tool_name=result.tool_name,
                tool_input=_copy_best_effort(call.tool_input),
                succeeded=result.succeeded,
                observation=result.observation,
                call_index=index,
                error=result.error,
                output=_copy_best_effort(result.output),
            )
        )


def make_list_memory():
    """A minimal real memory the agent can write to.

    MagicMock(spec=AbstractMemory) does not preserve add_message side
    effects, which memory-state assertions need to inspect. This stand-in
    stores messages in a list and returns them on aget_history.
    """

    class _ListMemory(AbstractMemory):
        def __init__(self):
            self.history = []

        def stored_history(self):
            return list(self.history)

        def replace_history(self, messages):
            self.history = list(messages)

        def add_message(self, message):
            self.history.append(message)

        def get_history(self):
            return list(self.history)

        async def aget_history(self):
            return list(self.history)

        def clear(self):
            self.history = []

    return _ListMemory()


class _MemoryMock(MagicMock):
    """A MagicMock registered as an AbstractMemory, so its real type is one.

    SimpleAgent reads the real type of its memory, not the __class__ a
    spec'd mock reports, so a plain MagicMock(spec=AbstractMemory) is
    refused at construction.
    """


AbstractMemory.register(_MemoryMock)


def memory_mock():
    """A spec'd AbstractMemory mock that SimpleAgent accepts as its memory."""
    return _MemoryMock(spec=AbstractMemory)


def _bridge_aexecute_to_batch(executor_mock):
    """The batch-contract default for a mock executor.

    Dispatches each call through the (usually stubbed) aexecute and wraps
    the outcome as the real executor would: a returned string becomes a
    succeeded ToolCallResult carrying it as a TextResult output, a ToolInvocationError becomes a failed one
    carrying the rendered observation, and an untyped raise is wrapped via
    ToolInvocationError.wrap - mirroring ToolExecutor._arun_one so
    error-injection tests keep their meaning. Accepts and ignores extra
    keyword arguments so contract widenings do not break the bridge.
    """

    async def _fallback(calls, *, step=None, call_indices=None, **_kwargs):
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
            if observation is None:
                # The real executor never surfaces a None observation - a tool
                # that renders None becomes a synthetic failed result at the
                # executor boundary. Mirror that so a mock stubbing aexecute to
                # None emits and commits the same synthetic failure a real
                # executor would, not a raw None.
                err = ToolInvocationError(
                    synthetic_tool_observation(
                        call.tool_name,
                        "batch result missing observation",
                        dispatched=True,
                    ),
                    tool_name=call.tool_name,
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
                    output=TextResult(result=str(observation)),
                )
            )
        # The executor owns tool-event emission now; emulate it so tests that
        # assert the pre/post pairing keep observing the real contract.
        emit_batch_tool_events(
            executor_mock, calls, results, step=step, call_indices=call_indices
        )
        return results

    return _fallback


def _make_components(memory):
    adapter = FakeAdapter(capabilities=fake_capabilities(streaming=False))
    components = {
        "planner": MagicMock(
            spec=AbstractPlanner,
            tool_registry=None,
            llm=None,
            max_actions_per_turn=None,
        ),
        "tool_executor": MagicMock(spec=ToolExecutor),
        "memory": memory,
        "llm_adapter": adapter,
        "llm": ChatModel(adapter),
    }
    if isinstance(memory, MagicMock):
        components["memory"].aget_history = AsyncMock(return_value=[])
    # The spec'd planner mock would return child MagicMocks for the
    # optional llm / tool_registry / max_actions_per_turn defaults; pin
    # them to None so construction guards stay quiet unless a test
    # overrides them. The
    # concrete memory formatters below replace child mocks with the real
    # shape. The framework observation block names each result's tool, so
    # multitool asserts whole blocks and the others assert observation
    # substrings.
    components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message.user(
            observation_text(tool_name, observation),
            provenance=Provenance.OBSERVATION,
        )
    )
    components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message.assistant("turn")
    )
    executor = components["tool_executor"]
    # Capture the bus the agent binds in at construction so the batch bridge
    # can emit tool events the way the real executor does. The mock starts
    # busless, so the agent binds its own bus in here.
    executor.event_bus = None
    executor.security_manager = None
    executor._bound_event_bus = None

    def _capture_bus(bus):
        executor._bound_event_bus = bus

    executor.bind_event_bus = MagicMock(side_effect=_capture_bus)
    executor.aexecute_batch = AsyncMock(side_effect=_bridge_aexecute_to_batch(executor))
    return components


@pytest.fixture
def mock_components():
    """Spec'd mocks for the planner and executor, a model over a FakeAdapter, mock memory."""
    return _make_components(memory_mock())


@pytest.fixture
def real_memory_components():
    """The same, but a real list-backed memory for history assertions."""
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
