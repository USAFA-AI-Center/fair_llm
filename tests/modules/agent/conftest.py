# <NOT_REVIEWED>
# tests/modules/agent/conftest.py
"""Shared agent-test fixtures.

One mock_components fixture and one build_agent factory replace the six
near-identical per-file copies. The components carry a real WorkingMemory
whose window holds every test's turns, so a test reads what the agent
committed from the view the memory folds from its session log.

The mock tool executor's aexecute_batch default is load-bearing: it
bridges a stubbed aexecute into the batch contract (one ToolCallResult per
call, raises converted to failed results the way the real executor
converts them), so a test that stubs only aexecute keeps working when
every turn dispatches through aexecute_batch. Tests that assert batch
behavior override the stub explicitly.
"""

import asyncio
import contextlib
import copy
from typing import AsyncIterator, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ToolInvocationError
from fairlib.core.events import ToolCallPostEvent, ToolCallPreEvent
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    Message,
    Provenance,
    observation_text,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelNeeds, SideEffect, TextResult, ToolCallResult
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from tests.fake_adapter import FakeAdapter, fake_capabilities

# The id the mock executor's run yields when the caller passes none.
MOCK_RUN_ID = "mock-run"


def emit_batch_tool_events(executor_mock, calls, results, *, step, call_indices):
    """Emit the per-call pre/post pair a real executor emits, if a bus is bound.

    The executor owns tool-event emission (the agent binds its bus into the
    executor at construction). An executor whose dispatch is stubbed must
    emulate that to keep the loop's tool-event contract observable in tests,
    the same way the batch bridge already emulates the executor's
    result-wrapping. The bound bus is captured by the bind_event_bus side
    effect wired in _make_components.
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
                run_id=MOCK_RUN_ID,
                call_id=call.call_id or f"call-{index}",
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
                run_id=MOCK_RUN_ID,
                call_id=call.call_id or f"call-{index}",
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
                        tool_input=call.tool_input,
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
                        tool_input=call.tool_input,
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
                    tool_input=call.tool_input,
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


def _make_components():
    adapter = FakeAdapter(capabilities=fake_capabilities(streaming=False))
    components = {
        "planner": MagicMock(
            spec=AbstractPlanner,
            tool_registry=None,
            llm=None,
            max_actions_per_turn=None,
            model_needs=ModelNeeds(),
        ),
        "tool_executor": ToolExecutor(ToolRegistry()),
        "memory": WorkingMemory(max_size=1000),
        "llm_adapter": adapter,
        "llm": ChatModel(adapter),
    }
    # The spec'd planner mock would return child MagicMocks for the
    # optional llm / tool_registry / max_actions_per_turn defaults; pin
    # them to None, and declare a text planner's model_needs, so
    # construction guards stay quiet unless a test overrides them. The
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
    # A real ToolExecutor, since an agent takes nothing else, whose dispatch
    # members are replaced below. Capture the bus the agent binds in at
    # construction so the batch bridge can emit tool events the way the real
    # executor does. The executor starts busless, so the agent binds its own
    # bus in here.
    executor = components["tool_executor"]
    executor._bound_event_bus = None

    def _capture_bus(bus):
        executor._bound_event_bus = bus

    executor.bind_event_bus = MagicMock(side_effect=_capture_bus)

    @contextlib.asynccontextmanager
    async def _run(
        *, authorizers: object = None, run_id: Optional[str] = None
    ) -> AsyncIterator[str]:
        yield MOCK_RUN_ID if run_id is None else run_id

    # The run yields a run id as the real executor's does, so the agent's run
    # events carry a str.
    executor.run = MagicMock(side_effect=_run)
    # No dispatch surrounds a test's run, so the taint a loop passes is the
    # taint it reads, as the real executor answers outside any dispatch.
    executor.effective_taint = MagicMock(side_effect=lambda taint: taint)
    executor.refresh_tools = AsyncMock(return_value=None)
    executor.aexecute = AsyncMock()
    executor.aexecute_batch = AsyncMock(side_effect=_bridge_aexecute_to_batch(executor))
    return components


@pytest.fixture
def mock_components():
    """The parts a test agent is built from.

    A spec'd planner mock, a ToolExecutor with stubbed dispatch, a model over a
    FakeAdapter, and a real memory.
    """
    return _make_components()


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
