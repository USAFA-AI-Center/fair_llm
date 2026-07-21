# fairlib.core.interfaces/executor.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Sequence

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.message import Action

"""
This module defines the abstract interface for a tool-executing component.

The executor is the seam between the planner and the typed tool contract. It
receives the planner's raw tool_input (a string, a dict, or an already-built
model), changes it into the target tool's input schema, awaits the tool, and
returns the rendered observation string. Execution is async only: the agent
loop awaits it, and tools are async by contract.

A batch of tool calls in one turn is dispatched through aexecute_batch, which
schedules calls by their declared side-effect class and returns one result per
call in the original order. ToolCallResult is the typed element of that ordered
result list: a failure is a result with succeeded False carrying the typed
error, never an exception raised across the batch boundary.
"""


@dataclass(frozen=True)
class ToolCallResult:
    """The outcome of one tool call within a batch, in original call order.

    A batch never raises for an individual call's failure: a failed call is a
    result with succeeded False whose error carries the typed
    ToolInvocationError, so one call's failure can never abort another and the
    returned list stays aligned 1:1 with the input calls.

    Attributes:
        tool_name: The registered name of the tool this result is for.
        observation: The rendered observation string - the tool's output on
            success, or the human-readable failure text on failure.
        succeeded: True iff the tool returned without raising.
        side_effect: The side-effect class used to schedule this call. It
            decides whether the call could run in parallel (READ_ONLY) or as a
            sequential barrier (MUTATING, EXTERNAL); an unknown tool is
            scheduled conservatively as MUTATING.
        error: The typed ToolInvocationError when succeeded is False, else None.
        call_id: The provider call id copied from the Action that produced
            this result, when the planner supplied one. None for text
            planners; a native tool-calling planner uses it to key the
            observation back to the provider's tool_call_id.
    """

    tool_name: str
    observation: str
    succeeded: bool
    side_effect: SideEffect
    error: Optional[ToolInvocationError] = None
    call_id: Optional[str] = None


class _CallOutcome(NamedTuple):
    """One call's outcome in the shape the agent's post-dispatch phase consumes.

    Batch dispatch returns ToolCallResult per call; a lifecycle-hook veto
    synthesizes an outcome for a call that never dispatched. Both convert to
    this shape (carrying the action's tool_input for hook and verifier
    contexts) so the hook, verification, observation build, loop guards,
    tallies, and memory commit are written exactly once.
    """

    tool_name: str
    observation: str
    succeeded: bool
    tool_input: object
    call_id: Optional[str] = None
    dispatched: bool = True
    batch_index: Optional[int] = None


class AbstractToolExecutor(ABC):
    """
    An abstract interface for a class that is responsible for executing tools.

    This decouples the agent's decision-making logic from the actual
    implementation of how a tool is run, allowing for different execution
    strategies (e.g., local, sandboxed, remote).

    Observability is opt-in per executor, the same policy the planner and
    the chat model follow for bind_event_bus. aexecute is the only abstract
    method; event_bus and bind_event_bus default to reporting no bus and
    doing nothing, so a minimal executor that implements only aexecute is
    valid but stays SILENT on the agent's event bus - it emits no
    ToolCallPreEvent, ToolCallPostEvent, or ToolBatchScheduledEvent even
    when the agent has live subscribers. An executor that wants batch turns
    observable overrides event_bus and bind_event_bus (as the shipped
    ToolExecutor does) so the agent can bind its bus in and the executor
    emits per-call and per-batch events. The agent does not emit tool
    events on the executor's behalf.
    """

    @property
    def event_bus(self) -> Optional[AbstractEventBus]:
        """The event bus this executor emits tool events on, or None.

        Read-only. The agent owns event-bus wiring: at construction it reads
        this to decide whether to bind its own bus in (event_bus is None) or
        to reject a mismatch (event_bus is a different bus). The default is
        None: an executor that does not emit events reports having no bus.

        Contract: returning a bus here is a commitment that this executor
        emits ToolCallPreEvent and ToolCallPostEvent on it for every call it
        dispatches through aexecute_batch. An executor that overrides
        bind_event_bus to store the agent's bus must return that bus here
        afterward, so the agent's post-bind re-read confirms adoption.
        """
        return None

    def bind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Adopt the agent's event bus so batch dispatch emits on it.

        Default is a no-op: an executor that emits no events satisfies the
        contract without a bus. The agent calls this only when this executor
        reported no bus of its own (event_bus is None); an executor that
        wants batch turns observable overrides both this and event_bus so
        that after the bind event_bus returns the agent's bus.
        """

    @abstractmethod
    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        """
        Asynchronously executes a tool and returns its rendered observation.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The raw input the planner produced for the tool. The
                executor changes this into the tool's input schema before the
                tool runs.

        Returns:
            The rendered observation string from the tool's output.

        Raises:
            ToolInvocationError: when the named tool is missing, the input
                cannot be changed to the tool's schema, security validation
                rejects the input, or the tool itself fails. The failure
                carries the tool name so the agent loop can route on it
                without parsing the observation string.
        """
        ...

    async def aexecute_batch(
        self,
        calls: Sequence[Action],
        *,
        step: Optional[int] = None,
        call_indices: Optional[Sequence[int]] = None,
        original_batch_size: Optional[int] = None,
    ) -> List[ToolCallResult]:
        """Execute a batch of tool calls, returning results in original order.

        The returned list is aligned 1:1 with calls: results[i] is the outcome
        of calls[i], success or failure. A call that fails becomes a result with
        succeeded False carrying the typed error; it never aborts another call.

        The step keyword is the agent loop step this batch belongs to; an
        emitting executor stamps it on every event of the dispatch. None
        means a direct drive outside any agent loop. This default emits
        nothing, so it accepts and ignores the value.

        call_indices, when provided, must match len(calls) and supplies each
        call's original index within the turn's batch for the call_index
        field on ToolCallPre/Post events - pass it when the caller filtered
        the batch before dispatch (a lifecycle-hook veto), so surviving calls
        keep their original positions. original_batch_size likewise overrides
        the ToolBatchScheduledEvent batch_size to the turn's true size when
        some calls were vetoed before dispatch.

        This default runs every call sequentially through aexecute, in input
        order. It is correct for any implementer (a failure is captured, order
        is preserved) but does no parallelism - it cannot see a tool's
        side-effect class through the aexecute string contract, so it labels
        every call MUTATING, the conservative sequential class. A concrete
        executor that owns the registry overrides this to run contiguous
        READ_ONLY calls concurrently while keeping MUTATING and EXTERNAL calls
        as sequential barriers, and must still preserve input order.
        """
        results: List[ToolCallResult] = []
        for call in calls:
            try:
                observation = await self.aexecute(call.tool_name, call.tool_input)
                results.append(
                    ToolCallResult(
                        tool_name=call.tool_name,
                        observation=observation,
                        succeeded=True,
                        side_effect=SideEffect.MUTATING,
                        call_id=call.call_id,
                    )
                )
            except ToolInvocationError as exc:
                results.append(
                    ToolCallResult(
                        tool_name=call.tool_name,
                        observation=exc.render_observation(),
                        succeeded=False,
                        side_effect=SideEffect.MUTATING,
                        error=exc,
                        call_id=call.call_id,
                    )
                )
            except Exception as exc:
                # An implementer's aexecute raised an untyped error. The batch
                # contract is that a call's failure becomes a failed result,
                # never an exception across the batch boundary - the same
                # wrapping the agent loop applies on the single-call path.
                wrapped = ToolInvocationError.wrap(call.tool_name, exc)
                results.append(
                    ToolCallResult(
                        tool_name=call.tool_name,
                        observation=wrapped.render_observation(),
                        succeeded=False,
                        side_effect=SideEffect.MUTATING,
                        error=wrapped,
                        call_id=call.call_id,
                    )
                )
        return results
