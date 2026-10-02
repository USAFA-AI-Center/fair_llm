"""Abstract interface for a tool-executing component (AbstractToolExecutor).

The executor is the seam between the planner and the typed tool contract;
AbstractToolExecutor states how it converts a planner's tool_input and
dispatches a turn's calls.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Sequence

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.tools import AbstractToolRegistry, SideEffect
from fairlib.core.message import Action

if TYPE_CHECKING:
    from fairlib.core.interfaces.security import AbstractSecurityManager


@dataclass(frozen=True)
class ToolCallResult:
    """The outcome of one tool call within a batch, in original call order.

    A batch never raises for an individual call's failure: a failed call is a
    result with succeeded False whose error carries the typed
    ToolInvocationError, so one call's failure cannot abort another and the
    returned list stays aligned 1:1 with the input calls.

    The observation is the rendered string, not the tool's typed output
    model; ToolCallPostEvent carries the same rendered string. A caller that
    needs the structured output calls the tool's acall directly.

    Attributes:
        tool_name: The registered name of the tool this result is for.
        observation: The rendered observation string - the tool's output on
            success, or the human-readable failure text on failure.
        succeeded: True iff the tool returned without raising.
        side_effect: The side-effect member used to schedule this call, read
            through scheduling_side_effect: a member whose
            SideEffect.parallel_safe holds may run with its neighbours,
            every other member is a sequential barrier. An unknown tool, and
            a tool that declares no SideEffect member, is MUTATING.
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


class AbstractToolExecutor(ABC):
    """
    An abstract interface for a class that executes tools, decoupling the
    agent's decision-making from how a tool is run (local, sandboxed, remote).

    The executor receives the planner's raw tool_input (a string, a dict, or
    an already-built model), converts it to the target tool's input schema,
    awaits the tool, and returns the rendered observation string. Execution
    is async only: the agent loop awaits it, and tools are async by
    contract.

    Conversion never dispatches input the schema rejects, never drops or
    picks from what the model wrote, and never guesses where a value ends.
    Every value validated is compared first, key by key at every depth,
    with the tool's input JSON Schema (fairlib.core.tool_input_schema,
    input_json_schema, the standard JSON Schema the catalog renders;
    undeclared_input_keys): a dict, an already-built model of another class
    (read under its wire keys, input_wire_dump; one that holds no dict is
    refused), a string holding one JSON object, and text wrapped into a
    field. An object level takes the keys its properties name and no other
    unless it declares additionalProperties (extra="allow": any key, and
    the tool decides); a map takes any key, and an integer-keyed map each
    integer once, written in plain form; a Json string field's text is read
    as JSON and its keys compared; a union takes a key only when every
    member the value could be declares it, and a discriminated union reads
    the member its tag names. Where the schema takes no object (a text,
    number or boolean field), every key of an object given there is
    refused; where it takes no array, an array's members are read against
    it; a container that is not a dict, list, tuple, set, frozenset or
    deque is refused. Any refused key is named by its dotted path in a
    ToolInputValidationError, before the tool runs; the input is then
    validated by the schema. A StringInput schema takes an object without
    the input key, or a model holding no dict, as JSON text in input, since
    it is its payload. A blank string is a no-argument call for a schema
    with no required field and is refused for any other schema.

    Any other string is classified against the schema
    (fairlib.core.prompts.schema_render.read_tool_input_text, the classifier
    the text planners share) and converted by its shape. One JSON object
    with nothing after it is converted as that dict. Text wrapped in a
    markdown code fence is refused: the fence is layout, and the value is
    never unwrapped from it. Text that opens as a JSON call but is not one
    JSON object with nothing after it (a brace, a quoted key of any name and
    a colon, or an unquoted declared key and a colon), that the JSON decoder
    refuses (a repeated key, nesting too deep, a number too long, literal
    backslashes mixed with letter escapes such as \\b), a lone brace, the
    fields written without the braces, or a JSON array of such objects is
    refused. Text beginning with a declared key, in any case, and = or : is
    a rendering of the schema, not a value, and is refused. Text that is
    exactly one JSON string literal is its decoded value, and any other
    text the value as written; either is wrapped only into a single plain
    text target (a schema with one field, or with one required field and
    the rest defaulted, whose JSON Schema is a string, or a string or null,
    and not JSON text) and key-checked like any object. A literal or plain
    text for any other schema is refused.

    Every refusal is a ToolInputValidationError raised before dispatch, with
    the schema hint. The hint and the catalog name each field by its wire
    key, the one key the schema validates it by (its alias, or its name). A
    tool whose input_schema has no input JSON Schema (a registry that
    bypassed register_tool) fails the call with ToolInvocationError, not an
    input error.

    A turn's tool calls are dispatched through aexecute_batch, which
    schedules calls by their declared side-effect class and returns one
    ToolCallResult per call in the original order. A failure is a result
    with succeeded False carrying the typed error, never an exception raised
    across the batch boundary.

    Observability is opt-in per executor, the same opt-in policy the planner
    and the chat model follow for bind_event_bus; the bind semantics differ.
    An executor serves one bus (the agent refuses a shared executor bound to
    another bus), while a chat model is the one component fairlib shares
    across agents, so only the chat model's bind adds a bus beside those
    already bound. aexecute and aexecute_batch are the
    abstract methods; event_bus and bind_event_bus default to reporting no
    bus and doing nothing, so an executor that implements only the two
    dispatch methods is valid but emits no ToolCallPreEvent,
    ToolCallPostEvent, or ToolBatchScheduledEvent. An executor that wants
    batch turns observable overrides event_bus and bind_event_bus, as the
    shipped ToolExecutor does. The agent does not emit tool events on the
    executor's behalf.

    Network egress enforcement is provided by the concrete ToolExecutor when
    a security_manager is configured; custom executors must replicate that
    policy or document that they do not enforce declared network_egress.
    """

    # Declared so agents bind capability enforcement without attribute scrape.
    security_manager: Optional["AbstractSecurityManager"] = None

    @property
    def event_bus(self) -> Optional[AbstractEventBus]:
        """The event bus this executor emits tool events on, or None.

        Read-only. The agent reads this at construction to decide whether to
        bind its own bus in (None) or to reject a mismatch (a different bus).
        Returning a bus is a commitment that this executor emits
        ToolCallPreEvent and ToolCallPostEvent on it for every call dispatched
        through aexecute_batch. An executor that overrides bind_event_bus to
        store the agent's bus must return that bus here afterward, so the
        agent's post-bind re-read confirms adoption.
        """
        return None

    def bind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Adopt the agent's event bus so batch dispatch emits on it.

        The default is a no-op. The agent calls this only when event_bus is
        None; an executor that wants batch turns observable overrides both
        this and event_bus so that after the bind event_bus returns the
        agent's bus. An executor serves one bus: this adopts it, and it does
        not fan out the way AbstractChatModel.bind_event_bus does.
        """

    @property
    @abstractmethod
    def tool_registry(self) -> AbstractToolRegistry:
        """The registry this executor dispatches tool calls from."""

    @abstractmethod
    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        """
        Asynchronously executes a tool and returns its rendered observation.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The raw input the planner produced for the tool. The
                executor converts it to the tool's input schema before the
                tool runs, under the conversion rules in the class
                docstring; input it cannot convert is refused, never
                dispatched.

        Returns:
            The rendered observation string from the tool's output.

        Raises:
            ToolInvocationError: when the named tool is missing, the input
                cannot be converted to the tool's schema (the subclass
                ToolInputValidationError, with the schema hint: a key the
                schema does not declare, a fenced, broken or blank input,
                or a value validation refuses), security
                validation rejects the input, or the tool itself fails. The
                error carries the tool name so the agent loop can route on it
                without parsing the observation string.
        """
        ...

    @abstractmethod
    async def aexecute_batch(
        self,
        calls: Sequence[Action],
        *,
        step: Optional[int] = None,
        call_indices: Optional[Sequence[int]] = None,
        original_batch_size: Optional[int] = None,
    ) -> List[ToolCallResult]:
        """Execute a batch of tool calls, returning results in original order.

        This is the dispatch surface the agent loop drives: every turn's
        tool calls, including a single-action turn as a batch of one, arrive
        here. The returned list is aligned 1:1 with calls: results[i] is the
        outcome of calls[i], success or failure. A call that fails becomes a
        result with succeeded False carrying the typed error; it never aborts
        another call and never raises across the batch boundary. Each result
        copies its call's call_id. An implementer reads each tool's member
        through scheduling_side_effect and treats a call whose tool it cannot
        find as MUTATING. Adjacent calls run at the same time only when every
        member's SideEffect.parallel_safe holds and the setting
        tool_dispatch.parallel_read_only is on; every other call is a
        sequential barrier. Text generated from the same two reads, such as
        a prompt catalog, does not describe an executor given an explicit
        override of the setting. Input order is preserved in the result list
        either way.

        Args:
            step: The agent loop step this batch belongs to. An emitting
                executor stamps it on every event of the dispatch; a
                non-emitting executor accepts and ignores it. None means a
                direct drive outside any agent loop.
            call_indices: When provided, must match len(calls) and supplies
                each call's original index within the turn's batch for the
                call_index field on ToolCallPre/Post events. The caller passes
                it when it filtered the batch before dispatch (a
                lifecycle-hook veto), so surviving calls keep their original
                positions.
            original_batch_size: Overrides the ToolBatchScheduledEvent
                batch_size to the turn's true size when some calls were
                vetoed before dispatch or a partial-retry dispatch reports
                fewer calls than the turn started with.
        """
        ...
