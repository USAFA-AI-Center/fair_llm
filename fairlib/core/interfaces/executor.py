# <NOT_REVIEWED>
"""Abstract interface for a tool-executing component (AbstractToolExecutor).

The executor is the seam between the planner and the typed tool contract;
AbstractToolExecutor states how it converts a planner's tool_input and
dispatches a turn's calls.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Sequence, cast

from fairlib.core.errors import (
    CapabilityAttenuationError,
    ConfigurationError,
    FairlibError,
    ToolInvocationError,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.tools import (
    AbstractToolRegistry,
    SideEffect,
    ToolOutput,
    ToolRunContext,
)
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Action
from fairlib.core.security_context import _is_security_refusal

if TYPE_CHECKING:
    from fairlib.core.interfaces.security import AbstractSecurityManager


@dataclass(frozen=True)
class ToolCallResult:
    """The outcome of one tool call within a batch, in original call order.

    A batch never raises for an individual call's failure: a failed call is a
    result with succeeded False whose error carries the typed
    ToolInvocationError, so one call's failure cannot abort another and the
    returned list stays aligned 1:1 with the input calls.

    The observation is the rendered string the model reads; output is the
    typed value it was rendered from. ToolCallPostEvent carries both, so a
    caller or a subscriber that needs the tool's result reads output and
    never parses the observation.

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
        output: The ToolOutput the call returned, an instance of the tool's
            output_schema (validated in the parent when the call ran in a
            child), from which the observation was rendered; it is whole when
            the observation is cut to the executor's cap. Set when succeeded
            is True, None when it is False; the pairing is checked at
            construction, so an executor cannot report a success without
            the value it succeeded with.

    A call refused for security settles like any failed call, with the
    refusal as its error's __cause__; security_refusal reads it. That is a
    CapabilityAttenuationError (a manager bound wider than the bag already
    bound, a nested agent's refusal, a worker bag wider than its parent),
    or the ConfigurationError a security manager's bag answer was refused
    with (a read that raised or answered something other than a
    CapabilityBag, or a method the manager holds that is not callable),
    wherever the dispatch or the tool read it.
    """

    tool_name: str
    observation: str
    succeeded: bool
    side_effect: SideEffect
    error: Optional[ToolInvocationError] = None
    call_id: Optional[str] = None
    output: Optional[ToolOutput] = None

    def __post_init__(self) -> None:
        if self.succeeded:
            if not exact_isinstance(self.output, ToolOutput):
                raise ConfigurationError(
                    "A succeeded ToolCallResult carries the call's ToolOutput "
                    f"as output, not a {type_name(self.output)}."
                )
        elif self.output is not None:
            raise ConfigurationError(
                "A failed ToolCallResult carries no output; it carries a "
                f"{type_name(self.output)}."
            )

    @property
    def security_refusal(self) -> Optional[ConfigurationError]:
        """The security refusal this call was refused with, else None.

        It is the error's __cause__ when that is a CapabilityAttenuationError
        by its real type, or a ConfigurationError the typed bag reader
        raised for this call, or the executor settled for it from the
        dispatch's refused security snapshot, read by identity, so a
        ConfigurationError the tool raises for itself is not one. An agent
        loop that dispatches through aexecute_batch raises it before it
        renders any observation of the batch, so the refusal never reaches
        the model or memory.
        """
        if self.error is None:
            return None
        cause = self.error.__cause__
        if exact_isinstance(cause, ConfigurationError):
            refusal = cast(ConfigurationError, cause)
            if exact_isinstance(
                refusal, CapabilityAttenuationError
            ) or _is_security_refusal(refusal):
                return refusal
        return None


class AbstractToolExecutor(ABC):
    """
    An abstract interface for a class that executes tools, decoupling the
    agent's decision-making from how a tool is run (local, sandboxed, remote).

    The executor receives the planner's raw tool_input (a dict, an
    already-built model, or JSON text), converts it to the target tool's
    input schema, awaits the tool, and returns the rendered observation
    string. Execution is async only: the agent loop awaits it, and tools are
    async by contract.

    Conversion never dispatches input the schema rejects, never drops or
    picks from what the model wrote, and never guesses where a value ends.
    Every value is validated once by validate_tool_input
    (fairlib.core.tool_input_schema): a dict, an already-built model of any
    class, the tool's own included (read under its wire keys; one that
    holds no dict is refused), and a string holding exactly one JSON object
    (read by read_json_strict, the reader validate_tool_input uses), which
    takes the same path as that object sent as a dict. The value is read as
    its wire dump in the input language (text; dict, list, tuple, set,
    frozenset and deque with their subclasses read as their base; models and
    dataclasses as their fields; enum members; IPv4Network and IPv6Network;
    non-iterable values); any other iterable is refused by its type; the
    result is validated once and the tool receives that validated instance.
    Pydantic validates with extra="forbid" at validation time, so a key the
    schema does not declare
    is refused at any depth, named by its dotted path in a
    ToolInputValidationError before the tool runs; a schema that declares
    extra="allow" validates with its declared configuration, declaring
    extra at every level, and the tool decides on the other keys. A union
    takes an input when one of its members does. A StringInput schema takes
    an object without the input key, or a model holding no dict, as JSON
    text in input, since it is its payload; the same object sent as a dict
    or as JSON text reads alike. A blank string is a no-argument call for a
    schema with no required field and is refused for any other schema.

    Any other string is refused, for every schema, StringInput included:
    bare text, field=value text, a markdown fence, text before or after the
    object, a JSON string literal, or any other JSON value.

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
    executor's behalf. An emitting executor puts on each ToolCallPostEvent
    the outcome its ToolCallResult holds: succeeded, the observation, the
    error, and, for a call that succeeded, a defensive copy of output (the
    event refuses a succeeded call without a ToolOutput and a failed call
    with one).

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

    def start_run(self, context: ToolRunContext) -> None:
        """Start an agent run: call on_run_start on every registered tool, in registration order.

        SimpleAgent calls it once at the start of each run, before the
        run's first model call; an agent class with a loop of its own calls
        it at the start of each of its runs. The default walks
        tool_registry.get_all_tools(). A FairlibError a tool raises
        propagates; any other exception is wrapped with
        ToolInvocationError.wrap under the tool's registered name, and the
        tools after it are not started.

        Raises:
            ToolInvocationError: when a tool's on_run_start raises an
                exception that is not a FairlibError.
        """
        for tool_name, tool in self.tool_registry.get_all_tools().items():
            try:
                tool.on_run_start(context)
            except FairlibError:
                raise
            except Exception as exc:
                raise ToolInvocationError.wrap(tool_name, exc) from exc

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
                schema does not declare, a string that is not one JSON
                object, a blank input, or a value validation refuses), security
                validation rejects the input, or the tool itself fails. The
                error carries the tool name so the agent loop can route on it
                without parsing the observation string.
            CapabilityAttenuationError: the call was refused because the
                effective security manager's bag is wider than the enclosing
                scope's (or a nested agent or worker delegation was refused
                the same way); the call settles first, then this is raised
                typed, never as a ToolInvocationError.
            ConfigurationError: the call was refused because a security
                manager's bag answer was refused (see ToolCallResult),
                wherever the dispatch or the tool read it; raised the same
                way.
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
        another call and never raises across the batch boundary. A call
        refused for security (a CapabilityAttenuationError, or a refused
        bag answer; see ToolCallResult) settles the same way, as a failed
        result whose error's __cause__ is the refusal (read as
        ToolCallResult.security_refusal); the executor never raises it across
        the batch boundary, and the agent loop raises it. An implementer
        settles a refused bag answer by passing on, as that cause and
        unchanged, the exception the manager's check_* method or the bag
        read raised: a copy of it, or the result of reading the bag
        directly, is not recognized as a security refusal and would reach
        the model as an observation. Each result
        copies its call's call_id, and a succeeded result carries as output
        the ToolOutput its observation was rendered from. An implementer reads each tool's member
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
