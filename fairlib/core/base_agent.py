# <NOT_REVIEWED>
"""BaseAgent, the abstract contract every concrete agent implements."""

import functools
import inspect
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Tuple, Union

from fairlib.core.checkpoint import AgentCheckpoint, _agent_checkpoint_from_members
from fairlib.core.errors import (
    ConfigurationError,
    InvalidAgentInputError,
)
from fairlib.core.generation_options import generation_options_scope
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.trace import AbstractAgentRunTrace
from fairlib.core.limits import exact_isinstance, exact_str, exception_text, type_name
from fairlib.core.message import Message
from fairlib.core.trace import TraceRecorder


def _read_foreign_checkpoint(checkpoint: AbstractCheckpoint) -> AgentCheckpoint:
    """Read a checkpoint fairlib did not build through its declared read members.

    Its methods are plugin code, so it is never read through its to_dict: the
    members pass AbstractCheckpoint.checked_read_members, and a missing or
    mistyped one, or a read that raises, is a ConfigurationError rather than
    whatever the plugin raised.
    """
    return _agent_checkpoint_from_members(checkpoint)


def _agent_memory(agent: "BaseAgent") -> AbstractMemory:
    """Return the agent's memory, refusing one that is not an AbstractMemory.

    Raises:
        ConfigurationError: When agent.memory is missing or is not an
            AbstractMemory, so its history cannot be read or replaced.
    """
    memory = getattr(agent, "memory", None)
    if not exact_isinstance(memory, AbstractMemory):
        raise ConfigurationError(
            f"agent.memory is {type_name(memory)}, not an AbstractMemory, so its "
            "history cannot be checkpointed, saved or restored."
        )
    return memory


def _stored_agent_history(agent: "BaseAgent") -> list[Message]:
    """Return the agent memory's stored_history, refusing a result that is not a list.

    Raises:
        ConfigurationError: When the memory is not an AbstractMemory, does
            not implement stored_history, or returns something else.
    """
    memory = _agent_memory(agent)
    history = memory.stored_history()
    if not exact_isinstance(history, list):
        raise ConfigurationError(
            f"{type_name(memory)}.stored_history returned {type_name(history)}; "
            "it returns a list of messages."
        )
    return history


def _generation_options_parameter(
    function: Callable[..., Any],
) -> Tuple[bool, Optional[int]]:
    """How a method takes a generation_options keyword.

    Returns whether it takes the keyword (by name or through **kwargs), and
    the position among the arguments after self when it may also be passed
    positionally, else None.

    Raises:
        ConfigurationError: When the function's signature cannot be read, so
            whether it takes the keyword is unknown.
    """
    try:
        parameters = list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"The signature of {exact_str(getattr(function, '__qualname__', '?'))} "
            f"cannot be read: {exception_text(exc)}"
        ) from exc
    takes = False
    position: Optional[int] = None
    for index, parameter in enumerate(parameters):
        if parameter.name == "generation_options":
            takes = True
            if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
                position = index - 1
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            takes = True
    return takes, position


def _run_in_generation_options_scope(arun: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a coroutine arun so its body runs inside the run's generation options scope.

    The keyword reaches the wrapped arun only when the caller passed it, so
    an arun taking **kwargs never sees a generation_options it was not
    given. A value passed by position is read from its position.
    """
    takes, position = _generation_options_parameter(arun)

    @functools.wraps(arun)
    async def wrapped(
        self: Any,
        *args: Any,
        generation_options: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        scoped = generation_options
        if scoped is None and position is not None and len(args) > position:
            scoped = args[position]
        with generation_options_scope(scoped):
            if takes and generation_options is not None:
                kwargs["generation_options"] = generation_options
            return await arun(self, *args, **kwargs)

    setattr(wrapped, "_fairlib_run_scope", True)
    return wrapped


class BaseAgent(ABC):
    """Abstract base for agents: arun is the entry point, plus tracing and checkpoint helpers.

    Every subclass's own coroutine arun runs inside generation_options_scope
    of the generation_options it is called with, whether or not it names
    that keyword: the class wraps it when the class is defined (the written
    signature is kept). The chat model applies the scope's options to every
    call the run causes, so a run's options reach the planner, delegated
    workers of any agent type, the summarizer and a tool that calls a model
    with no line of the agent reading them. An arun that is not a coroutine
    function is left as written.

    events is the bus the agent's run publishes on, set once on the agent;
    arun_with_trace records the run from it, so an agent that traces sets
    it. On an agent that does not, reading events or calling arun_with_trace
    raises ConfigurationError.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        arun = cls.__dict__.get("arun")
        if (
            arun is None
            or not inspect.iscoroutinefunction(arun)
            or getattr(arun, "_fairlib_run_scope", False) is True
        ):
            return
        setattr(cls, "arun", _run_in_generation_options_scope(arun))

    # The value set on this agent, or None while unset; role_description
    # reads it, and falls back to _default_role_description when unset.
    _role_description: Optional[str] = None

    # The checkpoints save_state recorded, oldest first; an agent that never
    # saved one holds this empty default.
    _checkpoints: Sequence[AbstractCheckpoint] = ()

    @property
    def checkpoints(self) -> Tuple[AbstractCheckpoint, ...]:
        """The checkpoints save_state recorded on this agent, oldest first."""
        return tuple(self._checkpoints)

    def replace_checkpoints(self, checkpoints: Iterable[AbstractCheckpoint]) -> None:
        """Replace the agent's recorded checkpoints with the given ones, oldest first.

        A session store restoring an agent calls it with the stored
        checkpoints, beside the memory's replace_history for the history.
        The sequence is read once into a tuple, so a later change to the
        caller's list does not reach the agent.

        Raises:
            ConfigurationError: Naming the position and the type, when an
                entry is not an AbstractCheckpoint; the agent keeps the
                checkpoints it had.
        """
        replaced = tuple(checkpoints)
        for index, checkpoint in enumerate(replaced):
            if not exact_isinstance(checkpoint, AbstractCheckpoint):
                raise ConfigurationError(
                    f"replace_checkpoints entry {index} is {type_name(checkpoint)}, "
                    "not an AbstractCheckpoint."
                )
        self._checkpoints = replaced

    @property
    def role_description(self) -> str:
        """The agent's description of itself, shown to a manager for a worker.

        A value set on the agent wins; unset (never set, or set to None), it
        is _default_role_description, which a concrete agent overrides to
        derive its own.
        """
        if self._role_description is not None:
            return self._role_description
        return self._default_role_description()

    @role_description.setter
    def role_description(self, value: Optional[str]) -> None:
        """Set the description; None returns it to the unset default."""
        self._role_description = value

    def _default_role_description(self) -> str:
        """The description an unset role_description reads as."""
        return "An AI agent."

    # The bus set on this agent, or None while unset; events reads it and
    # refuses while it is unset.
    _events: Optional[AbstractEventBus] = None

    @property
    def events(self) -> AbstractEventBus:
        """The event bus the agent's run publishes on, which arun_with_trace records.

        It is set once, to an AbstractEventBus: setting anything else, or a
        different bus when one is set, raises ConfigurationError and keeps
        the bus the agent had; setting the same bus again changes nothing.

        An unset bus is not a missing attribute: the read raises
        ConfigurationError, not AttributeError, so hasattr(agent, "events")
        and getattr(agent, "events", None) raise on an agent with no bus.

        Raises:
            ConfigurationError: When no bus is set on the agent.
        """
        if self._events is None:
            raise ConfigurationError(
                f"{type_name(self)} has no event bus: set agent.events to an "
                "AbstractEventBus before reading it or tracing a run."
            )
        return self._events

    @events.setter
    def events(self, bus: AbstractEventBus) -> None:
        """Set the agent's bus once; setting the same bus again changes nothing.

        The bus is set once because an agent binds its collaborators to it,
        and a second bus would leave them publishing where its subscribers
        no longer listen.

        Raises:
            ConfigurationError: When bus is not an AbstractEventBus, or when
                the agent already has a different bus; the agent keeps the
                bus it had.
        """
        if not exact_isinstance(bus, AbstractEventBus):
            raise ConfigurationError(
                f"agent.events must be an AbstractEventBus; got {type_name(bus)}."
            )
        if self._events is bus:
            return
        if self._events is not None:
            raise ConfigurationError(
                f"{type_name(self)} already has an event bus; its events is set "
                "once and cannot be replaced by another bus."
            )
        self._events = bus

    last_trace: Optional[AbstractAgentRunTrace] = None

    async def arun_with_trace(
        self,
        user_input: Union[str, Message],
        *,
        trace_metadata: Optional[Mapping[str, Any]] = None,
        **arun_kwargs: Any,
    ) -> AbstractAgentRunTrace:
        """Run the agent with a TraceRecorder subscribed to self.events and return the trace.

        The trace is also stored on last_trace. On failure, including the
        run's cancellation (a caller's deadline), the trace is stored and the
        original exception is re-raised, so the events recorded up to the
        failure stay readable from last_trace.

        Raises:
            ConfigurationError: When the agent has no event bus (events),
                before arun runs.
            InvalidAgentInputError: When user_input is a Message whose role
                is not user, before arun runs.
        """

        events = self.events
        if not exact_isinstance(events, AbstractEventBus):
            raise ConfigurationError(
                f"{type_name(self)}.events is {type_name(events)}, not an "
                "AbstractEventBus, so the run cannot be traced."
            )
        current_request = self._trace_input_text(user_input)
        recorder = TraceRecorder(events, metadata=dict(trace_metadata or {}))
        recorder.start()
        try:
            output = await self.arun(user_input, **arun_kwargs)
        except BaseException as exc:
            self.last_trace = recorder.finish(input_text=current_request, error=exc)
            raise
        self.last_trace = recorder.finish(input_text=current_request, output=output)
        return self.last_trace

    def _trace_input_text(self, user_input: Union[str, Message]) -> str:
        if isinstance(user_input, Message):
            if user_input.role != "user":
                raise InvalidAgentInputError(
                    f"Expected a user Message at the agent entry point, got role={user_input.role!r}."
                )
            return user_input.content
        return str(user_input)

    def save_state(
        self,
        path: str | Path | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractCheckpoint:
        """Record the current history length as a checkpoint; load_state truncates back to it."""

        checkpoint = AgentCheckpoint(
            history_length=len(_stored_agent_history(self)),
            metadata=dict(metadata or {}),
        )
        self._checkpoints = (*self._checkpoints, checkpoint)
        if path is not None:
            checkpoint.save(path)
        return checkpoint

    def load_state(
        self, checkpoint: AbstractCheckpoint | Mapping[str, Any] | str | Path
    ) -> AbstractCheckpoint:
        """Rewind this agent's memory to a saved checkpoint position."""

        if isinstance(checkpoint, (str, Path)):
            loaded = AgentCheckpoint.load(checkpoint)
        elif isinstance(checkpoint, AgentCheckpoint):
            loaded = checkpoint
        elif isinstance(checkpoint, AbstractCheckpoint):
            loaded = _read_foreign_checkpoint(checkpoint)
        else:
            loaded = AgentCheckpoint.from_dict(checkpoint)
        self._truncate_history_to(loaded.history_length)
        return loaded

    def _truncate_history_to(self, history_length: int) -> None:
        if history_length < 0:
            raise InvalidAgentInputError(
                "checkpoint history_length must be non-negative."
            )
        history = _stored_agent_history(self)
        _agent_memory(self).replace_history(history[:history_length])

    @abstractmethod
    async def arun(
        self,
        user_input: Union[str, Message],
        *,
        resume: bool = False,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Run the agent's reasoning loop on one user turn.

        An implementation whose loop dispatches tools through an
        AbstractToolExecutor calls its start_run once at the start of each
        run, resumed runs included, before the first model call (for example
        self.tool_executor.start_run(ToolRunContext(run_id=uuid4().hex))), so
        every registered tool starts its run-scoped state; SimpleAgent does.
        An implementation whose loop dispatches through aexecute_batch raises
        the first result's security_refusal (ToolCallResult) before it
        renders any observation of that batch, dispatching no retry after
        it, so a refused call never reaches the model or memory; SimpleAgent
        does.

        Args:
            user_input: A plain string, or a pre-built Message with role="user"
                when the caller wants to attach importance or metadata to the
                turn before it enters memory.
            resume: Continue restored conversation state without adding a new
                user turn. Agents without resume behavior may ignore this flag.
            generation_options: Provider-neutral generation options for every
                model call the run causes (max_tokens, temperature, top_p,
                stop, seed, ...). The class runs the body inside
                generation_options_scope, and the chat model applies the
                options under each call's own keywords, so an implementation
                reads nothing to carry them; a model that does not carry one
                of them refuses the call with ConfigurationError. None keeps
                the options of an enclosing run.

        Returns:
            The agent's final response text.
        """
        pass
