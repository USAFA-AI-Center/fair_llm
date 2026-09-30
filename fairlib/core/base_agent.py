"""BaseAgent, the abstract contract every concrete agent implements."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Optional, Sized, Union

from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InvalidAgentInputError,
)
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.trace import AbstractAgentRunTrace
from fairlib.core.limits import exception_text, type_name
from fairlib.core.message import Message
from fairlib.core.trace import TraceRecorder


def _read_foreign_checkpoint(checkpoint: AbstractCheckpoint) -> AgentCheckpoint:
    """Read a checkpoint fairlib did not write through its own to_dict.

    The checkpoint's methods are plugin code, so a to_dict that raises or
    hands back something that is not a checkpoint payload is reported as a
    ConfigurationError rather than by whatever the plugin raised.
    """
    try:
        return AgentCheckpoint.from_dict(checkpoint.to_dict())
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"The {type_name(checkpoint)} checkpoint could not be read: "
            f"{exception_text(exc)}"
        ) from exc


class BaseAgent(ABC):
    """Abstract base for agents: arun is the entry point, plus tracing and checkpoint helpers."""

    # The value set on this agent, or None while unset; role_description
    # reads it, and falls back to _default_role_description when unset.
    _role_description: Optional[str] = None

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
        """

        events = getattr(self, "events", None)
        if events is None:
            raise ConfigurationError(
                "arun_with_trace requires the agent to expose an event bus at self.events."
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
            history_length=self._checkpoint_history_length(),
            metadata=dict(metadata or {}),
        )
        checkpoints = getattr(self, "_checkpoints", None)
        if checkpoints is None:
            setattr(self, "_checkpoints", [checkpoint])
        else:
            checkpoints.append(checkpoint)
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

    def _checkpoint_history_length(self) -> int:
        memory = getattr(self, "memory", None)
        history = getattr(memory, "history", None)
        if isinstance(history, list):
            return len(history)
        get_history = getattr(memory, "get_history", None)
        if callable(get_history):
            messages = get_history()
            if isinstance(messages, Sized):
                return len(messages)
        raise ConfigurationError(
            "agent.memory does not expose history for checkpointing."
        )

    def _truncate_history_to(self, history_length: int) -> None:
        if history_length < 0:
            raise InvalidAgentInputError(
                "checkpoint history_length must be non-negative."
            )
        memory = getattr(self, "memory", None)
        history = getattr(memory, "history", None)
        if isinstance(history, list):
            del history[history_length:]
            checker = getattr(memory, "_check_pinning_threshold", None)
            if callable(checker):
                checker()
            return
        raise ConfigurationError("agent.memory does not expose a mutable history list.")

    @abstractmethod
    async def arun(
        self, user_input: Union[str, Message], *, resume: bool = False
    ) -> str:
        """Run the agent's reasoning loop on one user turn.

        Args:
            user_input: A plain string, or a pre-built Message with role="user"
                when the caller wants to attach importance or metadata to the
                turn before it enters memory.
            resume: Continue restored conversation state without adding a new
                user turn. Agents without resume behavior may ignore this flag.

        Returns:
            The agent's final response text.
        """
        pass
