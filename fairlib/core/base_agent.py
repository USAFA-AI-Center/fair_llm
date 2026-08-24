"""
This module defines the abstract base class for all agents in the FAIR-LLM
framework. It establishes the fundamental contract that all concrete agent
implementations must follow.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError, InvalidAgentInputError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.prompt_snapshot import AbstractPromptRunSnapshot
from fairlib.core.interfaces.trace import AbstractAgentRunTrace
from fairlib.core.message import Message
from fairlib.core.trace import TraceRecorder


class BaseAgent(ABC):
    """
    The abstract blueprint for an agent.

    This class is not meant to be instantiated directly. Instead, it should be
    inherited by concrete agent classes (e.g., SimpleAgent). Its purpose is to
    ensure that any agent created within the framework has a consistent,
    predictable structure and entry point.

    By defining an abstract arun method, we guarantee that every agent has a
    primary method for execution, which will contain its fairlib.core.reasoning loop
    (like a ReAct cycle, a plan-and-execute strategy, etc.).
    """

    # The role_description is a helpful attribute that can be used in
    # multi-agent systems to help a manager agent understand the capabilities
    # of its workers. It's good practice to set this on concrete agent instances.
    role_description: str = "An AI agent."
    last_trace: Optional[AbstractAgentRunTrace] = None
    last_prompt_snapshot: Optional[AbstractPromptRunSnapshot] = None

    async def arun_with_prompt_snapshot(
        self,
        user_input: Union[str, Message],
        *,
        snapshot_metadata: Optional[Mapping[str, Any]] = None,
        **arun_kwargs: Any,
    ) -> AbstractPromptRunSnapshot:
        """Run the agent and return a prompt-configuration snapshot for the run.

        Captures the prompt surface at run start (before arun) so the artifact
        records the configuration that shaped the run. On failure the snapshot is
        stored on last_prompt_snapshot and the original exception is re-raised.
        """
        from fairlib.modules.agent.prompt_snapshot_export import export_prompt_snapshot

        self.last_prompt_snapshot = export_prompt_snapshot(
            self, metadata=dict(snapshot_metadata or {})
        )
        try:
            await self.arun(user_input, **arun_kwargs)
        except Exception:
            raise
        return self.last_prompt_snapshot

    async def arun_with_trace(
        self,
        user_input: Union[str, Message],
        *,
        trace_metadata: Optional[Mapping[str, Any]] = None,
        **arun_kwargs: Any,
    ) -> AbstractAgentRunTrace:
        """Run the agent and return a structured trace for the run.

        Any concrete agent that exposes an AbstractEventBus at self.events can use
        this entry point. The trace recorder subscribes to that bus for the
        duration of the call. arun behavior is unchanged. On failure, the trace is
        stored on last_trace and the original typed exception is re-raised.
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
        except Exception as exc:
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
        """Create a lightweight checkpoint anchored to the memory position.

        The checkpoint stores only the current history length. It does not copy
        messages. Calling load_state() later rewinds by truncating the agent's
        instance-scoped memory list back to that position.
        """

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
            return len(get_history())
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
    async def arun(self, user_input: Union[str, Message]) -> str:
        """
        The primary asynchronous entry point for running the agent's logic.

        This method must be implemented by any concrete subclass. It should
        contain the agent's fairlib.core.reasoning and action loop.

        Args:
            user_input: Either a plain string (the simple case - the agent
                        constructs a default user Message internally) or a
                        pre-built Message with role="user". Passing a Message
                        lets the caller attach Message.importance="pinned" or
                        Message.metadata to the user turn before it enters
                        memory; both fields then survive summarization in
                        SummarizingMemory.

        Returns:
            A string containing the final response from the agent after it has
            completed its task.
        """
        pass
