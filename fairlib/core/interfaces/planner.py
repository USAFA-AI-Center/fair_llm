import abc
from typing import TYPE_CHECKING, List, Optional, Union
from fairlib.core.message import (
    Message,
    OBSERVATION_MARKER_KEY,
    OBSERVATION_PREFIX,
    FinalAnswer,
    ToolCallBatch,
)

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus
    from fairlib.core.prompts.models import PromptCapture, PromptContent


class AbstractPlanner(abc.ABC):
    """
    An abstract interface for an agent's planner component.

    The Planner is the "brain" of the agent. Its primary responsibility is to
    analyze the current conversation history and decide on the next step. It
    determines what the agent should think and which tool it should use next,
    or whether the task is complete and a final answer can be given.

    Concrete planners may raise fairlib.core.errors.PlannerParseError from
    plan() / aplan() when the LLM response contains nothing usable, so the
    agent loop can route to a retry path rather than treating garbage as a
    valid plan step.
    """

    @abc.abstractmethod
    def plan(
        self, messages: List[Message], user_input: Optional[str] = None, **kwargs
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """
        Synchronously determines the next step for the agent.

        Args:
            messages: A list of Message objects representing the full
                      conversation history.
            user_input: The user's message for this turn, or None for a
                      continuation turn - a mid-run step driven by an
                      observation already in history. None is the one
                      continuation signal; an empty string is never used.
            **kwargs: Placeholder for additional implementation-specific arguments.

        Returns:
            A FinalAnswer if the task is complete, or a ToolCallBatch carrying
            the turn's ordered tool calls under one Thought. A single-action
            turn is a batch of one; there is no separate single-call shape.
        """
        ...

    @abc.abstractmethod
    async def aplan(
        self, messages: List[Message], user_input: Optional[str] = None, **kwargs
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """
        Asynchronously determines the next step for the agent.

        This is the asynchronous version of plan and should be preferred in
        asyncio applications to avoid blocking the event loop.

        Args:
            messages: A list of Message objects representing the full
                      conversation history.
            user_input: The user's message for this turn, or None for a
                      continuation turn - a mid-run step driven by an
                      observation already in history. None is the one
                      continuation signal; an empty string is never used.
            **kwargs: Placeholder for additional implementation-specific arguments.

        Returns:
            A FinalAnswer if the task is complete, or a ToolCallBatch carrying
            the turn's ordered tool calls under one Thought. A single-action
            turn is a batch of one; there is no separate single-call shape.
        """
        ...

    def bind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Optional hook to observe the planner on a shared event bus.

        Concrete planners that emit events (e.g. parse-error events)
        override this to capture the bus. The default is a no-op so a
        planner without event support still satisfies the contract, and
        the agent can bind unconditionally without a hasattr probe.
        """

    def capture_prompt_configuration(self) -> "PromptCapture":
        """Return structured prompt content for agent config export."""
        from fairlib.core.errors import ConfigurationError

        raise ConfigurationError(
            "Planner does not support prompt configuration capture."
        )

    def apply_prompt_configuration(self, content: "PromptContent") -> None:
        """Apply loadable prompt content onto this planner."""
        from fairlib.core.errors import ConfigurationError

        raise ConfigurationError(
            "Planner does not support prompt configuration apply."
        )

    @abc.abstractmethod
    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Render a plan step into the memory format this planner's parser
        can round-trip.

        The agent calls this after a successful plan step to write an
        assistant-role entry to memory. Every concrete planner owns its
        own memory serialization, so agents never need to know which
        concrete planner is in use.

        Round-trip invariant: this method receives exactly the shapes
        plan()/aplan() produce - a ToolCallBatch or a FinalAnswer. One
        caveat: the validator retry path may hand this method a
        framework-constructed FinalAnswer that did not round-trip through
        this planner's parser, so the FinalAnswer arm must not assume its
        text came from plan().

        Contract:
            - The returned Message must have role="assistant".
            - Its content must parse cleanly under the same planner's
              aplan() on the next turn (i.e. round-trip via the parser).
            - For a FinalAnswer step, the content may still carry scaffolding
              so the planner's prompt examples and the stored history stay
              consistent; the FinalAnswer text itself is returned separately
              to the agent's caller.

        Args:
            step: Exactly what aplan() returned - a ToolCallBatch or a
                FinalAnswer. The planner serializes all of a batch's actions
                in the one assistant message so the turn round-trips through
                its parser; a batch of one serializes exactly as the
                planner's single-call format always did.

        Returns:
            A single assistant-role Message ready to add to memory.
        """
        ...

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: Optional[str] = None
    ) -> Message:
        """Render one tool result into the memory format this planner expects.

        The agent calls this once per tool call, in original call order, so the
        planner that defines the prompt also defines how results read back in
        history. Concrete with a default so existing planners keep their
        current stored shape without overriding anything.

        Contract:
            - The returned Message carries the OBSERVATION_MARKER_KEY entry in
              its metadata. Memory sanitation and the summarization tail
              walk-back recognize observations STRUCTURALLY by that marker, so
              an override that drops it hides its observations from
              summarization in long sessions.
            - The default shape is a role="system" message whose content
              begins with the framework observation marker "Observation: "
              (trailing space included) - the shape every text planner's
              prompt teaches. The prefix alone, without the metadata marker,
              is also recognized, so saved histories that carry only the
              prefix stay recognizable. Planner-specific tagging goes after
              the marker.
            - A planner targeting a native tool-calling provider may instead
              return a role="tool" message keyed by call_id (stored in
              Message.tool_call_id) with the raw result as content, provided
              the metadata marker is present. The MAL adapters normalize
              role="tool" per provider; see each adapter's _prepare_messages.

        Args:
            tool_name: The tool that produced the result.
            observation: The result text, including any appended guidance such
                as a schema hint on a validation failure.
            call_id: The provider call id from the Action that produced this
                result, when the planner supplied one - copied from the
                provider's own structured tool-call identifier (e.g.
                Message.tool_calls[i]["id"] on the assistant turn), never
                parsed or derived from free-text model or tool content. The
                default role="system" shape does not use it; a native planner
                override emits a role="tool" message keyed by it.

        Returns:
            A single observation Message ready to add to memory.
        """
        # The default shape is role="system" text; tool_call_id is meaningful
        # only on a role="tool" message, so the default does not carry it (a
        # native planner's override does). call_id is accepted for a uniform
        # call signature across planners; the default shape does not use it.
        return Message(
            role="system",
            content=f"{OBSERVATION_PREFIX}{observation}",
            metadata={OBSERVATION_MARKER_KEY: True},
        )
