# <NOT_REVIEWED>
import abc
from typing import TYPE_CHECKING, List, Optional, Union

from fairlib.core.errors import PromptConfigurationUnsupportedError
from fairlib.core.message import (
    FinalAnswer,
    Message,
    ToolCallBatch,
    observation_text,
)

if TYPE_CHECKING:
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.prompts.models import PromptCapture, PromptContent
    from fairlib.core.tool_registry import ToolRegistry


class AbstractPlanner(abc.ABC):
    """
    An abstract interface for an agent's planner component.

    The planner analyzes the conversation history and decides the next step:
    what the agent thinks, which tools it calls next, or whether the task is
    complete and a final answer can be given.

    Concrete planners may raise PlannerParseError from plan and aplan when
    the LLM response contains nothing usable, so the agent loop can route to
    a retry path rather than treating garbage as a valid plan step.

    A planner carries the Usage of the model call that produced a step on
    the step it returns (ToolCallBatch.usage, FinalAnswer.usage) and on a
    PlannerParseError it raises. The agent loop judges the step by it: a
    step whose model call reports done_reason LENGTH is refused when it
    would call tools, never dispatched, because its last value runs to
    where the model was stopped; the agent's length-retry path asks again.
    A final answer cut off the same way is not complete either: with the
    agent's length-retry policy on it is re-planned at a larger budget, and
    with the policy off it is returned and TruncatedFinalAnswerEvent fires.
    A planner also carries the reply text it parsed a step from
    (ToolCallBatch.raw_text, FinalAnswer.raw_text), which a refusal of the
    step quotes. A step with no usage cannot be judged, so an adapter whose
    stream reports no usage leaves a cut step undetected.

    A planner that opens a PLANNER stream states the wire format it asked
    the model for on the stream's start event (ModelStreamStartEvent
    reply_format), so a consumer chooses that stream's filter from the
    event; a planner that states none leaves the consumer to print the
    returned answer.

    A class named in an agent document is built as cls(llm, tool_registry),
    with reply_format= and max_actions_per_turn= only when the document
    records them, and is refused with ConfigurationError when it cannot take
    them.
    """

    @property
    def llm(self) -> Optional["ChatModel"]:
        """The chat model this planner uses for plan steps, if any.

        When present, SimpleAgent requires the same object as its own llm
        so planner steps, validator rewrites, and adapter events share one
        model. None means the planner exposes no model; planners without
        one can keep this default.

        This default is read-only; planners that own a model override this
        property, adding a setter if their model may be swapped.
        """
        return None

    @property
    def tool_registry(self) -> Optional["ToolRegistry"]:
        """The registry whose tool catalog this planner offers the model.

        When present, the executor paired with this planner must dispatch
        through the same registry object. None means the planner offers no
        tools; planners without a catalog can keep this default.

        This default is read-only; planners that offer tools override this
        property, adding a setter if their catalog may be swapped.
        """
        return None

    @property
    def max_actions_per_turn(self) -> Optional[int]:
        """The most tool calls one reply of this planner holds, or None for no bound.

        It is the one place the count is declared. SimpleAgent takes a
        stated count as its per-turn ceiling, and refuses with
        ConfigurationError, whenever the planner is installed, a count that
        is not an exact int of at least 1 or that is above
        limits.agent.max_actions_per_turn_ceiling when that limit is set.
        None states no bound: an agent over such a planner bounds its turns
        only by that limit. SimpleAgent reads it once, when the planner is
        installed; a count the planner changes afterwards does not reach the
        agent.

        A planner class that AgentFactory loads takes a stated count back as
        the constructor keyword max_actions_per_turn, and a reply format its
        capture reports (PromptCapture.reply_format) as the keyword
        reply_format.

        This default is read-only and states no bound; a planner that reads
        several calls from one reply overrides it with that count.
        """
        return None

    @abc.abstractmethod
    def plan(
        self, messages: List[Message], user_input: Optional[str] = None, **kwargs
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """
        Synchronously determines the next step for the agent.

        Args:
            messages: What the model reads: the conversation history, in
                order. On the first step of a run it ends with the run's
                request as a user turn, and a request rewritten for that step
                follows it as the last user turn; a run that continues a saved
                turn passes that turn as it stands. A planner renders messages
                and never appends user_input after them.
            user_input: The text of the run's request on the first step of a
                run (the rewrite's text when the request was rewritten), or
                None on a continuation step, a mid-run step driven by an
                observation already in messages. It tells a first step from a
                continuation; the request itself is read from messages. None is
                the one continuation signal; an empty string is never used.
            **kwargs: Implementation-specific arguments. Two keys are part of
                the agent contract: step, the agent loop step, and
                generation_options, a mapping of provider-neutral generation
                options for this call (temperature, top_p, max_tokens, stop,
                seed, ...) that the planner forwards to the model, each
                adapter aliasing the names onto its own request.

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
        Asynchronously determines the next step for the agent. Preferred over
        plan in asyncio applications so the event loop is not blocked.

        Args:
            messages: What the model reads: the conversation history, in
                order. On the first step of a run it ends with the run's
                request as a user turn, and a request rewritten for that step
                follows it as the last user turn; a run that continues a saved
                turn passes that turn as it stands. A planner renders messages
                and never appends user_input after them.
            user_input: The text of the run's request on the first step of a
                run (the rewrite's text when the request was rewritten), or
                None on a continuation step, a mid-run step driven by an
                observation already in messages. It tells a first step from a
                continuation; the request itself is read from messages. None is
                the one continuation signal; an empty string is never used.
            **kwargs: Implementation-specific arguments. Two keys are part of
                the agent contract: step, the agent loop step, and
                generation_options, a mapping of provider-neutral generation
                options for this call (temperature, top_p, max_tokens, stop,
                seed, ...) that the planner forwards to the model, each
                adapter aliasing the names onto its own request.

        Returns:
            A FinalAnswer if the task is complete, or a ToolCallBatch carrying
            the turn's ordered tool calls under one Thought. A single-action
            turn is a batch of one; there is no separate single-call shape.
        """
        ...

    def bind_event_bus(self, bus: "AgentEventBus") -> None:
        """Optional hook to observe the planner on a shared event bus.

        Concrete planners that emit events (parse-error events, for example)
        override this to capture the bus. The default is a no-op so a planner
        without event support still satisfies the contract and the agent can
        bind unconditionally. A planner serves one agent, so binding replaces
        the bus bound before; only the chat model, which agents share, adds a
        bus beside those already bound.
        """

    def capture_prompt_configuration(self) -> "PromptCapture":
        """Return structured prompt content for agent config export.

        A planner with no prompt configuration refuses with
        PromptConfigurationUnsupportedError (the default); any other
        ConfigurationError means its configuration cannot be captured.
        """
        raise PromptConfigurationUnsupportedError(
            "Planner does not support prompt configuration capture."
        )

    def apply_prompt_configuration(self, content: "PromptContent") -> None:
        """Apply loadable prompt content onto this planner.

        A planner with no prompt configuration refuses with
        PromptConfigurationUnsupportedError (the default).
        """
        raise PromptConfigurationUnsupportedError(
            "Planner does not support prompt configuration apply."
        )

    @abc.abstractmethod
    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Render a plan step into the memory format this planner's parser
        can round-trip.

        The agent calls this after a successful plan step to write an
        assistant-role entry to memory. Every concrete planner owns its own
        memory serialization, so agents never need to know which concrete
        planner is in use.

        The returned Message has role "assistant", and its content parses
        cleanly under the same planner's aplan on the next turn. For a
        FinalAnswer step the content may still carry scaffolding so the
        planner's prompt examples and the stored history stay consistent;
        the FinalAnswer text itself is returned separately to the agent's
        caller. The validator retry path may hand this method a
        framework-constructed FinalAnswer that did not pass through this
        planner's parser, so the FinalAnswer arm must not assume its text
        came from plan.

        Args:
            step: What aplan returned - a ToolCallBatch or a FinalAnswer. A
                batch's actions carry the call ids fairlib minted, and a
                refused input that is not JSON data is replaced by an object
                naming its type. The planner serializes all of a batch's
                actions in the one assistant message so the turn round-trips
                through its parser; a batch of one serializes as the planner's
                single-call format. A planner that writes a ToolCallBlock for
                an action keys it by the action's provider_call_id, or by its
                call_id when provider_call_id is None or empty.

        Returns:
            A single assistant-role Message ready to add to memory.
        """
        ...

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: Optional[str] = None
    ) -> Message:
        """Render one tool result into the memory format this planner expects.

        The agent calls this once per tool call, in original call order, so
        the planner that defines the prompt also defines how results read
        back in history. The default is concrete so a planner that keeps the
        standard stored shape overrides nothing.

        The agent writes the returned message's provenance when it commits it,
        so an implementer writes none. Whoever commits the returned message
        sets Provenance.OBSERVATION on it; a user-role message committed
        without it is read as the request. The
        default shape is a role "user" message whose content is the framework
        observation block observation_text builds: the result between an
        opening <observation tool="NAME"> line and a closing </observation>
        line, so the model sees which tool spoke and where its output ends, in
        a single call and in a batch alike. It is a user turn
        in position, the one shape every provider carries. A planner that
        overrides this method and keeps the text shape builds its content
        with observation_text. The agent checks the returned message when it
        commits it and refuses any other shape with ConfigurationError naming
        the planner.

        A planner may instead return Message.tool_result(call_id, result),
        keyed by call_id, with the raw result as its text, only when the model
        declares tool_results in its capabilities (read for each decision, never
        cached) and the planner's
        format_turn_for_memory put the matching ToolCallBlock on the assistant
        turn it answers; tool_turn_violation states that rule.

        A request the planner composes joins adjacent user turns (an
        observation and the continuation after it, say) with
        coalesce_user_turns, as PromptBuilder.build_message_list does, so a
        strict chat template never sees two user turns in a row.

        Args:
            tool_name: The tool that produced the result.
            observation: The result text, including any appended guidance
                such as a schema hint on a validation failure.
            call_id: The id this result answers on the wire: the
                provider_call_id of the Action that produced it when the
                planner set one that is not empty, else the call id fairlib
                minted for the call. The default role "user" shape does not
                use it; a native planner override emits a role "tool" message
                keyed by it, matching the ToolCallBlock its
                format_turn_for_memory wrote for the same Action.

        Returns:
            A single observation Message ready to add to memory.
        """
        # tool_call_id is meaningful only on a role "tool" message, so the
        # default role "user" shape does not carry it; call_id is accepted
        # for a uniform signature across planners.
        return Message.user(observation_text(tool_name, observation))
