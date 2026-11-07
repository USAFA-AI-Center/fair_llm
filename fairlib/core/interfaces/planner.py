# <NOT_REVIEWED>
import abc
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

from fairlib.core.errors import PromptConfigurationUnsupportedError
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
from fairlib.core.types import ModelNeeds

if TYPE_CHECKING:
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.interfaces.streaming import AbstractStreamFilter
    from fairlib.core.prompts.models import PromptCapture, PromptContent
    from fairlib.core.tool_registry import ToolRegistry


class AbstractPlanner(abc.ABC):
    """
    An abstract interface for an agent's planner component.

    The planner analyzes the conversation history and decides the next step:
    what the agent thinks, which tools it calls next, or whether the task is
    complete and a final answer can be given.

    A concrete planner declares model_needs, a ModelNeeds stating what it
    requires of its model, and implements aplan, render_step and
    render_observation. A session log stores a step and an observation as
    what they are, and the planner reading the log renders them, so a
    history reads in the current planner's format; a stored step keeps no
    raw_text.

    Concrete planners may raise PlannerParseError from aplan when the LLM
    response contains nothing usable, so the agent loop can route to a retry
    path rather than treating garbage as a valid plan step. The message of a
    PlannerParseError is the correction the model reads on that retry: the
    agent frames it and adds nothing about a reply format, so the planner
    states in its own format's terms what the reply must be instead. A
    DegradedResponse the model raises passes through aplan unchanged: the
    planner neither catches it nor turns it into a PlannerParseError or a step.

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

    A planner handles every tool name the registry admits (validate_tool_name:
    one line, no surrounding whitespace, no lone surrogate, not final_answer),
    or refuses one its format cannot write with ConfigurationError, naming the
    tool, when it prepares its prompt.

    A request the planner composes joins adjacent user turns (an observation
    and the continuation after it, say) with coalesce_user_turns, as
    PromptBuilder.build_message_list does, so a strict chat template never
    sees two user turns in a row.

    The messages aplan reads may be a compacted view: a turn of
    Provenance.SUMMARY, in either role, stands for turns the log no longer
    reads, and the planner reads it as history, never as one of its own steps.

    A user turn of Provenance.CONTEXT just before the request is a context
    provider's contribution to this model request: it is part of the
    request's user turn, joined with it by coalesce_user_turns, and never
    the request itself.

    A class named in an agent document is built as cls(llm, tool_registry),
    with the keywords the document records, and is refused with
    ConfigurationError when it cannot take them.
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
        agent. A history renders through the planner reading it, so an agent
        also refuses with ConfigurationError, when the planner is installed
        and when a run starts, a planner stating fewer calls than a step its
        history holds; the session log is reset or forked first.

        A planner class that AgentFactory loads takes a stated count back as
        the constructor keyword max_actions_per_turn.

        This default is read-only and states no bound; a planner that reads
        several calls from one reply overrides it with that count.
        """
        return None

    # What the planner requires of its model; every planner declares it, and
    # one that reads and writes plain text declares ModelNeeds().
    model_needs: ModelNeeds

    @abc.abstractmethod
    async def aplan(
        self,
        messages: Sequence[Message],
        request: Optional[Message],
        *,
        step: int,
        generation_options: Mapping[str, Any],
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """Decide the next step: a FinalAnswer, or a ToolCallBatch of the turn's calls.

        messages is what the model reads, in order, and is read-only. request is
        the run's request as a user Message on the step that answers it (or the
        step's rewrite of it), then the last user turn of messages, so it is
        never appended. It is None on every continuation step, which answers
        what messages hold; with messages empty too there is nothing to answer.
        step is the agent loop step; generation_options are the call's
        provider-neutral options, which the planner forwards to its model.
        """
        ...

    def bind_event_bus(self, bus: "AgentEventBus") -> None:
        """Optional hook to observe the planner on a shared event bus.

        Concrete planners that emit events (parse-error events, for example)
        override this to capture the bus. The default is a no-op so a planner
        without event support still satisfies the contract and the agent can
        bind unconditionally. A planner serves one agent, so binding replaces
        the bus bound before, with no I/O; only the chat model, which agents
        share, adds a bus beside those already bound.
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

    def stream_filter(self) -> Optional["AbstractStreamFilter"]:
        """The filter that recovers the answer text from this planner's streamed replies.

        A planner that streams its model calls passes it to consume_model_stream,
        so a chat surface reads ModelStreamAnswerEvent and builds no filter. Return
        a fresh AbstractStreamFilter on every call, built from the planner's
        configuration alone, with no I/O and no event: fed any split of a reply and
        finished, it gives the final answer text aplan reads from that reply, and
        nothing for one that calls tools. None, the default, states that its replies
        hold no answer region to stream.
        """
        return None

    @abc.abstractmethod
    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        """Render a stored step as the assistant turn this planner's aplan reads back.

        fairlib calls it when the step is committed and on every read of the view, so
        it is pure: a function of the step and the planner's configuration, with no
        I/O, event or state written. All of a batch's actions go in the one turn, a
        ToolCallBlock keyed by provider_call_id, or call_id when that is empty; the
        step may be one fairlib built, such as a validator's rewrite. It renders every
        batch of at most max_actions_per_turn calls (any count when None).
        """
        ...

    @abc.abstractmethod
    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        """Render one stored tool result as the turn that answers its call.

        fairlib calls it per call, in call order, when the result is committed and on
        every read of the view, and writes the provenance itself; it is pure, as
        render_step is. call_id is the Action's provider_call_id when not empty, else
        the id fairlib minted. Return a role "user" Message (fairlib's block is
        observation_text), or, only when the model declares tool_results and
        render_step wrote the matching ToolCallBlock, Message.tool_result(call_id,
        ...) as tool_turn_violation states.
        """
        ...
