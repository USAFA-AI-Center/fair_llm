# fairlib/core/interfaces/planner.py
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
    """Decides an agent's next step from the conversation it reads.

    Declare model_needs and implement aplan, render_step and render_observation.
    aplan raises PlannerParseError when a reply holds nothing usable, its message
    the correction the model reads, stating in the format's own terms what the
    reply must be, and lets a DegradedResponse through unchanged. Put the model
    call's Usage on every step and PlannerParseError, and the parsed reply text
    on the step (raw_text). Handle every name validate_tool_name admits, or refuse
    one the format cannot write with ConfigurationError naming the tool when the
    prompt is prepared. Join adjacent user turns with coalesce_user_turns. Read a
    Provenance.SUMMARY turn, in either role, as history, never as a step of your
    own, and a Provenance.CONTEXT turn just before the request as part of the
    request's turn, never the request itself. An agent document's class is built
    as cls(llm, tool_registry) with its keywords.
    """

    @property
    def llm(self) -> Optional["ChatModel"]:
        """The chat model this planner's steps run on, or None, the default.

        An agent requires it to be its own llm. A planner that owns a model
        overrides this read-only property, with a setter if the model may change.
        """
        return None

    @property
    def tool_registry(self) -> Optional["ToolRegistry"]:
        """The registry whose tool catalog this planner offers, or None, the default.

        The paired executor must dispatch through the same registry object. A planner
        that offers tools overrides this read-only property, a setter optional.
        """
        return None

    @property
    def max_actions_per_turn(self) -> Optional[int]:
        """The most tool calls one reply of this planner holds, or None for no bound.

        State an exact int of at least 1, not above
        limits.agent.max_actions_per_turn_ceiling when that limit is set, and at
        least the calls of every step the agent's history holds: an agent refuses
        any other with ConfigurationError and reads the count once, when the
        planner is installed. A planner class AgentFactory loads takes a count
        back as the constructor keyword max_actions_per_turn. The default is
        read-only and states no bound.
        """
        return None

    model_needs: ModelNeeds
    """What the planner requires of its model, declared by every planner.

    A planner that needs only plain text declares ModelNeeds(). An agent refuses
    a model that does not declare these needs.
    """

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

        messages is what the model reads, in order, read-only. request is the run's
        request as a user Message (or its rewrite) on the step that answers it, then
        the last user turn of messages, never appended; None on a continuation step,
        which answers what messages hold. Forward generation_options to the model.
        """
        ...

    def bind_event_bus(self, events: Optional["AgentEventBus"]) -> None:
        """Send this planner's own events to events, replacing any bus; None detaches.

        It does no I/O. A planner with no events of its own keeps this no-op default.
        """

    def capture_prompt_configuration(self) -> "PromptCapture":
        """Return structured prompt content for agent config export; it does no I/O.

        A planner with no prompt configuration refuses with
        PromptConfigurationUnsupportedError (the default); any other
        ConfigurationError means its configuration cannot be captured.
        """
        raise PromptConfigurationUnsupportedError(
            "Planner does not support prompt configuration capture."
        )

    def apply_prompt_configuration(self, content: "PromptContent") -> None:
        """Apply loadable prompt content onto this planner; it does no I/O.

        A planner with no prompt configuration refuses with
        PromptConfigurationUnsupportedError (the default).
        """
        raise PromptConfigurationUnsupportedError(
            "Planner does not support prompt configuration apply."
        )

    def stream_filter(self) -> Optional["AbstractStreamFilter"]:
        """The filter recovering the answer text from this planner's streamed replies.

        A planner that streams its model calls passes it to consume_model_stream.
        Return a fresh AbstractStreamFilter per call, from the configuration alone,
        with no I/O or event: fed any split of a reply and finished, it gives the
        answer aplan reads from it, nothing for a tool call; None states no answer.
        """
        return None

    @abc.abstractmethod
    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        """Render a stored step as the assistant turn this planner's aplan reads back.

        It is called at commit and on every read of the view, so it is pure: a
        function of the step and the configuration, with no I/O, event or state
        written. All of a batch's actions go in the one turn, a ToolCallBlock keyed
        by provider_call_id, or call_id when that is empty, for any step fairlib
        built too and any batch of at most max_actions_per_turn calls.
        """
        ...

    @abc.abstractmethod
    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        """Render one stored tool result's text as the turn that answers its call.

        It is called per call, in call order, at commit and on every read of the view,
        and is pure, as render_step is; fairlib writes the provenance and the media.
        call_id is the Action's provider_call_id, else the id fairlib minted. Return
        a role "user" Message (fairlib's block is observation_text), or, only when the
        model declares tool_results and render_step wrote the matching ToolCallBlock,
        Message.tool_result(call_id, ...) as tool_turn_violation states.
        """
        ...
