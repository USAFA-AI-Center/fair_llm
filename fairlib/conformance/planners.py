# <NOT_REVIEWED>
# fairlib/conformance/planners.py
"""The planner conformance suite.

The runner makes each check's subject over a scripted model that declares
everything and a registry holding MinimalTool; that subject answers the rows
that read a declaration. A check that plans builds its own bench: a fresh
planner from make, over a scripted model declaring only what the subject's
model_needs asks for, which keeps every request it is sent. Each reply the
bench scripts is the text the planner itself renders for a step with
render_step, which the contract says aplan reads back, so no row
knows the planner's format. The round-trip rows, the stored-step rows and
the compacted-view row write steps and observations to a SessionLog, as the
agent commits them, and read the turns a TranscriptView over the planner
renders; the compacted-view row compacts them through SessionLog.compact
first. That a planner does no I/O cannot be seen from outside it, so the
purity row claims only what it compares: renderings again, after a plan
step and by a second planner, the step it was given, and the bus.
"""

from __future__ import annotations

import copy
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

from fairlib.conformance._report import (
    ConformanceFinding,
    failed,
    not_applicable,
)
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    answered,
    bind_takes_a_bus_and_none,
    blew_the_bound,
    body_check,
    bound,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    quoted,
    splits,
    started_call,
    streamed,
    touch,
)
from fairlib.conformance._with_partners import (
    ANSWER,
    missed,
    partners_row,
    runs_with_partners,
)
from fairlib.conformance.partners import MinimalTool, ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    PlannerParseError,
    PromptConfigurationUnsupportedError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import CompactionFailedEvent, FairlibEvent, ToolCallPostEvent
from fairlib.core.generation_options import CALL_OPTION_NAMES
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.message import (
    Action,
    DoneReason,
    FinalAnswer,
    Message,
    Observation,
    Provenance,
    ThinkingBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    Usage,
    tool_turn_violation,
    with_context,
)
from fairlib.core.model_events import ModelEvent, ModelRequest
from fairlib.core.prompts.models import PromptCapture, PromptContent
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Compaction, record_from_dict
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelCapabilities, ModelNeeds, Taint

# The request every check that plans asks; distinct from any text a planner adds.
_REQUEST = "Please echo the word heliotrope."

# The answer a scripted reply states.
_ANSWER = "The word is heliotrope."

# A final answer the framework writes, as a validator's rewrite is: no reply of
# the planner's held it.
_FRAMEWORK_ANSWER = 'The word is "heliotrope".\nIt names {a flower}: a colour too.'

# The words a scripted batch echoes, one call each.
_WORDS = ("heliotrope", "amaranth")

# The result a scripted observation reports.
_RESULT = "heliotrope"

# The reply text a step the stored-step row gives was parsed from, which a
# stored step does not keep.
_REPLY = "The model's reply, as it was sent."

# The most calls the count row puts in one batch, so a planner stating a very
# large count is checked in bounded time.
_MOST_CALLS = 64

# The text a compacted view's summary turns state.
_SUMMARY = "Summary of earlier steps: the word was echoed twice."

# What a context provider contributes to the request in the context row.
_CONTEXT = "Project note: the word names a flower."

# Names the registry admits that a reply format may find hard to write.
_ADMITTED_NAMES = (
    "two words",
    "ns:echo",
    "it's",
    'say "hi"',
    "Thought: echo",
    "{echo}",
    "caf\u00e9",
)


@dataclass(frozen=True, kw_only=True)
class PlannerCase(ConformanceCase[AbstractPlanner]):
    """A planner to check.

    make returns a fresh planner over the chat model and tool registry it is
    given, called as make(llm, tool_registry), as an agent document builds a
    planner class; the planner class itself is a make. unreadable_reply is a
    reply text the planner cannot read, so the parse-error row can script it:
    the empty string by default. None declares a planner that reads every
    reply, and that row does not apply.
    """

    unreadable_reply: Optional[str] = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        reply = self.unreadable_reply
        if reply is not None and not exact_isinstance(reply, str):
            raise ConfigurationError(
                f"PlannerCase.unreadable_reply is a {type_name(reply)}; it is a "
                "str or None."
            )


class _Recorder(ScriptedAdapter):
    """A scripted model that keeps every request it is sent; script sets its replies."""

    def __init__(self, capabilities: ModelCapabilities) -> None:
        super().__init__([], capabilities=capabilities)
        self._replies = ScriptedAdapter([], capabilities=capabilities)
        self.requests: List[ModelRequest] = []

    def script(self, *replies: Union[Message, Exception]) -> None:
        self._replies = ScriptedAdapter(
            list(replies), capabilities=self.get_model_capabilities()
        )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """No reason when the record declares response_schema: it takes any schema."""
        if "response_schema" in self.get_model_capabilities().generation_options:
            return None
        return super().response_schema_refusal(schema)

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.requests.append(cast(ModelRequest, payload))
        replies = cast(
            AsyncGenerator[ModelEvent, None], self._replies.generate(payload)
        )
        async with aclosing(replies) as events:
            async for event in events:
                yield event


def _capabilities(needs: ModelNeeds, *, everything: bool = False) -> ModelCapabilities:
    """A scripted model's record: everything the vocabulary has, or just what needs asks."""
    return ModelCapabilities(
        streaming=True,
        tool_calling=everything or needs.tool_calling,
        max_context_window=None,
        generation_options=CALL_OPTION_NAMES
        if everything
        else needs.generation_options,
        tool_results=everything or needs.tool_results,
        max_stop_sequences=None,
        guaranteed_concurrent_calls=None,
    )


def _registry(tools: Sequence[AbstractTool]) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return registry


async def _arguments(case: PlannerCase) -> tuple:
    """The runner's model and registry: a model that declares everything, and MinimalTool."""
    model = ScriptedAdapter(
        [], capabilities=_capabilities(ModelNeeds(), everything=True)
    )
    return (ChatModel(model), _registry([MinimalTool()]))


@dataclass(frozen=True)
class _Bench:
    """A fresh planner, the model and registry make got, and the model's recorder."""

    planner: AbstractPlanner
    model: _Recorder
    llm: ChatModel
    registry: ToolRegistry


async def _needs(case: PlannerCase, subject: AbstractPlanner) -> ModelNeeds:
    """The subject's model_needs; ModelNeeds() when it is not one, which only its row judges."""
    needs = await touch(case, lambda: subject.model_needs)
    return needs if type(needs) is ModelNeeds else ModelNeeds()


async def _bench(
    case: PlannerCase,
    subject: AbstractPlanner,
    tools: Sequence[AbstractTool] = (),
) -> _Bench:
    model = _Recorder(_capabilities(await _needs(case, subject)))
    llm = ChatModel(model)
    registry = _registry(tools or [MinimalTool()])
    made = await answered(case, lambda: case.make(llm, registry))
    if not exact_isinstance(made, AbstractPlanner):
        shown = await touch(case, lambda: type_name(made))
        raise Wrong(f"make returned a {shown}, not an AbstractPlanner")
    return _Bench(cast(AbstractPlanner, made), model, llm, registry)


async def _rendered(
    case: PlannerCase, bench: _Bench, step: Union[ToolCallBatch, FinalAnswer]
) -> Message:
    """The planner's turn for step, as the agent commits it."""
    turn = await touch(case, lambda: bench.planner.render_step(step))
    if not exact_isinstance(turn, Message):
        shown = await touch(case, lambda: type_name(turn))
        raise Wrong(f"render_step returned a {shown}, not a Message")
    return cast(Message, turn)


async def _observation(
    case: PlannerCase, bench: _Bench, observation: str, call_id: str
) -> Message:
    """The planner's observation of a MinimalTool call, as it renders it."""
    message = await touch(
        case,
        lambda: bench.planner.render_observation(
            MinimalTool.name, observation, call_id
        ),
    )
    if not exact_isinstance(message, Message):
        shown = await touch(case, lambda: type_name(message))
        raise Wrong(f"render_observation returned a {shown}, not a Message")
    return cast(Message, message)


async def _observed(
    case: PlannerCase, bench: _Bench, observation: str, call_id: str
) -> Message:
    """The planner's observation of a MinimalTool call, stamped as the agent stamps it."""
    message = await _observation(case, bench, observation, call_id)
    return replace(message, provenance=Provenance.OBSERVATION)


def _committed(step: Union[ToolCallBatch, FinalAnswer]) -> List[Commit]:
    """step as the agent commits it: a batch with an observation of each call, an answer alone."""
    if exact_isinstance(step, FinalAnswer):
        return [Commit("step", step, taint=Taint.CLEAN)]
    batch = cast(ToolCallBatch, step)
    ids = tuple(cast(str, action.call_id) for action in batch.actions)
    return [
        Commit("step", batch, call_ids=ids, taint=Taint.CLEAN),
        *(
            Commit(
                "observation",
                Observation(action.tool_name, _RESULT),
                call_ids=(call_id,),
                taint=Taint.CLEAN,
            )
            for action, call_id in zip(batch.actions, ids)
        ),
    ]


async def _stored(
    case: PlannerCase, bench: _Bench, step: Union[ToolCallBatch, FinalAnswer]
) -> List[Message]:
    """The turns the planner renders after the request for step stored in a log.

    Each record is read back from the document it writes, as a store holds
    it, so the step keeps no raw_text and its tool inputs are JSON data.
    """
    log = SessionLog()
    request = Commit("user", Message.user(_REQUEST), taint=Taint.CLEAN)
    await bound(case, log.append([request]))
    records = [record_from_dict(commit.to_dict()) for commit in _committed(step)]
    await bound(case, log.append(records))
    view = await touch(case, lambda: list(TranscriptView(log, bench.planner).messages))
    return view[1:]


async def _stored_turn(
    case: PlannerCase, bench: _Bench, step: Union[ToolCallBatch, FinalAnswer]
) -> Message:
    """The planner's turn for step stored in a log, as the view renders it."""
    turns = await _stored(case, bench, step)
    if not turns:
        raise Wrong("the view of the stored step holds no turn for it")
    return turns[0]


async def _aplan(
    case: PlannerCase,
    bench: _Bench,
    messages: Sequence[Message],
    request: Optional[Message],
    step: int = 1,
) -> object:
    """What aplan gives over messages, awaited under the bound; what it raises propagates."""
    started = await started_call(
        case,
        lambda: bench.planner.aplan(
            list(messages), request, step=step, generation_options={}
        ),
    )
    if started is None:
        raise Wrong("aplan gave nothing to await")
    return await bound(case, started)


async def _step(
    case: PlannerCase,
    bench: _Bench,
    messages: Sequence[Message],
    request: Optional[Message],
    number: int = 1,
) -> Union[ToolCallBatch, FinalAnswer]:
    """The step aplan gives, which must be a ToolCallBatch or a FinalAnswer."""
    step = await _aplan(case, bench, messages, request, number)
    if not exact_isinstance(step, (ToolCallBatch, FinalAnswer)):
        shown = await touch(case, lambda: type_name(step))
        raise Wrong(f"aplan gave a {shown}, not a ToolCallBatch or a FinalAnswer")
    return cast(Union[ToolCallBatch, FinalAnswer], step)


def _echo(call_id: str = "c1", name: str = MinimalTool.name) -> ToolCallBatch:
    """A batch of one call, as aplan returns it once fairlib has minted the call id."""
    action = Action(name, {"input": "heliotrope"}, call_id=call_id)
    return ToolCallBatch(Thought("Echo the word."), (action,))


def _with_usage(message: Message, usage: Usage) -> Message:
    return replace(message, usage=usage)


def _usage(completion_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=11,
        completion_tokens=completion_tokens,
        done_reason=DoneReason.STOP,
    )


def _times_sent(model: _Recorder, text: str) -> List[int]:
    """How many times each model call's messages hold text."""
    return [
        sum(message.text.count(text) for message in request.messages)
        for request in model.requests
    ]


def _ill_formed(model: _Recorder) -> str:
    """How many model calls a step made, each well formed; Wrong naming one that is not."""
    if not model.requests:
        raise Wrong("aplan made no model call")
    for index, request in enumerate(model.requests, 1):
        roles = [message.role for message in request.messages]
        if any(a == b == "user" for a, b in zip(roles, roles[1:])):
            raise Wrong(f"model call {index} holds two user turns in a row")
        violation = tool_turn_violation(request.messages)
        if violation is not None:
            raise Wrong(f"model call {index} breaks a tool turn rule: {violation}")
    return "each model call is well formed"


async def _model_needs_is_a_model_needs(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    first = await touch(case, lambda: subject.model_needs)
    if type(first) is not ModelNeeds:
        shown = await touch(case, lambda: type_name(first))
        raise Wrong(f"model_needs is a {shown}, not a ModelNeeds")
    second = await touch(case, lambda: subject.model_needs)
    if type(second) is not ModelNeeds or second != first:
        raise Wrong("model_needs reads differently the second time")
    return f"model_needs read {first!r} twice"


async def _llm_and_registry_are_given(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    llm = await touch(case, lambda: bench.planner.llm)
    if llm is not None and llm is not bench.llm:
        raise Wrong("llm is neither None nor the chat model make was given")
    registry = await touch(case, lambda: bench.planner.tool_registry)
    if registry is not None and registry is not bench.registry:
        raise Wrong("tool_registry is neither None nor the registry make was given")
    return "llm and tool_registry are each None or what make was given"


async def _max_actions_is_a_count(case: PlannerCase, subject: AbstractPlanner) -> str:
    count = await touch(case, lambda: subject.max_actions_per_turn)
    if count is None:
        return "max_actions_per_turn is None"
    if type(count) is not int:
        shown = await touch(case, lambda: type_name(count))
        raise Wrong(f"max_actions_per_turn is a {shown}, not None or an int")
    if count < 1:
        raise Wrong(f"max_actions_per_turn is {count}, not None or at least 1")
    return f"max_actions_per_turn is {count}"


async def _aplan_gives_an_awaitable(case: PlannerCase, subject: AbstractPlanner) -> str:
    bench = await _bench(case, subject)
    bench.model.script(await _rendered(case, bench, FinalAnswer(_ANSWER)))
    request = Message.user(_REQUEST)
    return await members_give_awaitables(
        case,
        [
            (
                "aplan",
                lambda: bench.planner.aplan(
                    [request], request, step=1, generation_options={}
                ),
            )
        ],
    )


async def _a_final_answer_round_trips(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    bench.model.script(await _stored_turn(case, bench, FinalAnswer(_ANSWER)))
    request = Message.user(_REQUEST)
    step = await _step(case, bench, [request], request)
    if not exact_isinstance(step, FinalAnswer):
        raise Wrong(f"aplan read its own rendered final answer as a {type_name(step)}")
    if step.text != _ANSWER:
        raise Wrong(
            f"aplan read its own rendered final answer as {quoted(str(step.text))}, "
            f"not {quoted(_ANSWER)}"
        )
    return f"aplan read its own rendered final answer as {quoted(_ANSWER)}"


async def _batch(case: PlannerCase, subject: AbstractPlanner) -> ToolCallBatch:
    """Two MinimalTool calls, or one for a planner whose count is not None or above 1."""
    count = await touch(case, lambda: subject.max_actions_per_turn)
    size = 2 if count is None or (type(count) is int and count >= 2) else 1
    actions = tuple(
        Action(MinimalTool.name, {"input": word}, call_id=f"c{index}")
        for index, word in enumerate(_WORDS[:size], 1)
    )
    return ToolCallBatch(Thought("Echo the words."), actions)


def _calls(batch: ToolCallBatch) -> List[Tuple[str, object]]:
    return [(action.tool_name, action.tool_input) for action in batch.actions]


async def _a_batch_round_trips(case: PlannerCase, subject: AbstractPlanner) -> str:
    bench = await _bench(case, subject)
    batch = await _batch(case, subject)
    turn = await _stored_turn(case, bench, batch)
    if turn.role != "assistant":
        raise Wrong(f"render_step gave a {turn.role} turn for a batch")
    bench.model.script(turn)
    request = Message.user(_REQUEST)
    step = await _step(case, bench, [request], request)
    if not exact_isinstance(step, ToolCallBatch):
        raise Wrong(f"aplan read its own rendered batch as a {type_name(step)}")
    read = await touch(case, lambda: _calls(cast(ToolCallBatch, step)))
    if not await touch(case, lambda: read == _calls(batch)):
        raise Wrong(
            f"aplan read its own rendered batch as the calls {quoted(repr(read))}, "
            f"not {quoted(repr(_calls(batch)))}"
        )
    return f"aplan read its own rendered batch as the calls {quoted(repr(read))}"


async def _a_framework_final_answer_renders(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    """A final answer the planner never parsed: no raw text, no usage, any text."""
    bench = await _bench(case, subject)
    turn = await _stored_turn(case, bench, FinalAnswer(_FRAMEWORK_ANSWER))
    if turn.role != "assistant":
        raise Wrong(f"render_step gave a {turn.role} turn for a final answer")
    bench.model.script(turn)
    request = Message.user(_REQUEST)
    step = await _step(case, bench, [request], request)
    if not exact_isinstance(step, FinalAnswer) or step.text != _FRAMEWORK_ANSWER:
        raise Wrong(
            f"aplan does not read the rendered final answer "
            f"{quoted(_FRAMEWORK_ANSWER)}, which the planner did not parse, as "
            "that answer"
        )
    return f"aplan read the rendered final answer {quoted(_FRAMEWORK_ANSWER)} as that answer"


async def _the_observation_is_well_formed(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    needs = await _needs(case, subject)
    request = Message.user(_REQUEST)
    turn = await _rendered(case, bench, _echo())
    message = await _observation(case, bench, _RESULT, "c1")
    named = "the observation of call 'c1'"
    if message.role == "tool":
        if not needs.tool_results:
            raise Wrong(
                f"{named} is a tool-result turn, but model_needs does not ask "
                "for tool_results"
            )
        if not any(
            exact_isinstance(block, ToolCallBlock)
            and cast(ToolCallBlock, block).id == "c1"
            for block in turn.content
        ):
            raise Wrong(
                f"{named} is a tool-result turn, but the call's turn holds no "
                "ToolCallBlock with its id"
            )
    elif message.role != "user":
        raise Wrong(
            f"{named} has the role {message.role!r}; an observation is a user "
            "turn or a tool result"
        )
    if _RESULT not in message.text:
        raise Wrong(f"{named} does not hold the tool's result {quoted(_RESULT)}")
    observed = replace(message, provenance=Provenance.OBSERVATION)
    violation = tool_turn_violation([request, turn, observed])
    if violation is not None:
        raise Wrong(f"{named} breaks a tool turn rule: {violation}")
    return f"{named} is a well-formed {message.role} turn holding the result"


# What the purity row renders: a final answer, a batch, and, as a str, the call
# id of an observation; and how its findings name each.
_Rendering = Union[ToolCallBatch, FinalAnswer, str]
_RENDERED = ("the final answer's turn", "the batch's turn", "the observation")


async def _renders(
    case: PlannerCase, planner: AbstractPlanner, steps: Sequence[_Rendering]
) -> List[object]:
    """What planner renders for each of steps, each step given as a copy."""
    rendered: List[object] = []
    for step in steps:
        if exact_isinstance(step, str):
            call_id = exact_str(step)
            rendered.append(
                await touch(
                    case,
                    lambda: planner.render_observation(
                        MinimalTool.name, _RESULT, call_id
                    ),
                )
            )
            continue
        given = copy.deepcopy(cast(Union[ToolCallBatch, FinalAnswer], step))
        rendered.append(await touch(case, lambda: planner.render_step(given)))
        if given != step:
            raise Wrong(f"render_step changed the {type(step).__name__} it was given")
    return rendered


async def _renderers_are_pure(case: PlannerCase, subject: AbstractPlanner) -> str:
    """Rendered again, after a plan step, and by a second planner: equal every time."""
    bench = await _bench(case, subject)
    bus = AgentEventBus()
    heard: List[FairlibEvent] = []
    bus.subscribe_all(heard.append)
    await touch(case, lambda: bench.planner.bind_event_bus(bus))
    steps: List[_Rendering] = [FinalAnswer(_ANSWER), await _batch(case, subject), "c1"]
    heard.clear()
    first = await _renders(case, bench.planner, steps)
    again = await _renders(case, bench.planner, steps)
    if heard:
        raise Wrong(f"a renderer emitted {type(heard[0]).__name__}")
    bench.model.script(await _rendered(case, bench, FinalAnswer(_ANSWER)))
    request = Message.user(_REQUEST)
    await _aplan(case, bench, [request], request)
    after = await _renders(case, bench.planner, steps)
    second = await answered(case, lambda: case.make(bench.llm, bench.registry))
    if not exact_isinstance(second, AbstractPlanner):
        shown = await touch(case, lambda: type_name(second))
        raise Wrong(f"make returned a {shown}, not an AbstractPlanner")
    other = await _renders(case, cast(AbstractPlanner, second), steps)
    for renders, how in (
        (again, "rendered a second time"),
        (after, "rendered after a plan step"),
        (other, "rendered by a second planner over the same model and registry"),
    ):
        for what, was, now in zip(_RENDERED, first, renders):
            if not await touch(case, lambda: was == now):
                raise Wrong(f"{what} {how} is not equal to its first rendering")
    return "each rendering is equal again, after a plan step and by a second planner"


async def _a_stored_step_renders_as_given(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    """A final answer and a batch as aplan gives them render equal once stored and read back.

    Each carries usage, thinking and the reply text it was parsed from, and
    each call a provider's id, which the observation of the call is keyed by.
    """
    bench = await _bench(case, subject)
    thinking = (ThinkingBlock("The request names the word.", token="t1"),)
    batch = await _batch(case, subject)
    actions = tuple(
        replace(action, provider_call_id=f"p{index}")
        for index, action in enumerate(batch.actions, 1)
    )
    steps: List[Tuple[str, Union[ToolCallBatch, FinalAnswer]]] = [
        (
            "the final answer",
            FinalAnswer(_ANSWER, usage=_usage(5), raw_text=_REPLY, thinking=thinking),
        ),
        (
            "the batch",
            replace(
                batch,
                actions=actions,
                usage=_usage(7),
                raw_text=_REPLY,
                thinking=thinking,
            ),
        ),
    ]
    for what, step in steps:
        given = [(what, await _rendered(case, bench, step))]
        for action in actions if exact_isinstance(step, ToolCallBatch) else ():
            wire_id = cast(str, action.provider_call_id)
            observed = await _observed(case, bench, _RESULT, wire_id)
            given.append((f"the observation of call {wire_id!r}", observed))
        stored = await _stored(case, bench, step)
        if len(stored) != len(given):
            raise Wrong(
                f"the view of {what} stored in a log holds {len(stored)} turns, "
                f"not the {len(given)} it renders as given"
            )
        for (part, was), now in zip(given, stored):
            if await touch(case, lambda: was == now):
                continue
            if was.text == now.text:
                raise Wrong(
                    f"{part} read back from its record renders a turn not equal "
                    "to the one rendered from it as given, though its text is"
                )
            raise Wrong(
                f"{part} read back from its record renders as {quoted(now.text)}, "
                f"not as the turn rendered from it as given, {quoted(was.text)}"
            )
    return f"{len(steps)} steps stored in a log render as given"


async def _renders_every_count(case: PlannerCase, subject: AbstractPlanner) -> str:
    """A batch of max_actions_per_turn calls, three for None, renders once stored.

    The batch holds at most _MOST_CALLS calls, and one when the count is
    neither None nor an int of at least 1, which the count row judges.
    """
    bench = await _bench(case, subject)
    count = await touch(case, lambda: subject.max_actions_per_turn)
    size = 3 if count is None else 1
    if type(count) is int and count >= 1:
        size = min(count, _MOST_CALLS)
    actions = tuple(
        Action(MinimalTool.name, {"input": _WORDS[index % 2]}, call_id=f"c{index}")
        for index in range(1, size + 1)
    )
    turns = await _stored(case, bench, ToolCallBatch(Thought("Echo."), actions))
    if len(turns) != size + 1:
        raise Wrong(
            f"the view of a stored batch of size {size} holds a turn count of "
            f"{len(turns)}, not {size + 1}"
        )
    if turns[0].role != "assistant":
        raise Wrong(
            f"render_step gave a {turns[0].role} turn for a batch of size {size}"
        )
    return f"a stored batch of size {size} holds the batch and an observation per call"


async def _a_step_carries_usage_and_raw_text(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    answer = _with_usage(await _rendered(case, bench, FinalAnswer(_ANSWER)), _usage(5))
    call = _with_usage(await _rendered(case, bench, _echo()), _usage(7))
    request = Message.user(_REQUEST)
    for reply, wanted in ((answer, FinalAnswer), (call, ToolCallBatch)):
        bench.model.script(reply)
        step = await _step(case, bench, [request], request)
        what = wanted.__name__
        if not exact_isinstance(step, wanted):
            raise Wrong(f"aplan read its own rendered {what} as a {type_name(step)}")
        if step.usage != reply.usage:
            raise Wrong(
                f"the {what} carries usage {step.usage!r}, not the model's {reply.usage!r}"
            )
        if step.raw_text != reply.text:
            raise Wrong(
                f"the {what} carries raw_text {quoted(str(step.raw_text))}, "
                f"not the reply text {quoted(reply.text)}"
            )
    return "the final answer and the batch carry the model's usage and reply text"


async def _the_request_is_read_once(case: PlannerCase, subject: AbstractPlanner) -> str:
    bench = await _bench(case, subject)
    earlier = [
        Message.user("An earlier question."),
        await _rendered(case, bench, FinalAnswer("An earlier answer.")),
    ]
    bench.model.script(await _rendered(case, bench, FinalAnswer(_ANSWER)))
    request = Message.user(_REQUEST)
    await _step(case, bench, [*earlier, request], request)
    if not bench.model.requests:
        raise Wrong("aplan made no model call")
    for index, times in enumerate(_times_sent(bench.model, _REQUEST), 1):
        if times != 1:
            raise Wrong(f"model call {index} holds the request {times} times, not once")
    return "each model call holds the request once"


async def _a_context_turn_joins_the_request(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    """A contribution with_context places before the request joins it, sent once."""
    bench = await _bench(case, subject)
    earlier = [
        Message.user("An earlier question."),
        await _rendered(case, bench, FinalAnswer("An earlier answer.")),
    ]
    bench.model.script(await _rendered(case, bench, FinalAnswer(_ANSWER)))
    request = Message.user(_REQUEST)
    contribution = Message.user(_CONTEXT, provenance=Provenance.CONTEXT)
    messages = with_context([*earlier, request], [contribution])
    step = await _step(case, bench, messages, request)
    if not exact_isinstance(step, FinalAnswer) or step.text != _ANSWER:
        raise Wrong(
            "aplan over a contribution and the request did not read its own answer"
        )
    _ill_formed(bench.model)
    for index, sent in enumerate(bench.model.requests, 1):
        for text, what in ((_REQUEST, "the request"), (_CONTEXT, "the contribution")):
            times = sum(message.text.count(text) for message in sent.messages)
            if times != 1:
                raise Wrong(f"model call {index} holds {what} {times} times, not once")
        turn = next(m.text for m in sent.messages if _REQUEST in m.text)
        if _CONTEXT not in turn or turn.index(_CONTEXT) > turn.index(_REQUEST):
            raise Wrong(
                f"model call {index} does not send the contribution in the "
                "request's user turn, before the request"
            )
    return "each model call sends the contribution once, before the request"


async def _a_continuation_answers_the_view(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    view = [
        Message.user(_REQUEST),
        await _rendered(case, bench, _echo()),
        await _observed(case, bench, "heliotrope", "c1"),
    ]
    bench.model.script(await _rendered(case, bench, FinalAnswer(_ANSWER)))
    await _step(case, bench, view, None)
    _ill_formed(bench.model)
    for index, times in enumerate(_times_sent(bench.model, _REQUEST), 1):
        if times != 1:
            raise Wrong(
                f"model call {index} holds the request {times} times; a "
                "continuation sends only what the view holds"
            )
    return "each model call holds only what the view holds"


async def _the_model_request_is_well_formed(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    """Over views with adjacent user turns: a correction after an observation, then a request."""
    bench = await _bench(case, subject)
    correction = Message.user(
        "That reply was cut off; answer again.", provenance=Provenance.CORRECTION
    )
    view = [
        Message.user("An earlier question."),
        await _rendered(case, bench, _echo()),
        await _observed(case, bench, "heliotrope", "c1"),
        correction,
    ]
    answer = await _rendered(case, bench, FinalAnswer(_ANSWER))
    bench.model.script(answer, answer)
    await _step(case, bench, view, None)
    request = Message.user(_REQUEST)
    await _step(case, bench, [*view, request], request)
    return _ill_formed(bench.model)


class _Summarizes(Compactor):
    """Answers one fixed change, as a summarizing compactor would."""

    def __init__(self, answer: Compaction) -> None:
        self._answer = answer

    @property
    def id(self) -> str:
        return "conformance-summary"

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        return self._answer


# The three shapes a compacted view takes over the request's first two steps:
# a summary at the assistant's place and a user turn after it, a lone user
# summary, and the steps dropped with nothing in their place.
_COMPACTIONS = (
    (
        "a summary in the assistant's place",
        Compaction(
            1,
            3,
            (
                Message.assistant(_SUMMARY, provenance=Provenance.SUMMARY),
                Message.user("Go on.", provenance=Provenance.SUMMARY),
            ),
            cause="compaction",
        ),
    ),
    (
        "a summary in the user's place",
        Compaction(
            1, 3, (Message.user(_SUMMARY, provenance=Provenance.SUMMARY),), "compaction"
        ),
    ),
    ("the first step dropped", Compaction(1, 2, (), "compaction")),
)


async def _compacted(
    case: PlannerCase, bench: _Bench, answer: Compaction
) -> SessionLog:
    """The request and three settled steps, which the planner renders, compacted by answer."""
    log = SessionLog()
    await bound(
        case, log.append([Commit("user", Message.user(_REQUEST), taint=Taint.CLEAN)])
    )
    for index in (1, 2, 3):
        await bound(case, log.append(_committed(_echo(f"c{index}"))))
    refused: List[CompactionFailedEvent] = []
    events = AgentEventBus()
    events.subscribe(CompactionFailedEvent, refused.append)
    log.bind_event_bus(events)
    view = await touch(case, lambda: TranscriptView(log, bench.planner))
    recorded = await bound(case, log.compact(_Summarizes(answer), view))
    if refused:
        raise Wrong(
            f"the log refused to compact the planner's turns: {refused[0].reason}"
        )
    if recorded is None:
        raise Wrong("the log recorded no compaction of the planner's turns")
    return log


async def _a_compacted_view_is_read(case: PlannerCase, subject: AbstractPlanner) -> str:
    """Each compacted view, continued and then given a new request, gets an answer."""
    bench = await _bench(case, subject)
    answer = await _rendered(case, bench, FinalAnswer(_ANSWER))
    for shape, compaction in _COMPACTIONS:
        log = await _compacted(case, bench, compaction)
        view = await touch(
            case, lambda: list(TranscriptView(log, bench.planner).messages)
        )
        request = Message.user("And the word after it?")
        for messages, asked in ((view, None), ([*view, request], request)):
            bench.model.requests.clear()
            bench.model.script(answer)
            how = f"over a view with {shape}" + (
                ", given a new request" if asked else ""
            )
            try:
                step = await _step(case, bench, messages, asked, 4)
            except Wrong:
                raise
            except Exception as exc:
                if blew_the_bound(exc):
                    raise
                raise Wrong(f"aplan {how} raised {await failure_text(case, exc)}")
            if not exact_isinstance(step, FinalAnswer) or step.text != _ANSWER:
                raise Wrong(f"aplan {how} did not read its own rendered final answer")
            try:
                _ill_formed(bench.model)
            except Wrong as wrong:
                raise Wrong(f"{exact_str(wrong.args[0])}, {how}") from None
    return f"each of {len(_COMPACTIONS)} compacted views, continued and given a request, read its answer"


async def _the_unreadable_reply_is_refused(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    reply = exact_str(case.unreadable_reply or "")
    bench = await _bench(case, subject)
    scripted = Message.assistant(reply, usage=_usage(3))
    bench.model.script(scripted)
    request = Message.user(_REQUEST)
    try:
        step = await _aplan(case, bench, [request], request)
    except PlannerParseError as raised:
        error = raised
        text = await touch(case, lambda: exception_text(error))
        if not text.strip():
            raise Wrong("the PlannerParseError's message is empty")
        if error.raw_output != reply:
            raise Wrong(
                "the PlannerParseError's raw_output is not the reply the model gave"
            )
        if error.usage != scripted.usage:
            raise Wrong(
                f"the PlannerParseError carries usage {error.usage!r}, not the "
                f"model's {scripted.usage!r}"
            )
        return "aplan raised a PlannerParseError carrying the reply and its usage"
    except Exception as exc:
        raise Wrong(
            f"aplan raised {await failure_text(case, exc)}, not a PlannerParseError"
        )
    shown = await touch(case, lambda: type_name(step))
    raise Wrong(f"aplan read the case's unreadable reply {quoted(reply)} as a {shown}")


_PARSE_ROW = body_check(
    "a_parse_failure_is_the_correction",
    "AbstractPlanner.aplan",
    _the_unreadable_reply_is_refused,
)


async def _a_parse_failure_is_the_correction(
    case: PlannerCase, subject: AbstractPlanner
) -> ConformanceFinding:
    """The parse-error row, which does not apply to a planner declared to read every reply."""
    if case.unreadable_reply is None:
        return not_applicable(
            _PARSE_ROW.name, "the case declares a planner that reads every reply"
        )
    return await _PARSE_ROW.run(case, subject)


def _named(name: str) -> MinimalTool:
    """MinimalTool under another name."""
    tool = MinimalTool()
    tool.name = name
    return tool


async def _a_name_is_handled_or_refused(
    case: PlannerCase, subject: AbstractPlanner, name: str
) -> str:
    """How the planner treats a tool of this name; Wrong when it neither handles nor refuses it."""
    bench = await _bench(case, subject, [_named(name)])
    try:
        turn: Optional[Message] = await _rendered(case, bench, _echo(name=name))
    except FairlibError:
        turn = None
    # A planner that cannot write the call and does not refuse gets an answer.
    bench.model.script(turn or await _rendered(case, bench, FinalAnswer(_ANSWER)))
    request = Message.user(_REQUEST)
    try:
        step = await _aplan(case, bench, [request], request)
    except ConfigurationError as raised:
        if bench.model.requests:
            raise Wrong(f"aplan refused the tool {name!r} after calling the model")
        refusal = raised
        text = await touch(case, lambda: exception_text(refusal))
        if name not in text:
            raise Wrong(f"aplan refused the tool {name!r} without naming it")
        return "refused"
    if turn is None:
        raise Wrong(
            f"render_step could not write a call of {name!r}, and "
            "aplan did not refuse the tool"
        )
    names = (
        [action.tool_name for action in step.actions]
        if exact_isinstance(step, ToolCallBatch)
        else []
    )
    if names != [name]:
        raise Wrong(f"aplan read its own rendered call of {name!r} as {names!r}")
    return "handled"


async def _every_admitted_name(case: PlannerCase, subject: AbstractPlanner) -> str:
    for name in _ADMITTED_NAMES:
        await _a_name_is_handled_or_refused(case, subject, name)
    return f"each of {len(_ADMITTED_NAMES)} admitted names was handled or refused naming it"


async def _a_degraded_reply_passes_through(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    degraded = DegradedResponse.for_kind(
        DegradedResponse.Kind.CONNECTION,
        "a scripted connection failure",
        provider="scripted",
    )
    bench.model.script(degraded)
    request = Message.user(_REQUEST)
    try:
        step = await _aplan(case, bench, [request], request)
    except Exception as exc:
        if exc is degraded:
            return "aplan raised the DegradedResponse the model raised"
        raise Wrong(
            f"aplan raised {await failure_text(case, exc)}, not the "
            "DegradedResponse the model raised"
        )
    shown = await touch(case, lambda: type_name(step))
    raise Wrong(f"aplan gave a {shown} when the model raised a DegradedResponse")


async def _bind_takes_a_bus_and_none(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    """Bound to one bus, then another, then None, a plan step reaches neither bus."""
    bench = await _bench(case, subject)
    buses = (AgentEventBus(), AgentEventBus())
    heard: List[FairlibEvent] = []
    for bus in buses:
        bus.subscribe_all(heard.append)
    await bind_takes_a_bus_and_none(case, bench.planner, *buses)
    heard.clear()
    replies: List[Union[Message, Exception]] = [
        await _rendered(case, bench, FinalAnswer(_ANSWER))
    ]
    if case.unreadable_reply is not None:
        replies.append(Message.assistant(case.unreadable_reply))
    bench.model.script(*replies)
    request = Message.user(_REQUEST)
    await _aplan(case, bench, [request], request)
    if case.unreadable_reply is not None:
        try:
            await _aplan(case, bench, [request], request)
        except Exception as exc:
            # Only the bus is judged here; the parse-error row judges the refusal.
            if blew_the_bound(exc):
                raise
    if heard:
        raise Wrong(
            f"a bus bound before heard {type(heard[0]).__name__} after "
            "bind_event_bus(None) detached the planner"
        )
    return "bind_event_bus returned None for two buses and None, and neither bus heard a later plan step"


async def _prompt_configuration_round_trips(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    """A capture refused with another ConfigurationError is one the contract allows."""
    bench = await _bench(case, subject)
    planner = bench.planner
    try:
        first = await touch(case, planner.capture_prompt_configuration)
    except PromptConfigurationUnsupportedError:
        try:
            await touch(
                case, lambda: planner.apply_prompt_configuration(PromptContent())
            )
        except PromptConfigurationUnsupportedError:
            return "capture and apply each refuse as unsupported"
        raise Wrong(
            "capture_prompt_configuration refuses as unsupported, but "
            "apply_prompt_configuration does not"
        )
    except ConfigurationError:
        return "capture_prompt_configuration refused with a ConfigurationError"
    if not exact_isinstance(first, PromptCapture):
        shown = await touch(case, lambda: type_name(first))
        raise Wrong(
            f"capture_prompt_configuration returned a {shown}, not a PromptCapture"
        )
    content = cast(PromptCapture, first).content
    answer = await touch(case, lambda: planner.apply_prompt_configuration(content))
    if answer is not None:
        raise Wrong("apply_prompt_configuration returned a value; it returns None")
    second = await touch(case, planner.capture_prompt_configuration)
    if not exact_isinstance(second, PromptCapture):
        shown = await touch(case, lambda: type_name(second))
        raise Wrong(f"a second capture returned a {shown}, not a PromptCapture")
    if cast(PromptCapture, second).content != content:
        raise Wrong(
            "the content captured, applied back and captured again is not equal"
        )
    return "the content captured, applied back and captured again is equal"


async def _stream_filter_is_fresh_and_quiet(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    bus = AgentEventBus()
    heard: List[FairlibEvent] = []
    bus.subscribe_all(heard.append)
    await touch(case, lambda: bench.planner.bind_event_bus(bus))
    heard.clear()
    first = await touch(case, bench.planner.stream_filter)
    second = await touch(case, bench.planner.stream_filter)
    if heard:
        raise Wrong(f"stream_filter emitted {type(heard[0]).__name__}")
    if bench.model.requests:
        raise Wrong("stream_filter called the model")
    if first is None and second is None:
        return "stream_filter returned None twice and emitted nothing"
    for made in (first, second):
        if not exact_isinstance(made, AbstractStreamFilter):
            shown = await touch(case, lambda: type_name(made))
            raise Wrong(
                f"stream_filter returned a {shown}; it returns an "
                "AbstractStreamFilter every time, or None every time"
            )
    if first is second:
        raise Wrong(
            "stream_filter returned the same filter twice; each call is a fresh one"
        )
    return "stream_filter returned two fresh filters and emitted nothing"


async def _streamed(case: PlannerCase, bench: _Bench, pieces: Sequence[str]) -> str:
    """A fresh filter of the planner fed each piece and finished; what it gave, joined."""
    made = await touch(case, bench.planner.stream_filter)
    if not exact_isinstance(made, AbstractStreamFilter):
        shown = await touch(case, lambda: type_name(made))
        raise Wrong(f"stream_filter returned a {shown}, not an AbstractStreamFilter")
    return await streamed(case, cast(AbstractStreamFilter, made), pieces)


async def _the_filter_finds_the_answer(
    case: PlannerCase, subject: AbstractPlanner
) -> str:
    bench = await _bench(case, subject)
    reply = await _rendered(case, bench, FinalAnswer(_ANSWER))
    bench.model.script(reply)
    request = Message.user(_REQUEST)
    step = await _step(case, bench, [request], request)
    if not exact_isinstance(step, FinalAnswer):
        raise Wrong(f"aplan read its own rendered final answer as a {type_name(step)}")
    calls = (await _rendered(case, bench, await _batch(case, subject))).text
    for text, wanted, what in (
        (reply.text, exact_str(step.text), "the final answer's reply"),
        (calls, "", "the batch's reply"),
    ):
        for how, pieces in splits(text):
            joined = await _streamed(case, bench, pieces)
            if joined != wanted:
                raise Wrong(
                    f"the planner's filter gives {quoted(joined)} for {what} fed "
                    f"{how}, not {quoted(wanted)}"
                )
    return "the planner's filter gives the answer for every split, and nothing for the batch"


_FILTER_ROW = body_check(
    "the_filter_recovers_the_answer",
    "AbstractPlanner.stream_filter",
    _the_filter_finds_the_answer,
)


async def _the_filter_recovers_the_answer(
    case: PlannerCase, subject: AbstractPlanner
) -> ConformanceFinding:
    """The pairing row, which does not apply to a planner with no stream filter."""
    try:
        made = await touch(case, subject.stream_filter)
    except Exception as exc:
        return failed(
            _FILTER_ROW.name, f"the call raised {await failure_text(case, exc)}"
        )
    if made is None:
        return not_applicable(
            _FILTER_ROW.name,
            "stream_filter is None: the replies hold no answer to stream",
        )
    return await _FILTER_ROW.run(case, subject)


async def _cooperates(
    case: PlannerCase, subject: AbstractPlanner
) -> ConformanceFinding:
    name = "aplan_cooperates_with_the_loop"
    try:
        bench = await _bench(case, subject)
        bench.model.script(await _rendered(case, bench, FinalAnswer(_ANSWER)))
    except Wrong as wrong:
        return failed(name, exact_str(wrong.args[0]))
    except Exception as exc:
        return failed(name, f"the call raised {await failure_text(case, exc)}")
    request = Message.user(_REQUEST)
    return await members_cooperate(
        case,
        name,
        [
            (
                "aplan",
                lambda: bench.planner.aplan(
                    [request], request, step=1, generation_options={}
                ),
            )
        ],
    )


async def _runs_with_partners(case: PlannerCase, subject: AbstractPlanner) -> str:
    """A planner from make, in a run whose model replies with the turns it renders."""
    bench = await _bench(case, subject)
    turns = [
        await _rendered(case, bench, step) for step in (_echo(), FinalAnswer(ANSWER))
    ]
    bench.model.script(*turns)
    ran = await runs_with_partners(
        case, llm=bench.llm, planner=case.make, tools=(MinimalTool(),)
    )
    calls = [post.tool_name for post in ran.of(ToolCallPostEvent)]
    observed = await missed(case, ran)
    if calls != [MinimalTool.name]:
        raise Wrong(f"the run settled the calls {calls}, not the one its model wrote")
    return f"{observed}, settling the one call its model wrote"


SUITE: Suite[PlannerCase, AbstractPlanner] = Suite(
    interface="AbstractPlanner",
    checks=(
        body_check(
            "model_needs_is_a_model_needs",
            "AbstractPlanner.model_needs",
            _model_needs_is_a_model_needs,
        ),
        body_check(
            "llm_and_registry_are_the_ones_given",
            "AbstractPlanner.llm",
            _llm_and_registry_are_given,
        ),
        body_check(
            "max_actions_per_turn_is_none_or_a_count",
            "AbstractPlanner.max_actions_per_turn",
            _max_actions_is_a_count,
        ),
        body_check(
            "aplan_gives_an_awaitable",
            "AbstractPlanner.aplan",
            _aplan_gives_an_awaitable,
        ),
        body_check(
            "a_final_answer_round_trips",
            "AbstractPlanner.render_step",
            _a_final_answer_round_trips,
        ),
        body_check(
            "a_batch_round_trips",
            "AbstractPlanner.render_step",
            _a_batch_round_trips,
        ),
        body_check(
            "a_framework_final_answer_renders",
            "AbstractPlanner.render_step",
            _a_framework_final_answer_renders,
        ),
        body_check(
            "the_observation_is_well_formed",
            "AbstractPlanner.render_observation",
            _the_observation_is_well_formed,
        ),
        body_check(
            "renderers_are_pure",
            "AbstractPlanner.render_step",
            _renderers_are_pure,
        ),
        body_check(
            "a_stored_step_renders_as_given",
            "AbstractPlanner.render_step",
            _a_stored_step_renders_as_given,
        ),
        body_check(
            "renders_every_count_it_states",
            "AbstractPlanner.render_step",
            _renders_every_count,
        ),
        body_check(
            "a_step_carries_usage_and_raw_text",
            "AbstractPlanner.aplan",
            _a_step_carries_usage_and_raw_text,
        ),
        body_check(
            "the_request_is_read_once",
            "AbstractPlanner.aplan",
            _the_request_is_read_once,
        ),
        body_check(
            "a_context_turn_joins_the_request",
            "AbstractPlanner.aplan",
            _a_context_turn_joins_the_request,
        ),
        body_check(
            "a_continuation_answers_the_view",
            "AbstractPlanner.aplan",
            _a_continuation_answers_the_view,
        ),
        body_check(
            "the_model_request_is_well_formed",
            "AbstractPlanner.aplan",
            _the_model_request_is_well_formed,
        ),
        body_check(
            "a_compacted_view_is_read",
            "AbstractPlanner.aplan",
            _a_compacted_view_is_read,
        ),
        Check(
            name=_PARSE_ROW.name,
            duty=_PARSE_ROW.duty,
            run=_a_parse_failure_is_the_correction,
        ),
        body_check(
            "every_admitted_tool_name_is_handled_or_refused",
            "AbstractPlanner.aplan",
            _every_admitted_name,
        ),
        body_check(
            "a_degraded_reply_passes_through",
            "AbstractPlanner.aplan",
            _a_degraded_reply_passes_through,
        ),
        body_check(
            "bind_event_bus_takes_a_bus_and_none",
            "AbstractPlanner.bind_event_bus",
            _bind_takes_a_bus_and_none,
        ),
        body_check(
            "prompt_configuration_round_trips_or_refuses",
            "AbstractPlanner.capture_prompt_configuration",
            _prompt_configuration_round_trips,
        ),
        body_check(
            "stream_filter_is_fresh_and_quiet",
            "AbstractPlanner.stream_filter",
            _stream_filter_is_fresh_and_quiet,
        ),
        Check(
            name=_FILTER_ROW.name,
            duty=_FILTER_ROW.duty,
            run=_the_filter_recovers_the_answer,
        ),
        Check(
            name="aplan_cooperates_with_the_loop",
            duty="AbstractPlanner.aplan",
            run=_cooperates,
        ),
        partners_row("AbstractPlanner.aplan", _runs_with_partners),
    ),
    subject_type=AbstractPlanner,
    make_arguments=_arguments,
)


__all__ = ["PlannerCase"]
