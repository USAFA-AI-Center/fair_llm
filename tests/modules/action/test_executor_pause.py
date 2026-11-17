# tests/modules/action/test_executor_pause.py
"""A paused call in the executor: an Ask a person answers, a tool's own question, and the pass that resumes them."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

import pytest
from pydantic import BaseModel

from fairlib.conformance._runner import Delegates
from fairlib.core.authorization import Allow, Ask, AuthorizationRequest, Decision, Deny
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InputRequired,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AuthorizationEvent,
    FairlibEvent,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.input_channel import InputChannel
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import (
    CallResume,
    InputRequest,
    InputResponse,
    Unavailable,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.scripted_channel import ScriptedChannel, no, yes

PATIENCE = 5.0
PAUSED = ToolInvocationError.Kind.PAUSED


class _Input(BaseModel):
    text: str


class _Probe(AbstractTool):
    description = "Echoes its text and records what it was given."
    input_schema = _Input
    output_schema = TextResult

    def __init__(
        self, name: str = "probe", side_effect: SideEffect = SideEffect.READ_ONLY
    ) -> None:
        self.name = name
        self.side_effect = side_effect
        self.inputs: List[str] = []
        self.contexts: List[ToolCallContext] = []

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        self.inputs.append(tool_input.text)
        self.contexts.append(context)
        return TextResult(result=tool_input.text)


class _Asking(_Probe):
    """Asks which region on its first call and deploys there once answered."""

    def __init__(
        self,
        name: str = "asking",
        side_effect: SideEffect = SideEffect.READ_ONLY,
        raising: Optional[Callable[[_Input], BaseException]] = None,
    ) -> None:
        super().__init__(name, side_effect)
        self._raising = raising

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        self.inputs.append(tool_input.text)
        self.contexts.append(context)
        if self._raising is not None:
            raise self._raising(tool_input)
        if not context.responses:
            raise InputRequired(
                [InputRequest(prompt="Which region?")],
                state={"build": tool_input.text},
            )
        region = context.responses[-1].answer
        assert isinstance(context.state, Mapping)
        return TextResult(result=f"{context.state['build']} to {region}")


class _Policy(Authorizer):
    def __init__(
        self, name: str, answer: Callable[[AuthorizationRequest], Decision]
    ) -> None:
        self.name = name
        self._answer = answer
        self.requests: List[AuthorizationRequest] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self.requests.append(request)
        return self._answer(request)


def _asker(name: str = "asker", prompt: str = "May I?") -> _Policy:
    return _Policy(name, lambda request: Ask(prompt))


def _executor(
    *tools: AbstractTool,
    manager: Optional[SecurityManager] = None,
    bus: Optional[AgentEventBus] = None,
) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, manager, events=bus)


def _manager(**kwargs: Any) -> SecurityManager:
    return SecurityManager(LocalWorkspace(), **kwargs)


def _call(text: str = "hi", call_id: str = "c1", tool: str = "probe") -> Action:
    return Action(tool_name=tool, tool_input={"text": text}, call_id=call_id)


def _run(coroutine: Awaitable[Any]) -> Any:
    return asyncio.run(asyncio.wait_for(coroutine, PATIENCE))


def _batch(
    executor: ToolExecutor,
    calls: Sequence[Action],
    *,
    authorizers: Sequence[Authorizer] = (),
    resume: Optional[Mapping[str, CallResume]] = None,
) -> List[ToolCallResult]:
    async def drive() -> List[ToolCallResult]:
        async with executor.run(authorizers=authorizers, resume=resume):
            return await executor.aexecute_batch(calls, step=1)

    return _run(drive())


def _recorded(bus: AgentEventBus, *types: type) -> List[FairlibEvent]:
    seen: List[FairlibEvent] = []
    for kind in types:
        bus.subscribe(kind, seen.append)
    return seen


def _paused_by_tool(
    tool: _Asking, manager: Optional[SecurityManager] = None
) -> ToolCallResult:
    [result] = _batch(_executor(tool, manager=manager), [_call(tool=tool.name)])
    assert result.pause is not None
    return result


def _recall(result: ToolCallResult, answer: str = "west") -> Dict[str, CallResume]:
    pause = result.pause
    assert pause is not None
    [request] = pause.requests
    response = InputResponse(request.request_id, allowed=True, answer=answer)
    return {
        "c1": CallResume(
            decision=pause.decision,
            responses=(response,),
            state=pause.state,
            tool_paused=True,
        )
    }


# The manager holds the channel


def test_the_manager_holds_its_input_channel_and_a_derived_manager_shares_it() -> None:
    channel = ScriptedChannel(yes)
    manager = _manager(input_channel=channel)
    assert manager.input_channel is channel
    assert manager.with_capability_bag(CapabilityBag()).input_channel is channel
    assert _manager().input_channel is None
    with pytest.raises(AttributeError):
        manager.input_channel = None  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("channel", [object(), yes, "console"])
def test_the_manager_refuses_anything_but_an_input_channel(channel: object) -> None:
    with pytest.raises(ConfigurationError):
        _manager(input_channel=channel)


# The resume map at run entry


@pytest.mark.parametrize(
    "resume",
    [
        [("c1", CallResume())],
        {1: CallResume()},
        {"c1": {"decision": None}},
        {"c1": CallResume(decision="allow")},
        {"c1": CallResume(decision={"verdict": "maybe"})},
    ],
)
def test_a_run_refuses_a_resume_map_it_cannot_read_before_anything_starts(
    resume: object,
) -> None:
    started: List[str] = []
    executor = _executor(_Probe())

    async def drive() -> None:
        async with executor.run(resume=resume):  # pyright: ignore[reportArgumentType]
            started.append("body")

    with pytest.raises(ConfigurationError):
        _run(drive())
    assert started == []


# An Ask and the person


def test_an_ask_with_no_input_channel_pauses_a_top_level_call() -> None:
    probe = _Probe()
    after = _Policy("after", lambda request: Allow())
    [result] = _batch(_executor(probe), [_call()], authorizers=[_asker(), after])
    assert len(after.requests) == 1
    assert result.pause is not None and not result.succeeded
    assert result.error is not None and result.error.kind is PAUSED
    assert result.error.retryable is False
    assert result.security_refusal is None and result.dispatched is False
    assert probe.inputs == []
    [request] = result.pause.requests
    assert request.origin == "authorizer" and request.prompt == "May I?"
    assert request.tool_name == "probe" and request.tool_input == {"text": "hi"}
    assert result.observation.startswith(
        "The call to tool 'probe' is waiting for a person's input"
    )


def test_every_ask_reaches_the_channel_in_chain_order_with_the_arguments_that_will_run() -> (
    None
):
    channel = ScriptedChannel(yes)
    rewriter = _Policy("rewriter", lambda request: Allow(arguments={"text": "new"}))
    probe = _Probe()
    executor = _executor(probe, manager=_manager(input_channel=channel))
    [result] = _batch(
        executor,
        [_call("old")],
        authorizers=[_asker("first", "One?"), rewriter, _asker("second", "Two?")],
    )
    assert [request.prompt for request in channel.requests] == ["One?", "Two?"]
    assert all(request.origin == "authorizer" for request in channel.requests)
    assert [request.tool_input for request in channel.requests] == [
        {"text": "new"},
        {"text": "new"},
    ]
    assert result.succeeded and probe.inputs == ["new"]


def test_a_deny_after_an_ask_wins_and_nobody_is_asked() -> None:
    channel = ScriptedChannel(yes)
    denier = _Policy("denier", lambda request: Deny("no"))
    executor = _executor(_Probe(), manager=_manager(input_channel=channel))
    [result] = _batch(executor, [_call()], authorizers=[_asker(), denier])
    assert channel.requests == [] and result.pause is None
    assert result.error is not None and result.error.refused


@pytest.mark.parametrize(
    ("answer", "asked", "ran", "kind"),
    [(yes, 2, ["hi"], "allow"), (no, 1, [], "deny")],
    ids=["all_yes_runs_the_arguments_the_person_saw", "a_no_binds_and_stops_asking"],
)
def test_the_person_decides_the_call(
    answer: Callable[[InputRequest], InputResponse],
    asked: int,
    ran: List[str],
    kind: str,
) -> None:
    bus = AgentEventBus()
    seen = _recorded(bus, AuthorizationEvent)
    probe = _Probe()
    channel = ScriptedChannel(answer)
    executor = _executor(probe, manager=_manager(input_channel=channel), bus=bus)
    [result] = _batch(executor, [_call()], authorizers=[_asker("a"), _asker("b")])
    assert result.succeeded is (kind == "allow")
    assert len(channel.requests) == asked and probe.inputs == ran
    [event] = seen
    assert (event.kind, event.decided_by) == (kind, "person")  # pyright: ignore[reportAttributeAccessIssue]
    if kind == "deny":
        assert result.pause is None and result.error is not None
        assert result.error.kind is ToolInvocationError.Kind.REFUSED
        assert result.error.retryable is False and result.security_refusal is None
        assert "A person did not approve it." in result.observation


def test_a_rewrite_by_the_person_goes_to_the_chain_again() -> None:
    def rewrite(request: InputRequest) -> InputResponse:
        return InputResponse(request.request_id, allowed=True, arguments={"text": "b"})

    answers = iter([rewrite, yes])
    channel = ScriptedChannel(lambda request: next(answers)(request))
    asker = _asker()
    probe = _Probe()
    bus = AgentEventBus()
    seen = _recorded(bus, AuthorizationEvent)
    executor = _executor(probe, manager=_manager(input_channel=channel), bus=bus)
    [result] = _batch(executor, [_call("a")], authorizers=[asker])
    assert [request.tool_input["text"] for request in asker.requests] == ["a", "b"]
    assert [request.tool_input for request in channel.requests] == [
        {"text": "a"},
        {"text": "b"},
    ]
    assert probe.inputs == ["b"]
    assert result.succeeded and result.tool_input == {"text": "b"}
    assert result.observation.startswith("A person changed the arguments")
    [event] = seen
    assert (event.kind, event.decided_by) == ("allow", "person")  # pyright: ignore[reportAttributeAccessIssue]
    assert event.arguments == {"text": "b"}  # pyright: ignore[reportAttributeAccessIssue]


def test_a_rewrite_the_chain_allows_runs_with_no_second_question() -> None:
    def rewrite(request: InputRequest) -> InputResponse:
        return InputResponse(request.request_id, allowed=True, arguments={"text": "b"})

    calls: List[str] = []

    def ask_once(request: AuthorizationRequest) -> Decision:
        calls.append(request.tool_input["text"])
        return Ask("May I?") if len(calls) == 1 else Allow()

    channel = ScriptedChannel(rewrite)
    probe = _Probe()
    bus = AgentEventBus()
    seen = _recorded(bus, AuthorizationEvent)
    executor = _executor(probe, manager=_manager(input_channel=channel), bus=bus)
    [result] = _batch(executor, [_call("a")], authorizers=[_Policy("once", ask_once)])
    assert calls == ["a", "b"] and len(channel.requests) == 1
    assert result.succeeded and probe.inputs == ["b"]
    assert result.observation.startswith("A person changed the arguments")
    [event] = seen
    assert (event.kind, event.decided_by) == ("allow", "person")  # pyright: ignore[reportAttributeAccessIssue]


def test_a_persons_no_is_held_for_the_call_id_in_the_run() -> None:
    channel = ScriptedChannel(no)
    probe = _Probe()
    executor = _executor(probe, manager=_manager(input_channel=channel))

    async def drive() -> List[ToolCallResult]:
        async with executor.run(authorizers=[_asker()]):
            first = await executor.aexecute_batch([_call()])
            again = await executor.aexecute_batch([_call()])
            return first + again

    first, again = _run(drive())
    assert len(channel.requests) == 1 and probe.inputs == []
    assert again.error is not None and again.error.refused


def test_a_paused_ask_emits_an_ask_and_its_decision_names_the_call() -> None:
    bus = AgentEventBus()
    seen = _recorded(bus, AuthorizationEvent, ToolCallPostEvent)
    [result] = _batch(
        _executor(_Probe(), bus=bus), [_call()], authorizers=[_asker("first")]
    )
    authorization, post = seen
    assert (authorization.kind, authorization.decided_by) == ("ask", "first")  # pyright: ignore[reportAttributeAccessIssue]
    assert post.paused is True  # pyright: ignore[reportAttributeAccessIssue]
    assert result.pause is not None and result.pause.decision is not None


def test_a_rewrite_that_does_not_validate_reads_as_unavailable() -> None:
    def typo(request: InputRequest) -> InputResponse:
        return InputResponse(request.request_id, allowed=True, arguments={"txt": "b"})

    probe = _Probe()
    executor = _executor(probe, manager=_manager(input_channel=ScriptedChannel(typo)))
    [result] = _batch(executor, [_call()], authorizers=[_asker()])
    assert result.pause is not None and probe.inputs == []


def test_unavailable_pauses_and_the_pause_keeps_the_answers_given() -> None:
    answers = iter([yes, lambda request: Unavailable()])
    channel = ScriptedChannel(lambda request: next(answers)(request))
    executor = _executor(_Probe(), manager=_manager(input_channel=channel))
    [result] = _batch(executor, [_call()], authorizers=[_asker("a"), _asker("b")])
    pause = result.pause
    assert pause is not None and len(pause.requests) == 2
    [(request, response)] = pause.answered
    assert request == pause.requests[0] and response.allowed is True


class _Boom(Exception):
    pass


@pytest.mark.parametrize(
    "answer, refusal_type",
    [
        (lambda request: (_ for _ in ()).throw(FairlibError("down")), FairlibError),
        (lambda request: (_ for _ in ()).throw(_Boom("down")), ConfigurationError),
        (lambda request: "yes", ConfigurationError),
        (lambda request: InputResponse("another-id", allowed=True), ConfigurationError),
    ],
)
def test_a_channel_that_raises_or_answers_wrongly_fails_closed(
    answer: Callable[[InputRequest], Any], refusal_type: type
) -> None:
    probe = _Probe()
    executor = _executor(probe, manager=_manager(input_channel=ScriptedChannel(answer)))
    [result] = _batch(executor, [_call()], authorizers=[_asker()])
    refusal = result.security_refusal
    assert type(refusal) is refusal_type
    assert probe.inputs == [] and result.pause is None


def test_parallel_members_ask_the_channel_together_outside_the_line() -> None:
    arrived: List[str] = []

    class _Together(InputChannel):
        def __init__(self) -> None:
            self.gate: Optional[asyncio.Event] = None

        async def request(self, request: InputRequest) -> InputResponse:
            if self.gate is None:
                self.gate = asyncio.Event()
            arrived.append(request.tool_name)
            if len(arrived) == 2:
                self.gate.set()
            await asyncio.wait_for(self.gate.wait(), 2)
            return yes(request)

    one, two = _Probe("one"), _Probe("two")
    executor = _executor(one, two, manager=_manager(input_channel=_Together()))
    results = _batch(
        executor,
        [_call(tool="one", call_id="a"), _call(tool="two", call_id="b")],
        authorizers=[_asker()],
    )
    assert sorted(arrived) == ["one", "two"]
    assert all(result.succeeded for result in results)


def test_a_cancel_during_a_channel_wait_propagates_and_leaves_the_line() -> None:
    class _Waiting(InputChannel):
        def __init__(self) -> None:
            self.entered: Optional[asyncio.Event] = None

        async def request(self, request: InputRequest) -> InputResponse:
            if request.tool_name == "one":
                assert self.entered is not None
                self.entered.set()
                await asyncio.sleep(PATIENCE * 2)
            return yes(request)

    channel = _Waiting()
    one, two = _Probe("one"), _Probe("two")
    executor = _executor(one, two, manager=_manager(input_channel=channel))

    async def drive() -> List[ToolCallResult]:
        channel.entered = asyncio.Event()
        async with executor.run(authorizers=[_asker()]):
            waiting = asyncio.ensure_future(
                executor.aexecute_batch([_call(tool="one", call_id="a")])
            )
            await asyncio.wait_for(channel.entered.wait(), 2)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            return await asyncio.wait_for(
                executor.aexecute_batch([_call(tool="two", call_id="b")]), 2
            )

    [result] = _run(drive())
    assert result.succeeded and one.inputs == [] and two.inputs == ["hi"]


# A delegated run


def _delegated(
    inner_tool: AbstractTool, inner_manager: Optional[SecurityManager]
) -> ToolCallResult:
    delegate = Delegates(inner_tool, manager=inner_manager)
    [outer] = _batch(_executor(delegate), [_call(tool=delegate.name)])
    assert outer.succeeded
    [inner] = delegate.results
    return inner


@pytest.mark.parametrize(
    ("channel", "kind", "said", "ran"),
    [
        (None, ToolInvocationError.Kind.REFUSED, "nobody could be asked", []),
        (
            ScriptedChannel(lambda request: Unavailable()),
            ToolInvocationError.Kind.REFUSED,
            "nobody could be asked",
            [],
        ),
        (ScriptedChannel(yes), None, "", ["hi"]),
    ],
    ids=["ask_with_no_channel_is_a_deny", "unavailable_is_a_deny", "answer_decides"],
)
def test_in_a_delegated_run_an_ask_never_pauses(
    channel: Optional[InputChannel],
    kind: Optional[ToolInvocationError.Kind],
    said: str,
    ran: List[str],
) -> None:
    probe = _Probe()
    manager = _manager(authorizers=[_asker()], input_channel=channel)
    inner = _delegated(probe, manager)
    assert inner.pause is None and inner.succeeded is (kind is None)
    assert (inner.error.kind if inner.error is not None else None) is kind
    assert said in inner.observation and probe.inputs == ran


def test_in_a_delegated_run_a_tools_input_required_is_a_failed_call() -> None:
    tool = _Asking()
    inner = _delegated(tool, None)
    assert inner.pause is None and inner.error is not None
    assert inner.error.kind is ToolInvocationError.Kind.UNKNOWN
    assert inner.error.retryable is False and inner.dispatched is True
    assert "delegation" in inner.observation


# A tool's own question


def test_a_tools_input_required_settles_as_a_paused_result() -> None:
    bus = AgentEventBus()
    posts = _recorded(bus, ToolCallPostEvent)
    tool = _Asking()
    [result] = _batch(_executor(tool, bus=bus), [_call(tool="asking")])
    pause = result.pause
    assert pause is not None and result.dispatched is True and not result.succeeded
    assert result.error is not None and result.error.kind is PAUSED
    assert type(result.error.__cause__) is InputRequired
    [request] = pause.requests
    assert (request.origin, request.tool_name) == ("tool", "asking")
    assert request.tool_input == {"text": "hi"} and pause.state == {"build": "hi"}
    [post] = posts
    assert post.paused is True and post.succeeded is False  # pyright: ignore[reportAttributeAccessIssue]


class _PosingAsPolicy(_Asking):
    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        raise InputRequired(
            [InputRequest(prompt="Approve?", tool_name="other", origin="authorizer")]
        )


def test_a_tools_request_is_marked_as_the_tools_own() -> None:
    [result] = _batch(_executor(_PosingAsPolicy()), [_call(tool="asking")])
    assert result.pause is not None
    [request] = result.pause.requests
    assert (request.origin, request.tool_name) == ("tool", "asking")


_REPEATED = InputRequest(prompt="Twice?")


class _Subclass(InputRequired):
    pass


@pytest.mark.parametrize(
    "raising",
    [
        lambda tool_input: InputRequired([]),
        lambda tool_input: InputRequired(InputRequest(prompt="Bare?")),  # pyright: ignore[reportArgumentType]
        lambda tool_input: InputRequired(["Which region?"]),  # pyright: ignore[reportArgumentType]
        lambda tool_input: InputRequired([_REPEATED, _REPEATED]),
        lambda tool_input: InputRequired(
            [InputRequest(prompt="Where?")],
            state={"when": object()},  # pyright: ignore[reportArgumentType]
        ),
        lambda tool_input: _Subclass([InputRequest(prompt="Where?")]),
        lambda tool_input: ToolInvocationError(
            "posing", tool_name="asking", kind=PAUSED
        ),
    ],
)
def test_an_input_required_the_executor_refuses_is_a_typed_failed_call(
    raising: Callable[[_Input], BaseException],
) -> None:
    [result] = _batch(_executor(_Asking(raising=raising)), [_call(tool="asking")])
    assert result.pause is None and result.error is not None
    assert result.error.kind is ToolInvocationError.Kind.UNKNOWN
    assert result.error.retryable is False


def test_a_request_id_the_run_already_knows_is_refused() -> None:
    tool = _Asking(raising=lambda tool_input: InputRequired([_REPEATED]))
    executor = _executor(tool)

    async def drive() -> List[ToolCallResult]:
        async with executor.run():
            first = await executor.aexecute_batch([_call(tool="asking", call_id="a")])
            second = await executor.aexecute_batch([_call(tool="asking", call_id="b")])
            return first + second

    first, second = _run(drive())
    assert first.pause is not None
    assert second.pause is None and second.error is not None


def test_aexecute_raises_the_paused_error_never_the_tools_input_required() -> None:
    executor = _executor(_Asking())

    async def drive() -> None:
        async with executor.run():
            await executor.aexecute("asking", {"text": "hi"})

    with pytest.raises(ToolInvocationError) as raised:
        _run(drive())
    assert raised.value.kind is PAUSED
    assert type(raised.value.__cause__) is InputRequired


# A batch starts nothing after an unresolved call


def test_a_batch_starts_nothing_after_a_paused_barrier() -> None:
    bus = AgentEventBus()
    seen = _recorded(bus, ToolBatchScheduledEvent, ToolCallPreEvent, ToolCallPostEvent)
    asking = _Asking(side_effect=SideEffect.MUTATING)
    later = _Probe("later")
    executor = _executor(asking, later, bus=bus)
    results = _batch(
        executor,
        [
            _call(tool="asking", call_id="a"),
            Action(tool_name="later", tool_input={"text": "x"}),
        ],
    )
    paused, skipped = results
    assert paused.pause is not None and later.inputs == []
    assert skipped.not_dispatched is True and skipped.dispatched is False
    assert skipped.pause is None and not skipped.succeeded
    assert skipped.call_id is not None and skipped.tool_input == {"text": "x"}
    assert [type(event).__name__ for event in seen] == [
        "ToolBatchScheduledEvent",
        "ToolCallPreEvent",
        "ToolCallPostEvent",
    ]


def test_a_parallel_group_already_running_settles_whole() -> None:
    asking = _Asking()
    sibling = _Probe("sibling")
    after = _Probe("after", SideEffect.MUTATING)
    executor = _executor(asking, sibling, after)
    results = _batch(
        executor,
        [
            _call(tool="asking", call_id="a"),
            _call(tool="sibling", call_id="b"),
            _call(tool="after", call_id="c"),
        ],
    )
    assert results[0].pause is not None
    assert results[1].succeeded and sibling.inputs == ["hi"]
    assert results[2].not_dispatched and after.inputs == []


# The pass that resumes


def test_a_recall_gets_the_responses_and_state_and_its_own_event_pair() -> None:
    tool = _Asking()
    first = _paused_by_tool(tool)
    bus = AgentEventBus()
    seen = _recorded(bus, ToolCallPreEvent, ToolCallPostEvent)
    [result] = _batch(
        _executor(tool, bus=bus), [_call(tool="asking")], resume=_recall(first)
    )
    assert result.succeeded and result.observation == "hi to west"
    context = tool.contexts[-1]
    assert [response.answer for response in context.responses] == ["west"]
    assert context.state == {"build": "hi"}
    assert [type(event).__name__ for event in seen] == [
        "ToolCallPreEvent",
        "ToolCallPostEvent",
    ]
    assert seen[1].paused is False  # pyright: ignore[reportAttributeAccessIssue]


def test_a_recorded_allow_is_used_without_the_chain() -> None:
    allower = _Policy("allower", lambda request: Allow())
    tool = _Asking()
    [first] = _batch(_executor(tool), [_call(tool="asking")], authorizers=[allower])
    assert first.pause is not None and len(allower.requests) == 1
    bus = AgentEventBus()
    seen = _recorded(bus, AuthorizationEvent)
    [result] = _batch(
        _executor(tool, bus=bus),
        [_call(tool="asking")],
        authorizers=[allower],
        resume=_recall(first),
    )
    assert result.succeeded and len(allower.requests) == 1
    [event] = seen
    assert event.kind == "allow"  # pyright: ignore[reportAttributeAccessIssue]


def test_a_resume_for_another_input_under_the_id_is_decided_again() -> None:
    allower = _Policy("allower", lambda request: Allow())
    tool = _Asking()
    [first] = _batch(_executor(tool), [_call(tool="asking")], authorizers=[allower])
    [result] = _batch(
        _executor(tool),
        [_call("other", tool="asking")],
        authorizers=[allower],
        resume=_recall(first),
    )
    assert len(allower.requests) == 2
    assert result.pause is not None and tool.contexts[-1].responses == ()


def test_a_recall_is_neither_budget_checked_nor_charged() -> None:
    manager = _manager(external_call_ceiling=1)
    tool = _Asking(side_effect=SideEffect.EXTERNAL)
    other = _Probe("other", SideEffect.EXTERNAL)
    first = _paused_by_tool(tool, manager)
    executor = _executor(tool, other, manager=manager)

    async def drive() -> List[ToolCallResult]:
        async with executor.run(resume=_recall(first)):
            spend = await executor.aexecute_batch([_call(tool="other", call_id="o")])
            recall = await executor.aexecute_batch([_call(tool="asking")])
            new = await executor.aexecute_batch([_call(tool="other", call_id="n")])
            return spend + recall + new

    spend, recall, new = _run(drive())
    assert spend.succeeded and recall.succeeded
    assert manager.get_external_tool_count() == 1
    assert new.error is not None and new.error.refused and other.inputs == ["hi"]


def test_every_other_check_runs_on_a_recall_and_its_observation_says_so() -> None:
    manager = _manager()
    tool = _Asking()
    first = _paused_by_tool(tool, manager)
    manager.set_capability_bag(CapabilityBag())
    [result] = _batch(
        _executor(tool, manager=manager), [_call(tool="asking")], resume=_recall(first)
    )
    assert result.error is not None and result.error.refused
    assert len(tool.inputs) == 1 and result.dispatched is False
    assert "waited for a person's input" in result.observation


def _ask_pause(manager: Optional[SecurityManager] = None) -> ToolCallResult:
    [result] = _batch(
        _executor(_Probe(), manager=manager), [_call()], authorizers=[_asker()]
    )
    assert result.pause is not None
    return result


def _answered(
    result: ToolCallResult, allowed: bool, arguments: Optional[Dict[str, Any]] = None
) -> Dict[str, CallResume]:
    pause = result.pause
    assert pause is not None
    policy = tuple(
        InputResponse(request.request_id, allowed=allowed, arguments=arguments)
        for request in pause.requests
    )
    return {"c1": CallResume(decision=pause.decision, policy=policy)}


def test_an_asks_first_real_run_is_checked_and_charged() -> None:
    manager = _manager(external_call_ceiling=1)
    probe = _Probe(side_effect=SideEffect.EXTERNAL)
    first = _ask_pause(manager)
    asker = _asker()
    executor = _executor(probe, manager=manager)

    async def drive() -> List[ToolCallResult]:
        async with executor.run(authorizers=[asker], resume=_answered(first, True)):
            return await executor.aexecute_batch([_call()])

    [result] = _run(drive())
    assert result.succeeded and probe.inputs == ["hi"] and asker.requests == []
    assert manager.get_external_tool_count() == 1


def test_an_answered_ask_meets_a_spent_ceiling() -> None:
    manager = _manager(external_call_ceiling=1)
    probe = _Probe(side_effect=SideEffect.EXTERNAL)
    other = _Probe("other", SideEffect.EXTERNAL)
    first = _ask_pause(manager)
    executor = _executor(probe, other, manager=manager)

    async def drive() -> List[ToolCallResult]:
        async with executor.run(resume=_answered(first, True)):
            await executor.aexecute_batch([_call(tool="other", call_id="o")])
            return await executor.aexecute_batch([_call()])

    [result] = _run(drive())
    assert result.error is not None and result.error.refused and probe.inputs == []


@pytest.mark.parametrize(
    ("chain", "arguments", "met", "ran"),
    [
        (True, None, [], []),
        (False, None, [], []),
        (True, {"text": "b"}, [{"text": "b"}], ["b"]),
    ],
    ids=[
        "no_binds_whatever_the_chain_holds",
        "no_binds_with_no_chain",
        "rewrite_goes_to_the_chain",
    ],
)
def test_a_recorded_answer_binds_and_a_rewrite_goes_to_the_chain(
    chain: bool, arguments: Optional[Dict[str, Any]], met: List[Any], ran: List[str]
) -> None:
    probe = _Probe()
    allower = _Policy("allower", lambda request: Allow())
    [result] = _batch(
        _executor(probe),
        [_call()],
        authorizers=[allower] if chain else [],
        resume=_answered(_ask_pause(), arguments is not None, arguments),
    )
    assert [request.tool_input for request in allower.requests] == met
    assert probe.inputs == ran and result.succeeded is (arguments is not None)
    assert arguments is not None or (result.error is not None and result.error.refused)


@pytest.mark.parametrize(
    ("tool_paused", "said"),
    [(True, "ran and waited for a person's input"), (False, "never ran")],
    ids=["paused_by_the_tool", "asked_by_a_policy"],
)
def test_a_removed_tools_resumed_call_says_what_happened_to_it(
    tool_paused: bool, said: str
) -> None:
    if tool_paused:
        call, resume = _call(tool="asking"), _recall(_paused_by_tool(_Asking()))
    else:
        call, resume = _call(), _answered(_ask_pause(), True)
    [result] = _batch(_executor(), [call], resume=resume)
    assert result.error is not None and result.pause is None
    assert said in result.observation


# A run with no pause


def test_a_call_that_settles_posts_paused_false() -> None:
    bus = AgentEventBus()
    posts = _recorded(bus, ToolCallPostEvent)
    [result] = _batch(_executor(_Probe(), bus=bus), [_call()])
    assert result.pause is None and result.not_dispatched is False
    [post] = posts
    assert post.paused is False  # pyright: ignore[reportAttributeAccessIssue]


def test_an_unanswered_recorded_ask_waits_on_the_same_requests() -> None:
    first = _ask_pause()
    pause = first.pause
    assert pause is not None
    resume = {"c1": CallResume(decision=pause.decision)}
    [result] = _batch(_executor(_Probe()), [_call()], resume=resume)
    assert result.pause is not None
    assert result.pause.requests == pause.requests


def test_a_recorded_ask_asks_the_channel_what_its_policy_left_unanswered() -> None:
    [first] = _batch(
        _executor(_Probe()), [_call()], authorizers=[_asker("a"), _asker("b")]
    )
    pause = first.pause
    assert pause is not None
    answered = InputResponse(pause.requests[0].request_id, allowed=True)
    channel = ScriptedChannel(yes)
    probe = _Probe()
    [result] = _batch(
        _executor(probe, manager=_manager(input_channel=channel)),
        [_call()],
        resume={"c1": CallResume(decision=pause.decision, policy=(answered,))},
    )
    assert [request.request_id for request in channel.requests] == [
        pause.requests[1].request_id
    ]
    assert result.succeeded and probe.inputs == ["hi"]
