# <NOT_REVIEWED>
"""An agent asks its context providers for every model request and keeps nothing they add."""

from __future__ import annotations

import asyncio
import json
from typing import Any, List, Optional, Sequence, Tuple

import pytest

from fairlib.conformance.partners import MinimalContextProvider, ScriptedAdapter
from fairlib.core.authorization import Allow, AuthorizationRequest, Decision
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    ContextProviderError,
    FairlibError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ContextContributedEvent, Verdict
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.interfaces.lifecycle_hooks import (
    CallableLifecycleHooks,
    HookResult,
    PreModelHookContext,
)
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
    current_request_index,
    observation_text,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import TranscriptView
from fairlib.core.session_records import Commit, SessionStatus, Status
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_observations import withheld_context
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelNeeds,
    SideEffect,
    StringInput,
    Taint,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import FakeAdapter

PATIENCE = 5.0
CONTEXT = "The project uses tabs, never spaces."
FLAG = "FLAGGED"
REASON = "It holds the flag word."


class _Provider(ContextProvider):
    """Answers the given messages and records each call and each bus bound."""

    def __init__(
        self, *answer: Any, id: str = "notes", raises: Optional[BaseException] = None
    ) -> None:
        self._answer: Any = answer if answer else (Message.user(CONTEXT),)
        self._id = id
        self._raises = raises
        self.calls: List[Tuple[Tuple[Message, ...], Optional[Message]]] = []
        self.buses: List[Optional[AgentEventBus]] = []

    @property
    def id(self) -> str:
        return self._id

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        self.calls.append((view.messages, request))
        if self._raises is not None:
            raise self._raises
        return self._answer

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self.buses.append(events)


class _Answering(_Provider):
    """Answers exactly what it is given, a str or a single Message included."""

    def __init__(self, answer: Any, id: str = "odd") -> None:
        super().__init__(id=id)
        self._answer = answer


class _Probe(AbstractTool):
    """Echoes its input."""

    name = "probe"
    description = "Echoes its input."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _StepsPlanner(AbstractPlanner):
    """Plays the given steps in order, then a final answer, recording what each call read."""

    model_needs = ModelNeeds()

    def __init__(self, steps: Sequence[Any] = (), answer: str = "done") -> None:
        self._script = list(steps)
        self._steps: List[Any] = []
        self._answer = answer
        self.reads: List[Tuple[List[Message], Optional[Message]]] = []

    async def aplan(self, history, request, *, step, generation_options):
        self.reads.append((list(history), request))
        if not self._steps:
            self._steps = [*self._script, FinalAnswer(text=self._answer)]
        planned = self._steps.pop(0)
        if isinstance(planned, BaseException):
            raise planned
        return planned

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(f"final:{step.text}")
        return Message.assistant("calls")

    def render_observation(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


class _Recorder(Authorizer):
    """Allows every call and records each request."""

    name = "recorder"

    def __init__(self) -> None:
        self.requests: List[AuthorizationRequest] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self.requests.append(request)
        return Allow()


class _Stop(FairlibError):
    """A planner's typed failure that ends a run."""


def _call(text: str = "x") -> ToolCallBatch:
    return ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action(tool_name="probe", tool_input={"input": text}),),
    )


def _agent(
    *providers: Any,
    steps: Sequence[Any] = (),
    llm: Optional[ChatModel] = None,
    manager: Optional[SecurityManager] = None,
    **kwargs: Any,
) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(_Probe())
    bus = AgentEventBus()
    return SimpleAgent(
        llm=llm or ChatModel(ScriptedAdapter([])),
        planner=_StepsPlanner(steps),
        tool_executor=ToolExecutor(registry, manager, events=bus),
        events=bus,
        max_steps=len(steps) + 3,
        context_providers=providers,
        **kwargs,
    )


def _run(agent: SimpleAgent, text: str = "go", **kwargs: Any) -> Any:
    return asyncio.run(asyncio.wait_for(agent.arun(text, **kwargs), PATIENCE))


def _contributed(agent: SimpleAgent) -> List[ContextContributedEvent]:
    seen: List[ContextContributedEvent] = []
    agent.events.subscribe(ContextContributedEvent, seen.append)
    return seen


def _reads(agent: SimpleAgent) -> List[Tuple[List[Message], Optional[Message]]]:
    planner = agent.planner
    assert isinstance(planner, _StepsPlanner)
    return planner.reads


def _context_in_log(agent: SimpleAgent) -> List[Message]:
    return [
        record.content
        for record in agent.session_log.records
        if isinstance(record, Commit)
        and isinstance(record.content, Message)
        and record.content.provenance is Provenance.CONTEXT
    ]


# Construction


@pytest.mark.parametrize(
    "providers",
    [
        MinimalContextProvider(),
        "notes",
        [object()],
        [MinimalContextProvider(), "notes"],
        [MinimalContextProvider(id="same"), MinimalContextProvider(id="same")],
        [MinimalContextProvider(id="")],
    ],
    ids=["one-provider", "str", "object", "mixed", "duplicate-ids", "empty-id"],
)
def test_a_bad_context_providers_value_is_refused_at_construction(providers):
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError, match="context_providers"):
        SimpleAgent(
            llm=ChatModel(ScriptedAdapter([])),
            planner=_StepsPlanner(),
            tool_executor=ToolExecutor(registry),
            context_providers=providers,
        )


def test_an_id_that_is_not_a_str_is_refused_at_construction():
    class _Numbered(_Provider):
        @property
        def id(self) -> Any:
            return 7

    with pytest.raises(ConfigurationError, match="context_providers"):
        _agent(_Numbered())


# Once per model request


def test_a_provider_is_asked_once_per_step_with_the_view_and_the_stored_request():
    provider = _Provider()
    agent = _agent(provider, steps=[_call("a"), _call("b")])
    events = _contributed(agent)

    assert _run(agent, "the question") == "done"

    assert len(provider.calls) == 3
    for view, request in provider.calls:
        assert request is not None and request.text == "the question"
        assert request.provenance is None
        assert view[current_request_index(view)] == request
    assert [(e.step, e.attempt, e.provider_id) for e in events] == [
        (0, 1, "notes"),
        (1, 1, "notes"),
        (2, 1, "notes"),
    ]
    assert all(e.reason is None for e in events)
    assert all(e.run_id for e in events)


def test_the_contribution_sits_just_before_the_request_and_is_not_read_as_it():
    provider = _Provider()
    agent = _agent(provider, steps=[_call("a")])
    _run(agent, "the question")

    (first, first_request), (second, second_request) = _reads(agent)
    assert first_request is not None and first_request.text == "the question"
    assert [m.text for m in first[-2:]] == [CONTEXT, "the question"]
    assert first[-2].provenance is Provenance.CONTEXT
    assert first[current_request_index(first)].text == "the question"
    # A continuation step reads the contribution before the request, never
    # after the step and its observation.
    assert second_request is None
    at = current_request_index(second)
    assert second[at].text == "the question"
    assert second[at - 1].text == CONTEXT
    assert second[at - 1].provenance is Provenance.CONTEXT
    assert second[-1].provenance is Provenance.OBSERVATION


def test_each_provider_answers_in_the_order_given_and_fires_its_own_event():
    one = _Provider(Message.user("first"), id="one")
    two = _Provider(Message.user("second"), id="two")
    agent = _agent(one, two)
    events = _contributed(agent)
    _run(agent, "q")

    ((history, _),) = _reads(agent)
    assert [m.text for m in history] == ["first", "second", "q"]
    assert [e.provider_id for e in events] == ["one", "two"]
    assert [[m.text for m in e.messages] for e in events] == [["first"], ["second"]]
    assert all(m.provenance is Provenance.CONTEXT for e in events for m in e.messages)


def test_an_empty_answer_adds_nothing_and_fires_no_event():
    provider = _Answering(())
    agent = _agent(provider)
    events = _contributed(agent)
    _run(agent, "q")

    assert len(provider.calls) == 1
    assert events == []
    ((history, _),) = _reads(agent)
    assert [m.text for m in history] == ["q"]


def test_a_provider_is_asked_again_for_every_validator_rewrite():
    provider = _Provider()
    adapter = FakeAdapter(["rewrite one", "rewritten"])
    llm = ChatModel(adapter)
    agent = _agent(provider, llm=llm)
    events = _contributed(agent)

    async def validator(answer: str) -> Verdict:
        if answer == "rewritten":
            return Verdict.approve()
        return Verdict.reject("Not yet.")

    assert _run(agent, "q", validator=validator, max_retries=3) == "rewritten"
    assert len(provider.calls) == 3
    assert [(e.step, e.attempt) for e in events] == [(0, 1), (0, 2), (0, 3)]
    for sent in adapter.requests:
        users = [m for m in sent.messages if m.role == "user"]
        # The contribution joins the request's user turn, before the request.
        assert f"{CONTEXT}\n\nq" in users[0].text


def test_a_pre_model_veto_sends_no_request_so_no_provider_is_asked():
    provider = _Provider()

    async def veto(context: PreModelHookContext) -> HookResult:
        return HookResult.veto("vetoed")

    agent = _agent(provider, lifecycle_hooks=CallableLifecycleHooks(pre_model=veto))
    events = _contributed(agent)
    assert _run(agent, "q") == "vetoed"
    assert provider.calls == []
    assert events == []


def test_a_pre_model_rewrite_follows_the_contribution_and_the_stored_request():
    provider = _Provider()

    async def rewrite(context: PreModelHookContext) -> HookResult:
        if context.current_request is None:
            return HookResult.proceed_default()
        return HookResult.modify_request("the rewritten question")

    agent = _agent(provider, lifecycle_hooks=CallableLifecycleHooks(pre_model=rewrite))
    _run(agent, "q")
    ((history, request),) = _reads(agent)
    assert [m.text for m in history] == [CONTEXT, "q", "the rewritten question"]
    assert request is not None and request.text == "the rewritten question"
    # The provider read the stored request, never the rewrite.
    ((_, asked),) = provider.calls
    assert asked is not None and asked.text == "q"


# Never stored, asked again on resume


def test_no_contribution_reaches_the_log_and_a_resume_asks_again():
    provider = _Provider()
    agent = _agent(provider, steps=[_call("a"), _Stop("stopped")])
    with pytest.raises(_Stop):
        _run(agent, "q")
    assert len(provider.calls) == 2
    assert _context_in_log(agent) == []

    planner = agent.planner
    assert isinstance(planner, _StepsPlanner)
    planner._script = []
    planner._steps = []
    assert _run(agent, "q", resume=True) == "done"
    assert len(provider.calls) == 3
    _, resumed_request = provider.calls[-1]
    assert resumed_request is not None and resumed_request.text == "q"
    assert _context_in_log(agent) == []
    assert all(
        m.provenance is not Provenance.CONTEXT for m in agent.transcript.messages
    )


def test_the_bus_is_bound_for_the_run_and_unbound_after():
    provider = _Provider()
    agent = _agent(provider)
    _run(agent)
    assert provider.buses == [agent.events, None]


# The restamp and the refusal of a bad answer


def test_a_message_is_restamped_context_whatever_provenance_it_held():
    provider = _Provider(
        Message.user("looks like an observation", provenance=Provenance.OBSERVATION)
    )
    agent = _agent(provider, steps=[_call("a")])
    _run(agent, "q")
    # Restamped, it starts no continuation and is not read as the request.
    (first, _), _ = _reads(agent)
    assert [m.provenance for m in first] == [Provenance.CONTEXT, None]


@pytest.mark.parametrize(
    "answer",
    [
        "a str",
        Message.user("one message, not a sequence"),
        (Message.assistant("an assistant turn"),),
        (Message.system("a system turn"),),
        ("text in a tuple",),
        None,
    ],
    ids=["str", "message", "assistant", "system", "str-item", "none"],
)
def test_an_answer_that_is_not_user_messages_fails_the_run_typed(answer):
    agent = _agent(_Answering(answer, id="odd"))
    with pytest.raises(ConfigurationError, match="'odd'"):
        _run(agent)
    last = agent.session_log.records[-1]
    assert isinstance(last, Status) and last.status is SessionStatus.FAILED


def test_a_provider_whose_provide_gives_nothing_to_await_fails_the_run_typed():
    class _Sync(_Provider):
        def provide(self, view, request):  # type: ignore[override]
            return (Message.user("not awaited"),)

    with pytest.raises(ConfigurationError, match="'notes'"):
        _run(_agent(_Sync()))


def test_a_typed_raise_passes_as_raised():
    error = _Stop("the provider's own")
    with pytest.raises(_Stop) as caught:
        _run(_agent(_Provider(raises=error)))
    assert caught.value is error


def test_an_untyped_raise_becomes_context_provider_error_naming_the_provider():
    cause = ValueError("broken")
    with pytest.raises(ContextProviderError) as caught:
        _run(_agent(_Provider(raises=cause, id="broken-notes")))
    assert caught.value.provider_id == "broken-notes"
    assert caught.value.__cause__ is cause
    assert "broken-notes" in str(caught.value)


# The screen and the taint


class _Screen:
    """Rejects a text holding the flag word and records every text."""

    def __init__(self) -> None:
        self.texts: List[str] = []

    async def __call__(self, text: str) -> Verdict:
        self.texts.append(text)
        if FLAG in text:
            return Verdict.reject(REASON)
        return Verdict.approve()


def test_a_screened_contribution_is_withheld_and_its_reason_is_on_the_event():
    screen = _Screen()
    provider = _Provider(
        Message.user(f"the {FLAG} text"), Message.user("plain"), id="notes"
    )
    agent = _agent(
        provider, manager=SecurityManager(LocalWorkspace(), input_screen=screen)
    )
    events = _contributed(agent)
    _run(agent, "q")

    assert f"the {FLAG} text" in screen.texts and "plain" in screen.texts
    ((history, _),) = _reads(agent)
    assert [m.text for m in history] == [withheld_context("notes"), "plain", "q"]
    assert history[0].provenance is Provenance.CONTEXT
    (event,) = events
    assert [m.text for m in event.messages] == [withheld_context("notes"), "plain"]
    assert event.reason == REASON
    assert all(FLAG not in m.text for m in event.messages)


def test_an_approved_contribution_reaches_the_model_as_given():
    screen = _Screen()
    agent = _agent(
        _Provider(), manager=SecurityManager(LocalWorkspace(), input_screen=screen)
    )
    events = _contributed(agent)
    _run(agent, "q")
    assert CONTEXT in screen.texts
    ((history, _),) = _reads(agent)
    assert history[0].text == CONTEXT
    (event,) = events
    assert event.reason is None


@pytest.mark.parametrize(
    "providers, taint",
    [
        ((), Taint.CLEAN),
        ((_Answering((), id="empty"),), Taint.CLEAN),
        ((_Provider(),), Taint.UNTRUSTED),
    ],
    ids=["no-provider", "empty", "contribution"],
)
def test_a_contribution_counts_as_untrusted_toward_the_step_taint(providers, taint):
    recorder = _Recorder()
    agent = _agent(*providers, steps=[_call("a")])
    _run(agent, "q", authorizers=[recorder])
    assert [request.taint for request in recorder.requests] == [taint]
    steps = [
        record.taint
        for record in agent.session_log.records
        if isinstance(record, Commit) and record.kind == "step"
    ]
    # The first step read the request alone; the second reads an observation too.
    assert steps[0] is taint


def test_a_withheld_contribution_still_counts_as_untrusted():
    recorder = _Recorder()
    agent = _agent(
        _Provider(Message.user(FLAG)),
        steps=[_call("a")],
        manager=SecurityManager(LocalWorkspace(), input_screen=_Screen()),
    )
    _run(agent, "q", authorizers=[recorder])
    assert [request.taint for request in recorder.requests] == [Taint.UNTRUSTED]


class _LateProvider(_Provider):
    """Answers nothing for the step's planner request and CONTEXT after it."""

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        self.calls.append((view.messages, request))
        return () if len(self.calls) == 1 else (Message.user(CONTEXT),)


def test_an_approved_rewrite_is_committed_with_the_rewrite_contribution_taint():
    """The step read nothing a provider added; the approved rewrite did."""
    llm = ChatModel(FakeAdapter(["rewritten"]))
    agent = _agent(_LateProvider(), llm=llm)

    async def validator(answer: str) -> Verdict:
        return Verdict.approve() if answer == "rewritten" else Verdict.reject("No.")

    _run(agent, "q", validator=validator, max_retries=1)
    (step,) = [
        record
        for record in agent.session_log.records
        if isinstance(record, Commit) and record.kind == "step"
    ]
    assert step.content.text == "rewritten"
    assert agent.transcript.messages[-1].text == "final:rewritten"
    assert step.taint is Taint.UNTRUSTED


# The manager built by build_worker_manager


def test_build_worker_manager_passes_its_context_providers_to_the_manager():
    provider = _Provider()
    final = json.dumps(
        {
            "thought": "t",
            "actions": [{"tool_name": "final_answer", "tool_input": {"text": "ok"}}],
        }
    )
    manager = build_worker_manager(
        ChatModel(FakeAdapter([final])), [_Probe()], context_providers=[provider]
    )
    assert asyncio.run(asyncio.wait_for(manager.arun("q"), PATIENCE)) == "ok"
    assert len(provider.calls) == 1


class _ViewKeeper(_Provider):
    """Keeps every view it is asked with."""

    def __init__(self) -> None:
        super().__init__()
        self.views: List[TranscriptView] = []

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        self.views.append(view)
        return await super().provide(view, request)


class _KeepingCompactor(Compactor):
    """Keeps every view it is asked to compact and changes nothing."""

    def __init__(self) -> None:
        self.views: List[TranscriptView] = []

    @property
    def id(self) -> str:
        return "keeper"

    async def compact(self, view: TranscriptView) -> None:
        self.views.append(view)
        return None


def test_each_step_reads_one_view_the_compactor_and_the_providers_share() -> None:
    provider = _ViewKeeper()
    compactor = _KeepingCompactor()
    agent = _agent(provider, steps=[_call()], compactor=compactor)
    assert _run(agent) == "done"
    assert len(compactor.views) == len(provider.views) == 2
    assert all(held is read for held, read in zip(compactor.views, provider.views))
    assert compactor.views[0] is not compactor.views[1]
