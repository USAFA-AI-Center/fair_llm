# <NOT_REVIEWED>
"""The input channel suite, its minimal partner, and what makes each row fail."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import Any, Callable, FrozenSet, List, Optional

import pytest

import fairlib
import fairlib.conformance
from fairlib import InputChannelCase, check_conformance
from fairlib.conformance import CheckStatus, ConformanceReport
from fairlib.conformance.input_channels import SUITE
from fairlib.conformance.partners import (
    MinimalInputChannel,
    MinimalPlanner,
    MinimalWorkspace,
    ScriptedAdapter,
)
from fairlib.core import tool_executor
from fairlib.core.authorization import Allow, Ask, AuthorizationRequest, Decision
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.input_channel import InputChannel
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import (
    InputRequest,
    InputResponse,
    NeedsInput,
    Unavailable,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.conformance.executor_breaches import never_delegated
from tests.scripted_channel import ScriptedChannel, no, yes

# The longest a whole suite run may take; a call under test has its own bound.
_RUN_BOUND_S = 60.0
# The bound a planted channel runs under, so one that hangs costs little.
_CALL_BOUND_S = 5.0

_ROWS = [
    "request_is_a_coroutine_function",
    "request_cooperates_with_the_loop",
    "answers_a_response_naming_the_request_or_unavailable",
    "requests_awaited_at_once_each_get_their_own_answer",
    "answer_is_honoured",
    "a_tools_own_question_never_reaches_it",
    "derived_manager_shares_it",
    "a_worker_under_a_derived_manager_asks_through_it",
    "all_yes_runs_the_arguments_the_person_saw",
    "the_first_no_is_a_deny",
    "arguments_that_differ_go_to_the_chain_again",
    "arguments_that_do_not_validate_read_as_unavailable",
    "unavailable_pauses_a_call_of_the_run",
    "a_raise_or_a_wrong_answer_fails_the_run_closed",
    "a_worker_whose_manager_has_no_channel_reads_a_deny",
    "a_cancel_during_a_wait_propagates",
]

# The rows that read the case's channel; the rest use the suite's own.
_SUBJECT_ROWS = set(_ROWS[:8])


def _check(case: Any) -> ConformanceReport:
    async def bounded() -> ConformanceReport:
        return await asyncio.wait_for(check_conformance(case), _RUN_BOUND_S)

    return asyncio.run(bounded())


def _case(make: Callable[[], Any]) -> InputChannelCase:
    return InputChannelCase(make=make, timeout_seconds=_CALL_BOUND_S)


def _failed_rows(report: ConformanceReport) -> set:
    return {finding.check for finding in report.failures}


def _finding(report: ConformanceReport, row: str) -> Any:
    return next(f for f in report.findings if f.check == row)


# What a conforming channel reads.


def test_the_suite_holds_these_rows_in_this_order() -> None:
    assert [check.name for check in SUITE.checks] == _ROWS


def test_the_minimal_channel_conforms() -> None:
    report = _check(_case(MinimalInputChannel))
    assert report.ok, report.render()
    assert all(f.status is CheckStatus.PASSED for f in report.findings)
    assert report.render().startswith("MinimalInputChannel (InputChannel): conforms")


def test_the_cooperate_row_names_the_gap_and_the_member() -> None:
    finding = _finding(_check(_case(MinimalInputChannel)), _ROWS[1])
    assert finding.detail.startswith("the loop's largest gap was ")
    assert finding.detail.endswith(" ms, during request")


_CONFORMING = {
    "unavailable": lambda request: Unavailable(),
    "yes": yes,
    "no": no,
    "rewrite": lambda request: InputResponse(
        request.request_id, allowed=True, arguments={"text": "Another text."}
    ),
    "rewrite_that_does_not_validate": lambda request: InputResponse(
        request.request_id, allowed=True, arguments={"words": "Another text."}
    ),
}


# A channel may give any answer the contract names: every row holds the
# executor against each, so a channel that says Yes, No or rewrites is proven
# too.
@pytest.mark.parametrize("answer", list(_CONFORMING), ids=list(_CONFORMING))
def test_a_channel_of_any_answer_conforms(answer: str) -> None:
    report = _check(_case(lambda: ScriptedChannel(_CONFORMING[answer])))
    assert report.ok, report.render()


# What makes each row a channel can fail go red.


class _SyncRequest(InputChannel):
    """request is a plain function, so the executor has nothing to await."""

    def request(self, request: InputRequest) -> Any:  # type: ignore[override]
        return Unavailable()


class _HoldsTheLoop(InputChannel):
    """Holds the loop once, past the budget the suite allows."""

    blocked = False

    async def request(self, request: InputRequest) -> Any:
        if not self.blocked:
            self.blocked = True
            time.sleep(0.25)
        return Unavailable()


class _Broken(Exception):
    """What a planted channel raises."""


def _raises(request: InputRequest) -> Any:
    raise _Broken("the channel broke")


class _CrossTalk(InputChannel):
    """Keeps one request at a time, so requests awaited at once get the last one's answer."""

    def __init__(self) -> None:
        self._current: Optional[InputRequest] = None

    async def request(self, request: InputRequest) -> Any:
        self._current = request
        await asyncio.sleep(0)
        assert self._current is not None
        return InputResponse(self._current.request_id, allowed=True)


_BREACHES = [
    (_SyncRequest, "request_is_a_coroutine_function"),
    (_HoldsTheLoop, "request_cooperates_with_the_loop"),
    (
        lambda: ScriptedChannel(_raises),
        "answers_a_response_naming_the_request_or_unavailable",
    ),
    (
        lambda: ScriptedChannel(lambda request: "yes"),
        "answers_a_response_naming_the_request_or_unavailable",
    ),
    (
        lambda: ScriptedChannel(lambda request: InputResponse("another", allowed=True)),
        "answers_a_response_naming_the_request_or_unavailable",
    ),
    (_CrossTalk, "requests_awaited_at_once_each_get_their_own_answer"),
]


@pytest.mark.parametrize(
    ("planted", "row"),
    _BREACHES,
    ids=[f"{index}-{row}" for index, (_, row) in enumerate(_BREACHES)],
)
def test_a_planted_breach_fails_exactly_its_row(planted: Any, row: str) -> None:
    report = _check(_case(planted))
    assert _failed_rows(report) == {row}, report.render()


def test_a_raising_or_junk_channel_still_holds_the_executor_to_every_row_after() -> (
    None
):
    """The rows behind a manager judge the executor against what the channel gave, a raise included."""
    for rule in (_raises, lambda request: "yes"):
        report = _check(_case(lambda rule=rule: ScriptedChannel(rule)))
        for row in _ROWS[3:]:
            assert _finding(report, row).status is CheckStatus.PASSED, report.render()


def test_a_sync_request_leaves_the_rows_that_await_it_not_observed_naming_it() -> None:
    report = _check(_case(_SyncRequest))
    for row in sorted(_SUBJECT_ROWS - {_ROWS[0]}):
        finding = _finding(report, row)
        assert finding.status is CheckStatus.NOT_OBSERVED, report.render()
        assert "the request_is_a_coroutine_function row fails" in finding.detail
    for row in _ROWS[8:]:
        assert _finding(report, row).status is CheckStatus.PASSED, report.render()


def test_a_make_that_returns_one_object_twice_fails_every_row() -> None:
    shared = MinimalInputChannel()
    report = _check(_case(lambda: shared))
    assert _failed_rows(report) == set(_ROWS)


def test_the_case_and_the_partner_are_public() -> None:
    assert fairlib.InputChannelCase is InputChannelCase
    assert fairlib.conformance.InputChannelCase is InputChannelCase
    assert "InputChannelCase" in fairlib.__all__
    assert "InputChannelCase" in fairlib.conformance.__all__
    assert "MinimalInputChannel" in fairlib.conformance.partners.__all__


# What makes each row on the executor go red: one executor or manager seam
# broken at a time, each read through the suite.


def _drop_ask_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that waits for a person emits no AuthorizationEvent."""
    emit = ToolExecutor._emit_authorization

    def emitted(self: Any, action: Any, call_id: Any, kind: Any, *rest: Any) -> Any:
        if kind != "ask":
            emit(self, action, call_id, kind, *rest)

    monkeypatch.setattr(ToolExecutor, "_emit_authorization", emitted)


def _tool_question_posed_as_a_policys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool's own question is held as an authorizer's."""
    paused = ToolExecutor._tool_paused

    def posed(self: Any, tool_name: Any, exc: Any, model: Any, scope: Any, state: Any):
        error = paused(self, tool_name, exc, model, scope, state)
        if state.pause is not None:
            requests = tuple(
                dataclasses.replace(request, origin="authorizer")
                for request in state.pause.requests
            )
            state.pause = dataclasses.replace(state.pause, requests=requests)
        return error

    monkeypatch.setattr(ToolExecutor, "_tool_paused", posed)


def _derived_manager_drops_its_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    derive = SecurityManager.with_capability_bag

    def derived(self: Any, bag: Any) -> Any:
        copy = derive(self, bag)
        copy._input_channel = None
        return copy

    monkeypatch.setattr(SecurityManager, "with_capability_bag", derived)


def _yes_decided_by_nobody(monkeypatch: pytest.MonkeyPatch) -> None:
    allows = tool_executor._person_allows

    def allowed(verdict: Any) -> Any:
        return dataclasses.replace(allows(verdict), decided_by="")

    monkeypatch.setattr(tool_executor, "_person_allows", allowed)


def _asks_on_past_a_no(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a No, the rest of the Asks still go to the channel."""
    answers = ToolExecutor._answers

    async def asked(
        self: Any, verdict: Any, given: Any, channel: Any, answered: Any
    ) -> Any:
        outcome, rewrite = await answers(self, verdict, given, channel, answered)
        if outcome is not None and outcome.decided_by == "person":
            if outcome.kind == "deny":
                for request in verdict.requests:
                    if request.request_id not in given:
                        await channel.request(request)
        return outcome, rewrite

    monkeypatch.setattr(ToolExecutor, "_answers", asked)


def _rewrite_skips_the_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    async def walked(self: Any, chain: Any, tool: Any, request: Any, scope: Any):
        return tool_executor._Verdict("allow", "", "", request.tool_input), None

    monkeypatch.setattr(ToolExecutor, "_walk_in_turn", walked)


def _invalid_rewrite_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rewrite that does not validate is taken as an input with no fields."""
    normalize = ToolExecutor._normalize_input

    def lenient(self: Any, tool: Any, value: Any) -> Any:
        try:
            return normalize(self, tool, value)
        except ToolInvocationError:
            return tool.input_schema.model_construct()

    monkeypatch.setattr(ToolExecutor, "_normalize_input", lenient)


def _pause_keeps_the_first_request(monkeypatch: pytest.MonkeyPatch) -> None:
    pause_of = tool_executor._pause_of

    def kept(requests: Any, *rest: Any) -> Any:
        return pause_of(requests[:1], *rest)

    monkeypatch.setattr(tool_executor, "_pause_of", kept)


def _failed_channel_reads_as_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = ToolExecutor._channel_answer

    async def lenient(self: Any, channel: Any, request: Any, arguments: Any) -> Any:
        given = await answer(self, channel, request, arguments)
        if type(given) is tool_executor._Verdict:
            return Unavailable()
        return given

    monkeypatch.setattr(ToolExecutor, "_channel_answer", lenient)


def _cancel_read_as_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = ToolExecutor._channel_answer

    async def swallowed(self: Any, channel: Any, request: Any, arguments: Any) -> Any:
        try:
            return await answer(self, channel, request, arguments)
        except asyncio.CancelledError:
            return Unavailable()

    monkeypatch.setattr(ToolExecutor, "_channel_answer", swallowed)


_EXECUTOR_BREACHES = [
    (_drop_ask_events, {"answer_is_honoured"}),
    (_tool_question_posed_as_a_policys, {"a_tools_own_question_never_reaches_it"}),
    (
        _derived_manager_drops_its_channel,
        {
            "derived_manager_shares_it",
            "a_worker_under_a_derived_manager_asks_through_it",
        },
    ),
    (
        never_delegated,
        {
            "a_worker_under_a_derived_manager_asks_through_it",
            "a_worker_whose_manager_has_no_channel_reads_a_deny",
        },
    ),
    (_yes_decided_by_nobody, {"all_yes_runs_the_arguments_the_person_saw"}),
    (_asks_on_past_a_no, {"the_first_no_is_a_deny"}),
    (_rewrite_skips_the_chain, {"arguments_that_differ_go_to_the_chain_again"}),
    (
        _invalid_rewrite_goes_on,
        {"arguments_that_do_not_validate_read_as_unavailable"},
    ),
    (_pause_keeps_the_first_request, {"unavailable_pauses_a_call_of_the_run"}),
    (
        _failed_channel_reads_as_unavailable,
        {"a_raise_or_a_wrong_answer_fails_the_run_closed"},
    ),
    (_cancel_read_as_unavailable, {"a_cancel_during_a_wait_propagates"}),
]


@pytest.mark.parametrize(
    ("breach", "rows"),
    _EXECUTOR_BREACHES,
    ids=[
        "no_ask_event",
        "tool_question_posed_as_a_policys",
        "derived_manager_drops_the_channel",
        "never_delegated",
        "yes_decided_by_nobody",
        "asks_on_past_a_no",
        "rewrite_skips_the_chain",
        "invalid_rewrite_goes_on",
        "pause_keeps_the_first_request",
        "failed_channel_reads_as_unavailable",
        "cancel_read_as_unavailable",
    ],
)
def test_a_broken_executor_seam_fails_exactly_its_rows(
    monkeypatch: pytest.MonkeyPatch,
    breach: Callable[[pytest.MonkeyPatch], None],
    rows: FrozenSet[str],
) -> None:
    assert _check(_case(MinimalInputChannel)).ok
    breach(monkeypatch)
    report = _check(_case(MinimalInputChannel))
    assert _failed_rows(report) == rows, report.render()


# The channel through the real agent.


class _Echo(AbstractTool):
    name = "echo"
    description = "Give the text back."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING

    def __init__(self) -> None:
        self.ran: List[str] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.ran.append(tool_input.input)
        return TextResult(result=tool_input.input)


class _AsksBeforeWrites(Authorizer):
    name = "asks-before-writes"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if request.side_effect is SideEffect.MUTATING:
            return Ask(f"May {request.tool_name} run?")
        return Allow()


def _agent_run(channel: InputChannel) -> tuple:
    """One run of a SimpleAgent whose model calls echo once and then answers."""
    tool = _Echo()
    registry = ToolRegistry()
    registry.register_tool(tool)
    llm = ChatModel(
        ScriptedAdapter(
            ['CALL\n{"tool": "echo", "input": {"input": "saved"}}', "ANSWER\ndone"]
        )
    )
    bus = AgentEventBus()
    posts: List[ToolCallPostEvent] = []
    bus.subscribe(ToolCallPostEvent, posts.append)
    manager = SecurityManager(
        MinimalWorkspace(), authorizers=[_AsksBeforeWrites()], input_channel=channel
    )
    agent = SimpleAgent(
        llm,
        MinimalPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, manager, events=bus),
        events=bus,
    )
    answer = asyncio.run(asyncio.wait_for(agent.arun("Save it."), _RUN_BOUND_S))
    return answer, tool, posts


def test_a_simple_agent_runs_a_call_its_channel_approves() -> None:
    answer, tool, posts = _agent_run(ScriptedChannel(yes))
    assert answer == "done"
    assert tool.ran == ["saved"]
    (post,) = posts
    assert (post.succeeded, post.paused) == (True, False)


def test_a_simple_agent_pauses_on_a_call_nobody_answers() -> None:
    """The agent returns what waits, and its model is not called again."""
    answer, tool, posts = _agent_run(MinimalInputChannel())
    assert isinstance(answer, NeedsInput)
    assert tool.ran == []
    (post,) = posts
    assert (post.succeeded, post.paused) == (False, True)
    (request,) = answer.requests
    assert (request.tool_name, request.origin) == ("echo", "authorizer")
