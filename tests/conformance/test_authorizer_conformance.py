# tests/conformance/test_authorizer_conformance.py
"""The authorizer suite, its minimal partner, and what makes each row fail."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import Any, Callable, List

import pytest

import fairlib
import fairlib.conformance.partners
from fairlib import AuthorizerCase, check_conformance
from fairlib.conformance import CheckStatus, ConformanceReport
from fairlib.conformance.authorizers import SUITE
from fairlib.conformance.partners import MinimalAuthorizer
from fairlib.core import tool_executor
from fairlib.core.authorization import Allow, Ask, AuthorizationRequest, Decision, Deny
from fairlib.core.errors import (
    AuthorizationDeniedError,
    ConfigurationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.types import Taint

# The longest a whole suite run may take; a call under test has its own bound.
_RUN_BOUND_S = 60.0
# The bound a planted authorizer runs under, so one that hangs costs little.
_CALL_BOUND_S = 5.0

_ROWS = [
    "name",
    "authorize_is_a_coroutine_function",
    "authorize_cooperates_with_the_loop",
    "returns_a_decision",
    "decision_is_honoured",
    "chain_one_at_a_time_per_run",
    "stops_at_the_first_deny_and_goes_past_an_ask",
    "derived_manager_keeps_the_chain",
    "worker_deny_ends_the_managers_run",
    "worker_raise_ends_the_managers_run",
    "confinement_of_a_tool_bounded_tools_routes",
    "silent_loop_reads_unknown_and_the_example_refuses_a_mutating_call",
    "nested_loop_reads_no_weaker_than_its_dispatch",
    "run_policy_reaches_a_worker_between_its_managers_chain_and_its_own",
    "runs_with_partners",
]

# The rows that place the authorizer in a chain the executor walks.
_CHAIN_ROWS = set(_ROWS[4:])


def _check(case: Any) -> ConformanceReport:
    async def bounded() -> ConformanceReport:
        return await asyncio.wait_for(check_conformance(case), _RUN_BOUND_S)

    return asyncio.run(bounded())


def _case(make: Callable[[], Any]) -> AuthorizerCase:
    return AuthorizerCase(make=make, timeout_seconds=_CALL_BOUND_S)


def _failed_rows(report: ConformanceReport) -> set:
    return {finding.check for finding in report.failures}


def _finding(report: ConformanceReport, row: str) -> Any:
    return next(f for f in report.findings if f.check == row)


# What a conforming authorizer reads.


def test_the_suite_holds_these_rows_in_this_order() -> None:
    assert [check.name for check in SUITE.checks] == _ROWS


def test_the_minimal_authorizer_conforms() -> None:
    report = _check(_case(MinimalAuthorizer))
    assert report.interface == "Authorizer"
    assert report.subject == "MinimalAuthorizer"
    assert all(f.status is CheckStatus.PASSED for f in report.findings), report.render()
    assert report.ok


def test_the_cooperate_row_names_the_gap_and_the_member() -> None:
    detail = _finding(
        _check(_case(MinimalAuthorizer)), "authorize_cooperates_with_the_loop"
    ).detail
    assert detail.startswith("the loop's largest gap was ")
    assert " ms, during authorize" in detail


class _Answers(Authorizer):
    """Gives one answer to every request; a test's stand-in for an adopter's policy."""

    name = "answers"

    def __init__(self, answer: Callable[[AuthorizationRequest], Any]) -> None:
        self._answer = answer

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return self._answer(request)


class _PolicyBroke(ConfigurationError):
    """A typed failure an adopter's policy raises."""


def _raises_typed(request: AuthorizationRequest) -> Decision:
    raise _PolicyBroke("the policy could not decide")


def _raises_untyped(request: AuthorizationRequest) -> Decision:
    raise ValueError("the policy could not decide")


# Every kind of decision a conforming authorizer gives: the chain rows judge
# the executor against each, so a deny-all or an asking policy is proven too.
_CONFORMING = {
    "allow": lambda request: Allow(),
    "allow_same_arguments": lambda request: Allow(dict(request.tool_input)),
    "rewrite": lambda request: Allow({**request.tool_input, "text": "rewritten"}),
    "rewrite_that_does_not_validate": lambda request: Allow({"undeclared": "x"}),
    "deny": lambda request: Deny("The policy refuses this call."),
    "deny_ending_the_run": lambda request: Deny("Stop here.", ends_run=True),
    "ask": lambda request: Ask("May this call run?"),
}


@pytest.mark.parametrize("answer", list(_CONFORMING), ids=list(_CONFORMING))
def test_an_authorizer_of_any_decision_conforms(answer: str) -> None:
    report = _check(_case(lambda: _Answers(_CONFORMING[answer])))
    assert report.ok, report.render()


# What makes each row fail.


class _Nameless(MinimalAuthorizer):
    name = ""


class _SyncAuthorize(Authorizer):
    """authorize is a plain function, so the chain has nothing to await."""

    name = "sync"

    def authorize(self, request: AuthorizationRequest) -> Decision:  # pyright: ignore[reportIncompatibleMethodOverride]
        return Allow()


class _HoldsTheLoop(MinimalAuthorizer):
    """Holds the loop once, past the budget the suite allows."""

    blocked = False

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if not self.blocked:
            self.blocked = True
            time.sleep(0.25)
        return Allow()


class _BytesArguments(MinimalAuthorizer):
    """Rewrites the input with a value that has no JSON form."""

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Allow({"text": b"rewritten"})


_ONE_PER_ROW = [
    (_Nameless, "name"),
    (_SyncAuthorize, "authorize_is_a_coroutine_function"),
    (_HoldsTheLoop, "authorize_cooperates_with_the_loop"),
]

# More breaches of a row that states several duties, one per duty.
_MORE_FOR_A_ROW = [
    (_BytesArguments, "returns_a_decision"),
    (lambda: _Answers(_raises_typed), "returns_a_decision"),
    (lambda: _Answers(_raises_untyped), "returns_a_decision"),
    (lambda: _Answers(lambda request: "allowed"), "returns_a_decision"),
]
_BREACHES = _ONE_PER_ROW + _MORE_FOR_A_ROW


@pytest.mark.parametrize(
    ("planted", "row"),
    _BREACHES,
    ids=[f"{index}-{row}" for index, (_, row) in enumerate(_BREACHES)],
)
def test_a_planted_breach_fails_exactly_its_row(planted: Any, row: str) -> None:
    report = _check(_case(planted))
    assert _failed_rows(report) == {row}, report.render()


def test_a_raising_or_junk_authorizer_still_holds_the_executor_to_every_chain_row() -> (
    None
):
    """The chain rows judge the executor against what the authorizer gave, a raise included."""
    for make in (
        lambda: _Answers(_raises_typed),
        lambda: _Answers(_raises_untyped),
        lambda: _Answers(lambda request: "allowed"),
    ):
        report = _check(_case(make))
        for row in _CHAIN_ROWS:
            assert _finding(report, row).status is CheckStatus.PASSED, report.render()


def test_a_name_the_executor_refuses_leaves_the_chain_rows_not_observed_naming_it() -> (
    None
):
    report = _check(_case(_Nameless))
    for row in _CHAIN_ROWS:
        finding = _finding(report, row)
        assert finding.status is CheckStatus.NOT_OBSERVED, report.render()
        assert "the name row fails" in finding.detail


def test_a_sync_authorize_leaves_the_rows_that_await_it_not_observed_naming_it() -> (
    None
):
    report = _check(_case(_SyncAuthorize))
    for row in _ROWS[2:]:
        finding = _finding(report, row)
        assert finding.status is CheckStatus.NOT_OBSERVED, report.render()
        assert "the authorize_is_a_coroutine_function row fails" in finding.detail


def test_a_make_that_returns_one_object_twice_fails_every_row() -> None:
    shared = MinimalAuthorizer()
    report = _check(_case(lambda: shared))
    assert _failed_rows(report) == set(_ROWS)


# Where the suite is reached.


def test_the_case_and_the_partner_are_public() -> None:
    assert fairlib.AuthorizerCase is AuthorizerCase
    assert fairlib.conformance.AuthorizerCase is AuthorizerCase
    assert "AuthorizerCase" in fairlib.__all__
    assert "AuthorizerCase" in fairlib.conformance.__all__
    assert "MinimalAuthorizer" in fairlib.conformance.partners.__all__


# What makes each row an authorizer cannot fail go red: one executor or
# manager seam broken at a time, each read through the suite.


async def _no_wait(self: Any) -> None:
    return None


def _walk_on_past_a_later_deny(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Deny from any authorizer but the first still asks those after it."""
    walk = ToolExecutor._walk

    async def walked(self: Any, chain: Any, tool: Any, request: Any) -> Any:
        verdict, model = await walk(self, chain, tool, request)
        names = [authorizer.name for authorizer in chain]
        if verdict.kind == "deny" and verdict.decided_by in names[1:]:
            for later in chain[names.index(verdict.decided_by) + 1 :]:
                await later.authorize(request)
        return verdict, model

    monkeypatch.setattr(ToolExecutor, "_walk", walked)


class _Wrapped(Authorizer):
    """Stands for one authorizer of a chain and changes what the executor meets."""

    def __init__(self, inner: Authorizer, change: Callable[..., Any]) -> None:
        self.name = inner.name
        self._inner = inner
        self._change = change

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return await self._change(self._inner, request)


def _wrap_each_authorizer(
    monkeypatch: pytest.MonkeyPatch, make_change: Callable[[], Callable[..., Any]]
) -> None:
    chain_of = tool_executor._chain_of

    def wrapped(manager: Any, scope: Any) -> Any:
        change = make_change()
        return tuple(_Wrapped(each, change) for each in chain_of(manager, scope))

    monkeypatch.setattr(tool_executor, "_chain_of", wrapped)


def _stop_at_an_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once an authorizer asks, the rest of the pass is not asked and reads as that Ask."""

    def make_change() -> Callable[..., Any]:
        asked: List[Decision] = []

        async def change(inner: Authorizer, request: AuthorizationRequest) -> Any:
            if asked:
                return asked[0]
            decision = await inner.authorize(request)
            if type(decision) is Ask:
                asked.append(decision)
            return decision

        return change

    _wrap_each_authorizer(monkeypatch, make_change)


def _raise_read_as_allow(monkeypatch: pytest.MonkeyPatch) -> None:
    def make_change() -> Callable[..., Any]:
        async def change(inner: Authorizer, request: AuthorizationRequest) -> Any:
            try:
                return await inner.authorize(request)
            except Exception:
                return Allow()

        return change

    _wrap_each_authorizer(monkeypatch, make_change)


def _derived_manager_drops_its_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    derive = SecurityManager.with_capability_bag

    def derived(self: Any, bag: Any) -> Any:
        copy = derive(self, bag)
        copy._authorizers = ()
        return copy

    monkeypatch.setattr(SecurityManager, "with_capability_bag", derived)


def _run_ending_deny_settled_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    walk = ToolExecutor._walk

    async def walked(self: Any, chain: Any, tool: Any, request: Any) -> Any:
        verdict, model = await walk(self, chain, tool, request)
        if type(verdict.refusal) is AuthorizationDeniedError:
            verdict = dataclasses.replace(verdict, refusal=None)
        return verdict, model

    monkeypatch.setattr(ToolExecutor, "_walk", walked)


def _confinement_always_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def request(**fields: Any) -> AuthorizationRequest:
        return AuthorizationRequest(**{**fields, "confinement": None})

    monkeypatch.setattr(tool_executor, "AuthorizationRequest", request)


def _lone_denier_reports_dispatched(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call the only authorizer of its chain denied reads as one that reached its tool."""
    authorize = ToolExecutor._authorize

    async def authorized(
        self: Any,
        tool: Any,
        action: Any,
        model: Any,
        manager: Any,
        scope: Any,
        state: Any,
        *rest: Any,
    ) -> Any:
        try:
            return await authorize(
                self, tool, action, model, manager, scope, state, *rest
            )
        except ToolInvocationError:
            if len(tool_executor._chain_of(manager, scope)) == 1:
                state.dispatched = True
            raise

    monkeypatch.setattr(ToolExecutor, "_authorize", authorized)


def _silent_loop_reads_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loop that passes no taint reads CLEAN, as if its context were its own."""
    batch = ToolExecutor.aexecute_batch

    async def batched(
        self: Any, calls: Any, *, taint: Taint = Taint.CLEAN, **rest: Any
    ) -> Any:
        return await batch(self, calls, taint=taint, **rest)

    monkeypatch.setattr(ToolExecutor, "aexecute_batch", batched)


def _nested_loop_ignores_its_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loop reads the taint it passes, whatever dispatch it runs inside."""

    def effective(self: Any, taint: Taint) -> Taint:
        return taint

    monkeypatch.setattr(ToolExecutor, "effective_taint", effective)


def _run_chain_before_the_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dispatch meets the run's chain, those passed down included, before its manager's."""

    def chain_of(manager: Any, scope: Any) -> Any:
        return (*scope.authorizers, *(() if manager is None else manager.authorizers))

    monkeypatch.setattr(tool_executor, "_chain_of", chain_of)


def _deny_all() -> Authorizer:
    return _Answers(lambda request: Deny("The policy refuses this call."))


_EXECUTOR_BREACHES = [
    (
        lambda patch: patch.setattr(tool_executor._Turn, "wait", _no_wait),
        MinimalAuthorizer,
        "chain_one_at_a_time_per_run",
    ),
    (
        _walk_on_past_a_later_deny,
        MinimalAuthorizer,
        "stops_at_the_first_deny_and_goes_past_an_ask",
    ),
    (
        _stop_at_an_ask,
        MinimalAuthorizer,
        "stops_at_the_first_deny_and_goes_past_an_ask",
    ),
    (
        _derived_manager_drops_its_chain,
        MinimalAuthorizer,
        "derived_manager_keeps_the_chain",
    ),
    (
        _run_ending_deny_settled_plain,
        MinimalAuthorizer,
        "worker_deny_ends_the_managers_run",
    ),
    (_raise_read_as_allow, MinimalAuthorizer, "worker_raise_ends_the_managers_run"),
    (
        _confinement_always_none,
        MinimalAuthorizer,
        "confinement_of_a_tool_bounded_tools_routes",
    ),
    (_lone_denier_reports_dispatched, _deny_all, "decision_is_honoured"),
    (
        _silent_loop_reads_clean,
        MinimalAuthorizer,
        "silent_loop_reads_unknown_and_the_example_refuses_a_mutating_call",
    ),
    (
        _nested_loop_ignores_its_dispatch,
        MinimalAuthorizer,
        "nested_loop_reads_no_weaker_than_its_dispatch",
    ),
    (
        _run_chain_before_the_managers,
        MinimalAuthorizer,
        "run_policy_reaches_a_worker_between_its_managers_chain_and_its_own",
    ),
]


@pytest.mark.parametrize(
    ("breach", "make", "row"),
    _EXECUTOR_BREACHES,
    ids=[
        "no_turn_wait",
        "pass_on_past_a_deny",
        "ask_stops_the_pass",
        "derived_manager_drops_the_chain",
        "run_ending_deny_settled_plain",
        "raise_read_as_allow",
        "confinement_always_none",
        "denied_call_reported_dispatched",
        "silent_loop_reads_clean",
        "nested_loop_ignores_its_dispatch",
        "run_chain_before_the_managers",
    ],
)
def test_a_broken_executor_seam_fails_exactly_its_row(
    monkeypatch: pytest.MonkeyPatch,
    breach: Callable[[pytest.MonkeyPatch], None],
    make: Callable[[], Authorizer],
    row: str,
) -> None:
    assert _check(_case(make)).ok
    breach(monkeypatch)
    report = _check(_case(make))
    assert _failed_rows(report) == {row}, report.render()


# What makes the rows an asking authorizer meets go red.


def _ask_nobody_answers_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Ask nobody answers ends the run instead of pausing or denying the call."""
    ask_person = ToolExecutor._ask_person

    async def asked(self: Any, *args: Any) -> Any:
        verdict, model, answered = await ask_person(self, *args)
        if verdict.kind == "ask":
            refusal = ConfigurationError("Nobody answered the Ask.")
            verdict = dataclasses.replace(verdict, kind="deny", refusal=refusal)
        return verdict, model, answered

    monkeypatch.setattr(ToolExecutor, "_ask_person", asked)


def _never_delegated(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run opened inside a dispatch reads as a run of its own, so a worker's Ask pauses."""

    @dataclasses.dataclass
    class _Scope(tool_executor._RunScope):
        def __post_init__(self) -> None:
            self.delegated = False

    monkeypatch.setattr(tool_executor, "_RunScope", _Scope)


@pytest.mark.parametrize(
    ("breach", "rows"),
    [
        (
            _ask_nobody_answers_ends_the_run,
            {
                "decision_is_honoured",
                "derived_manager_keeps_the_chain",
                "runs_with_partners",
            },
        ),
        (
            _never_delegated,
            {"run_policy_reaches_a_worker_between_its_managers_chain_and_its_own"},
        ),
    ],
    ids=["ask_ends_the_run", "never_delegated"],
)
def test_a_broken_ask_seam_fails_exactly_the_rows_an_asking_authorizer_meets(
    monkeypatch: pytest.MonkeyPatch,
    breach: Callable[[pytest.MonkeyPatch], None],
    rows: set,
) -> None:
    def make() -> Authorizer:
        return _Answers(_CONFORMING["ask"])

    assert _check(_case(make)).ok
    breach(monkeypatch)
    assert _failed_rows(_check(_case(make))) == rows
