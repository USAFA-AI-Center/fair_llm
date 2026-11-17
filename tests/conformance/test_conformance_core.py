# tests/conformance/test_conformance_core.py
"""The base every conformance suite stands on: statuses, report, case, runner, entry."""

from __future__ import annotations

import asyncio
import gc
import importlib
import inspect
import pkgutil
import threading
import time
from collections import abc
from dataclasses import FrozenInstanceError, dataclass, fields, replace
from typing import Any, Awaitable, Callable, List, Set, Tuple, get_args, get_origin

import pytest

import fairlib
import fairlib.conformance
import fairlib.core.interfaces as interfaces
from fairlib.conformance import (
    AuthorizerCase,
    CheckStatus,
    ConformanceCase,
    ConformanceFinding,
    ConformanceReport,
    EmbedderCase,
    VectorStoreCase,
    check_conformance,
)
from fairlib.conformance import _entry as entry
from fairlib.conformance._bounded import (
    CallDeadlineError,
    bounded_await,
    largest_loop_gap,
    loop_cooperation,
)
from fairlib.conformance._runner import (
    Check,
    Suite,
    Wrong,
    body_check,
    quoted,
    run_suite,
    splits,
    touch,
)
from fairlib.conformance.partners import MinimalEmbedder, MinimalVectorStore
from fairlib.conformance.vector_stores import SUITE as VECTOR_SUITE
from fairlib.conformance.workspaces import SUITE as WORKSPACE_SUITE
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore


def _finding(check: str, status: CheckStatus, detail: str = "") -> ConformanceFinding:
    return ConformanceFinding(check, status, detail)


def _report(*statuses: CheckStatus) -> ConformanceReport:
    return ConformanceReport(
        "AbstractThing",
        "thing",
        tuple(_finding(f"c{i}", s) for i, s in enumerate(statuses)),
    )


def test_there_are_four_statuses_and_no_skip() -> None:
    assert {member.name for member in CheckStatus} == {
        "PASSED",
        "FAILED",
        "NOT_APPLICABLE",
        "NOT_OBSERVED",
    }


@pytest.mark.parametrize(
    ("statuses", "ok"),
    [
        ((CheckStatus.PASSED,), True),
        ((CheckStatus.PASSED, CheckStatus.NOT_APPLICABLE), True),
        ((CheckStatus.PASSED, CheckStatus.NOT_OBSERVED), False),
        ((CheckStatus.PASSED, CheckStatus.FAILED), False),
    ],
)
def test_ok_means_no_failure_and_nothing_unobserved(statuses, ok) -> None:
    assert _report(*statuses).ok is ok


def test_the_report_names_its_failures_and_what_it_did_not_observe() -> None:
    report = _report(
        CheckStatus.FAILED,
        CheckStatus.NOT_OBSERVED,
        CheckStatus.NOT_APPLICABLE,
        CheckStatus.PASSED,
    )
    assert [f.check for f in report.failures] == ["c0"]
    assert [f.check for f in report.not_observed] == ["c1"]


def test_render_says_conforms_only_when_everything_was_seen() -> None:
    assert (
        _report(CheckStatus.PASSED)
        .render()
        .startswith("thing (AbstractThing): conforms")
    )
    assert (
        _report(CheckStatus.NOT_APPLICABLE)
        .render()
        .startswith("thing (AbstractThing): conforms")
    )


def test_render_states_a_not_observed_check_so_the_report_is_not_taken_as_proven() -> (
    None
):
    report = ConformanceReport(
        "AbstractThing",
        "thing",
        (
            _finding("seen", CheckStatus.PASSED),
            _finding("unseen", CheckStatus.NOT_OBSERVED, "no hook"),
        ),
    )
    header, *lines = report.render().splitlines()
    assert "conforms" not in header
    assert "not proven" in header and "1 check(s) not observed" in header
    assert any("not_observed" in line and "unseen: no hook" in line for line in lines)


def test_render_counts_failures_beside_what_was_not_observed() -> None:
    header = _report(CheckStatus.FAILED, CheckStatus.NOT_OBSERVED).render().splitlines()
    assert "1 failure(s)" in header[0]
    assert "1 check(s) not observed" in header[0]


def test_a_finding_detail_cannot_forge_a_report_line() -> None:
    finding = _finding("c", CheckStatus.FAILED, "one\npassed  forged")
    assert "\n" not in finding.render()


def test_the_tool_and_adapter_suites_share_the_report_types() -> None:
    from fairlib.conformance import _report as report_module
    from fairlib.conformance import model_adapters, tools

    assert tools.failed is report_module.failed
    assert model_adapters.ConformanceReport is report_module.ConformanceReport
    assert "ConformanceReport" not in tools.__all__
    assert "CheckStatus" not in tools.__all__
    assert "ConformanceFinding" not in tools.__all__


class _Thing:
    """A subject the runner tests build; it has no contract of its own."""

    def __init__(self) -> None:
        self.calls = 0

    def touched(self) -> str:
        self.calls += 1
        return "touched"


@dataclass(frozen=True, kw_only=True)
class _ThingCase(ConformanceCase[_Thing]):
    """A case type no suite ships, for proving the runner and the entry."""


def _passing(name: str) -> Check:
    async def run(case: _ThingCase, subject: _Thing) -> ConformanceFinding:
        return _finding(name, CheckStatus.PASSED, await touch(case, subject.touched))

    return Check(name=name, duty="_Thing.touched", run=run)


def _raising(name: str, error: Callable[[], BaseException]) -> Check:
    async def run(case: _ThingCase, subject: _Thing) -> ConformanceFinding:
        raise error()

    return Check(name=name, duty="_Thing.touched", run=run)


def _suite(*checks: Check) -> Suite:
    return Suite(interface="AbstractThing", checks=checks, subject_type=_Thing)


@pytest.mark.parametrize(
    "make",
    [None, "VectorStore", MinimalVectorStore(MinimalEmbedder())],
    ids=["none", "text", "store"],
)
def test_a_case_refuses_a_make_that_is_not_callable(make: Any) -> None:
    with pytest.raises(ConfigurationError, match="make"):
        _ThingCase(make=make)


@pytest.mark.parametrize(
    "seconds",
    [0, -1, -0.5, float("nan"), float("inf"), True, "30", None, 10**400],
    ids=[
        "zero",
        "negative",
        "negative_float",
        "nan",
        "inf",
        "bool",
        "str",
        "none",
        "huge",
    ],
)
def test_a_case_refuses_a_timeout_that_is_not_positive_and_finite(seconds: Any) -> None:
    with pytest.raises(ConfigurationError, match="timeout_seconds"):
        _ThingCase(make=_Thing, timeout_seconds=seconds)


def test_a_case_refuses_a_name_that_is_not_text() -> None:
    with pytest.raises(ConfigurationError, match="name"):
        _ThingCase(make=_Thing, name=3)  # pyright: ignore[reportArgumentType]


def test_a_case_is_frozen_and_keyword_only() -> None:
    case = _ThingCase(make=_Thing)
    with pytest.raises(FrozenInstanceError):
        case.name = "other"  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(TypeError):
        _ThingCase(_Thing)  # pyright: ignore[reportCallIssue]
    assert case.name is None
    assert case.timeout_seconds == 30.0


def test_the_entry_is_one_async_function_with_no_sync_twin() -> None:
    assert inspect.iscoroutinefunction(check_conformance)
    assert fairlib.check_conformance is check_conformance
    assert fairlib.VectorStoreCase is VectorStoreCase
    assert fairlib.ConformanceCase is ConformanceCase
    for retired in (
        "check_vector_store_conformance",
        "check_security_manager_conformance",
        "VectorStoreConformanceCase",
        "SecurityManagerConformanceCase",
    ):
        assert retired not in fairlib.__all__
        assert retired not in fairlib.conformance.__all__
        assert not hasattr(fairlib.conformance, retired)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [object(), "VectorStoreCase", None, _ThingCase(make=_Thing)],
    ids=["object", "text", "none", "foreign"],
)
async def test_the_entry_refuses_an_unknown_case_type_typed(case: Any) -> None:
    with pytest.raises(ConfigurationError, match="check_conformance"):
        await check_conformance(case)


@pytest.mark.asyncio
async def test_the_entry_refuses_the_bare_base_case() -> None:
    with pytest.raises(ConfigurationError, match="ConformanceCase"):
        await check_conformance(ConformanceCase(make=_Thing))


@pytest.mark.asyncio
async def test_the_entry_dispatches_on_the_case_type(monkeypatch) -> None:
    monkeypatch.setitem(entry._SUITES, _ThingCase, _suite(_passing("a")))
    report = await check_conformance(_ThingCase(make=_Thing))
    assert report.interface == "AbstractThing"
    assert report.ok, report.render()


@pytest.mark.asyncio
async def test_the_entry_accepts_a_subclass_of_a_known_case() -> None:
    @dataclass(frozen=True, kw_only=True)
    class MyStoreCase(VectorStoreCase):
        """An adopter's own case holding its defaults."""

    report = await check_conformance(MyStoreCase(make=InMemoryVectorStore))
    assert report.interface == "AbstractVectorStore"
    assert report.ok, report.render()


@pytest.mark.asyncio
async def test_each_check_gets_a_fresh_subject_in_table_order() -> None:
    made: list[_Thing] = []

    def make() -> _Thing:
        made.append(_Thing())
        return made[-1]

    report = await run_suite(
        _suite(_passing("a"), _passing("b")), _ThingCase(make=make)
    )
    assert [f.check for f in report.findings] == ["a", "b"]
    assert len({id(thing) for thing in made}) == len(made) >= 2
    assert all(thing.calls <= 1 for thing in made)


@pytest.mark.asyncio
async def test_an_async_make_is_awaited() -> None:
    async def make() -> _Thing:
        await asyncio.sleep(0)
        return _Thing()

    report = await run_suite(_suite(_passing("a")), _ThingCase(make=make))
    assert report.ok, report.render()


@pytest.mark.asyncio
async def test_make_runs_off_the_loop_thread() -> None:
    threads: list[int] = []

    def make() -> _Thing:
        threads.append(threading.get_ident())
        return _Thing()

    await run_suite(_suite(_passing("a")), _ThingCase(make=make))
    assert threads and threading.get_ident() not in threads


@pytest.mark.asyncio
async def test_two_makes_returning_one_object_fail_every_check() -> None:
    shared = _Thing()
    report = await run_suite(
        _suite(_passing("a"), _passing("b")), _ThingCase(make=lambda: shared)
    )
    assert [f.status for f in report.findings] == [CheckStatus.FAILED] * 2
    assert all("same object" in f.detail for f in report.findings)
    assert shared.calls == 0


@pytest.mark.asyncio
async def test_a_make_that_raises_fails_every_check_and_nothing_escapes() -> None:
    def make() -> _Thing:
        raise ValueError("no database")

    report = await run_suite(_suite(_passing("a")), _ThingCase(make=make))
    (finding,) = report.findings
    assert finding.status is CheckStatus.FAILED
    assert "making the subject raised ValueError: no database" in finding.detail


@pytest.mark.asyncio
async def test_make_arguments_that_raise_are_a_failure_of_making_the_subject() -> None:
    """The suite's own step runs under the guard around make, so it is named as making."""

    async def no_arguments(case: _ThingCase) -> tuple:
        raise ValueError("no store to give it")

    suite = replace(_suite(_passing("a")), make_arguments=no_arguments)
    report = await run_suite(suite, _ThingCase(make=_Thing))
    (finding,) = report.findings
    assert finding.status is CheckStatus.FAILED
    assert "making the subject raised ValueError: no store to give it" in finding.detail


@pytest.mark.asyncio
async def test_make_arguments_are_awaited_and_handed_to_make() -> None:
    made_with = []

    async def one_argument(case: _ThingCase) -> tuple:
        return ("given",)

    def make(given: str) -> _Thing:
        made_with.append(given)
        return _Thing()

    suite = replace(_suite(_passing("a")), make_arguments=one_argument)
    report = await run_suite(suite, _ThingCase(make=make))
    assert report.ok, report.render()
    assert set(made_with) == {"given"}


@pytest.mark.asyncio
async def test_a_make_that_fails_on_a_later_call_fails_only_that_check() -> None:
    calls = 0

    def make() -> _Thing:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ValueError("third time")
        return _Thing()

    report = await run_suite(
        _suite(_passing("a"), _passing("b")), _ThingCase(make=make)
    )
    assert [f.status for f in report.findings] == [
        CheckStatus.FAILED,
        CheckStatus.PASSED,
    ]


@pytest.mark.asyncio
async def test_a_make_returning_the_wrong_type_fails_naming_the_type() -> None:
    report = await run_suite(
        _suite(_passing("a")),
        _ThingCase(make=lambda: object()),  # pyright: ignore[reportArgumentType]
    )
    (finding,) = report.findings
    assert finding.status is CheckStatus.FAILED
    assert "object" in finding.detail and "_Thing" in finding.detail


@pytest.mark.asyncio
async def test_a_make_that_blocks_is_bounded() -> None:
    def make() -> _Thing:
        time.sleep(30)
        return _Thing()

    started = time.perf_counter()
    report = await run_suite(
        _suite(_passing("a")), _ThingCase(make=make, timeout_seconds=0.1)
    )
    assert time.perf_counter() - started < 10
    (finding,) = report.findings
    assert finding.status is CheckStatus.FAILED
    assert "timeout_seconds" in finding.detail


@pytest.mark.asyncio
async def test_a_touch_that_blocks_is_bounded_and_the_loop_stays_free() -> None:
    def blocking(case: _ThingCase, subject: _Thing) -> Awaitable[ConformanceFinding]:
        async def run() -> ConformanceFinding:
            await touch(case, lambda: time.sleep(30))
            return _finding("blocks", CheckStatus.PASSED)

        return run()

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.005)
            ticks += 1

    task = asyncio.create_task(ticker())
    report = await run_suite(
        _suite(Check(name="blocks", duty="_Thing.touched", run=blocking)),
        _ThingCase(make=_Thing, timeout_seconds=0.2),
    )
    task.cancel()
    (finding,) = report.findings
    assert finding.status is CheckStatus.FAILED
    assert "timeout_seconds" in finding.detail
    assert ticks > 2


class _HostileError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no text for you")


class _OddBase(BaseException):
    """A BaseException that is neither an interrupt nor a cancellation."""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [ValueError, _HostileError, _OddBase, GeneratorExit],
    ids=lambda error: error.__name__,
)
async def test_nothing_a_check_raises_escapes(error) -> None:
    report = await run_suite(
        _suite(_raising("a", error), _passing("b")), _ThingCase(make=_Thing)
    )
    assert [f.status for f in report.findings] == [
        CheckStatus.FAILED,
        CheckStatus.PASSED,
    ]
    assert error.__name__ in report.findings[0].detail


class _SlowTextError(Exception):
    def __str__(self) -> str:
        time.sleep(30)
        return "late"


@pytest.mark.asyncio
async def test_an_error_whose_message_blocks_does_not_hold_the_loop() -> None:
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.005)
            ticks += 1

    task = asyncio.create_task(ticker())
    started = time.perf_counter()
    report = await run_suite(
        _suite(_raising("a", _SlowTextError)),
        _ThingCase(make=_Thing, timeout_seconds=0.2),
    )
    task.cancel()
    assert time.perf_counter() - started < 10
    (finding,) = report.findings
    assert finding.status is CheckStatus.FAILED
    assert "could not be read" in finding.detail
    assert ticks > 2


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
async def test_interrupts_escape(error) -> None:
    with pytest.raises(error):
        await run_suite(_suite(_raising("a", error)), _ThingCase(make=_Thing))


@pytest.mark.asyncio
async def test_a_cancellation_the_subject_raised_is_a_finding() -> None:
    report = await run_suite(
        _suite(_raising("a", asyncio.CancelledError)), _ThingCase(make=_Thing)
    )
    (finding,) = report.findings
    assert finding.status is CheckStatus.FAILED
    assert "cancellation" in finding.detail


@pytest.mark.asyncio
async def test_the_suites_own_cancellation_escapes() -> None:
    started = asyncio.Event()

    async def hang(case: _ThingCase, subject: _Thing) -> ConformanceFinding:
        started.set()
        await asyncio.sleep(30)
        return _finding("hang", CheckStatus.PASSED)

    task = asyncio.create_task(
        run_suite(
            _suite(Check(name="hang", duty="_Thing.touched", run=hang)),
            _ThingCase(make=_Thing),
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_the_subject_is_the_case_name_or_the_type_name() -> None:
    named = await run_suite(_suite(_passing("a")), _ThingCase(make=_Thing, name="mine"))
    assert named.subject == "mine"
    unnamed = await run_suite(_suite(_passing("a")), _ThingCase(make=_Thing))
    assert unnamed.subject == "_Thing"


@pytest.mark.asyncio
async def test_a_case_whose_make_fails_still_names_a_subject() -> None:
    def make() -> _Thing:
        raise ValueError("no")

    report = await run_suite(_suite(_passing("a")), _ThingCase(make=make))
    assert report.subject == "AbstractThing"


def _declared(contract: object) -> Set[str]:
    """Every name a contract declares, annotated attributes included."""
    names = set(dir(contract))
    for klass in getattr(contract, "__mro__", ()):
        names.update(getattr(klass, "__annotations__", {}))
    return names


# Every suite whose duties name its own contract: the whole contract, or one of
# its members. The authorizer suite's chain rows name the executor that drives
# an authorizer, so it is not one of them.
_NAMED_DUTIES = [
    suite for kind, suite in entry._SUITES.items() if kind is not AuthorizerCase
]


@pytest.mark.parametrize("suite", _NAMED_DUTIES, ids=lambda s: s.interface)
def test_every_check_names_a_real_contract_member_as_its_duty(suite: Suite) -> None:
    contract = suite.subject_type or getattr(fairlib, suite.interface)
    if suite.subject_type is not None:
        assert contract.__name__ == suite.interface
    for check in suite.checks:
        owner, _, member = check.duty.partition(".")
        assert owner == suite.interface, f"{check.name}: {check.duty}"
        assert not member or member in _declared(contract), (
            f"{check.name}: {check.duty}"
        )


@pytest.mark.parametrize("suite", entry._SUITES.values(), ids=lambda s: s.interface)
def test_every_abstract_member_is_the_duty_of_a_check(suite: Suite) -> None:
    contract = suite.subject_type or getattr(fairlib, suite.interface)
    duties = {check.duty.partition(".")[2] for check in suite.checks}
    assert set(getattr(contract, "__abstractmethods__", ())) - duties == set()


def _interface_names() -> Set[str]:
    """The classes and callable aliases the interface modules define."""
    names = set()
    for info in pkgutil.iter_modules(interfaces.__path__):
        module = importlib.import_module(f"{interfaces.__name__}.{info.name}")
        for name, value in vars(module).items():
            if (inspect.isclass(value) and value.__module__ == module.__name__) or (
                get_origin(value) is abc.Callable and get_args(value)
            ):
                names.add(name)
    return names


def test_every_interface_has_a_suite_case() -> None:
    assert _interface_names() == {suite.interface for suite in entry._SUITES.values()}


def test_the_workspace_suite_is_one_whose_duties_are_named() -> None:
    assert WORKSPACE_SUITE in _NAMED_DUTIES
    assert VECTOR_SUITE in _NAMED_DUTIES


def test_a_check_holds_only_what_is_read() -> None:
    assert [field.name for field in fields(Check)] == ["name", "duty", "run"]


@pytest.mark.asyncio
async def test_a_call_that_overran_and_then_raised_is_over_the_deadline() -> None:
    async def blocks_then_raises() -> None:
        time.sleep(0.2)
        raise ConfigurationError("a refusal after the bound")

    with pytest.raises(CallDeadlineError) as raised:
        await bounded_await(blocks_then_raises(), 0.05)
    assert "ConfigurationError" in str(raised.value)
    assert type(raised.value.__cause__) is ConfigurationError


@pytest.mark.asyncio
async def test_a_call_that_raised_inside_the_bound_keeps_its_own_error() -> None:
    async def raises() -> None:
        raise ConfigurationError("a refusal in time")

    with pytest.raises(ConfigurationError):
        await bounded_await(raises(), 5.0)


@pytest.mark.asyncio
async def test_a_call_past_the_bound_is_still_named_a_timeout() -> None:
    with pytest.raises(asyncio.TimeoutError):
        await bounded_await(asyncio.sleep(30), 0.01)


async def _hangs_in_its_cleanup() -> None:
    try:
        await asyncio.Event().wait()
    finally:
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_a_call_that_finishes_in_time_is_returned_untouched() -> None:
    value = object()

    async def answers() -> object:
        await asyncio.sleep(0)
        return value

    assert await bounded_await(answers(), 5.0) is value
    assert asyncio.all_tasks() == {asyncio.current_task()}


@pytest.mark.asyncio
async def test_a_call_that_stops_on_the_cancel_ends_at_the_bound() -> None:
    started = time.perf_counter()
    with pytest.raises(asyncio.TimeoutError):
        await bounded_await(asyncio.sleep(30), 0.5)
    assert 0.45 < time.perf_counter() - started < 0.95


@pytest.mark.asyncio
async def test_a_call_that_hangs_in_its_cleanup_ends_at_twice_the_bound() -> None:
    started = time.perf_counter()
    with pytest.raises(CallDeadlineError, match="cleanup"):
        await asyncio.wait_for(bounded_await(_hangs_in_its_cleanup(), 0.3), 5)
    assert 0.55 < time.perf_counter() - started < 1.5


@pytest.mark.asyncio
async def test_a_call_that_swallows_every_cancel_is_left_behind() -> None:
    release = asyncio.Event()

    async def will_not_stop() -> None:
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass

    guard = asyncio.get_running_loop().call_later(3, release.set)
    started = time.perf_counter()
    with pytest.raises(CallDeadlineError, match="cleanup"):
        await bounded_await(will_not_stop(), 0.1)
    assert time.perf_counter() - started < 1.5
    guard.cancel()
    release.set()


@pytest.mark.asyncio
async def test_what_is_left_behind_ends_on_a_second_cancel_and_warns_nothing() -> None:
    reported: List[Any] = []
    asyncio.get_running_loop().set_exception_handler(
        lambda _, context: reported.append(context)
    )

    async def fails_after_the_second_cancel() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise ConfigurationError("a failure nobody reads") from None

    with pytest.raises(CallDeadlineError):
        await asyncio.wait_for(bounded_await(fails_after_the_second_cancel(), 0.1), 5)
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == {asyncio.current_task()}
    gc.collect()
    assert reported == []


@pytest.mark.asyncio
async def test_a_cancel_of_the_caller_stops_the_call_and_reaches_the_caller() -> None:
    cleaned: List[str] = []

    async def cleans_up() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.append("cleaned")

    waiting = asyncio.ensure_future(bounded_await(cleans_up(), 5.0))
    await asyncio.sleep(0.01)
    waiting.cancel()
    await asyncio.wait({waiting}, timeout=5)
    assert waiting.cancelled()
    assert cleaned == ["cleaned"]


@pytest.mark.asyncio
async def test_a_cancel_of_the_caller_leaves_a_hanging_cleanup_behind() -> None:
    waiting = asyncio.ensure_future(bounded_await(_hangs_in_its_cleanup(), 0.3))
    await asyncio.sleep(0.01)
    waiting.cancel()
    await asyncio.wait({waiting}, timeout=5)
    assert waiting.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [KeyboardInterrupt, SystemExit, GeneratorExit, StopIteration],
    ids=lambda value: value.__name__,
)
async def test_a_touch_turns_a_subjects_interrupt_into_a_typed_error(error) -> None:
    def raises() -> None:
        raise error()

    case = _ThingCase(make=_Thing, timeout_seconds=2.0)
    with pytest.raises(FairlibError, match=error.__name__):
        await touch(case, raises)


@pytest.mark.asyncio
async def test_a_make_that_raises_an_interrupt_fails_every_check() -> None:
    def make() -> _Thing:
        raise SystemExit(3)

    report = await run_suite(
        _suite(_passing("a"), _passing("b")), _ThingCase(make=make)
    )
    assert {f.status for f in report.findings} == {CheckStatus.FAILED}
    assert all("SystemExit" in f.detail for f in report.findings)


@pytest.mark.asyncio
async def test_a_touch_closes_a_coroutine_nobody_asked_for() -> None:
    async def stray() -> int:
        return 1

    case = _ThingCase(make=_Thing)
    answer = await touch(case, stray)
    assert inspect.getcoroutinestate(answer) == inspect.CORO_CLOSED


class _AnswersNothing(MinimalVectorStore):
    """Its members are async and keep nothing, so rows fail with coroutines in flight."""

    async def aadd_documents(self, documents):
        return None

    async def asimilarity_search(self, query, k=4, *, metadata_filter=None):
        return []


@pytest.mark.asyncio
async def test_a_store_that_fails_leaves_no_never_awaited_warning(recwarn) -> None:
    report = await check_conformance(VectorStoreCase(make=_AnswersNothing))
    assert report.failures, report.render()
    del report
    gc.collect()
    assert [str(w.message) for w in recwarn if "never awaited" in str(w.message)] == []


_COOPERATES = "cooperates_with_the_loop"
_EMBEDDER_MEMBERS = ("aembed_documents", "aembed_query")
_STORE_MEMBERS = ("aadd_documents", "asimilarity_search", "adelete", "aclear")


def _planted_gaps(monkeypatch, gaps: Tuple[float, ...]) -> List[float]:
    """Each measured call gets the next gap, so no test waits on the wall clock."""
    remaining = list(gaps)

    async def measured(awaited: Awaitable[object]) -> float:
        await awaited
        return remaining.pop(0)

    monkeypatch.setattr("fairlib.conformance._runner.largest_loop_gap", measured)
    return remaining


def _cooperate_row(report: ConformanceReport) -> ConformanceFinding:
    return next(f for f in report.findings if f.check == _COOPERATES)


@pytest.mark.asyncio
@pytest.mark.parametrize("worst", range(len(_EMBEDDER_MEMBERS)))
async def test_a_passing_loop_row_names_the_embedder_member_with_the_largest_gap(
    monkeypatch, worst: int
) -> None:
    gaps = tuple(0.09 if at == worst else 0.02 for at in range(2))
    _planted_gaps(monkeypatch, gaps)
    row = _cooperate_row(await check_conformance(EmbedderCase(make=MinimalEmbedder)))
    assert row.status is CheckStatus.PASSED
    assert "largest gap" in row.detail
    assert _EMBEDDER_MEMBERS[worst] in row.detail
    assert "90 ms" in row.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("worst", range(len(_STORE_MEMBERS)))
async def test_a_passing_loop_row_names_the_store_member_with_the_largest_gap(
    monkeypatch, worst: int
) -> None:
    gaps = tuple(0.09 if at == worst else 0.02 for at in range(4))
    _planted_gaps(monkeypatch, gaps)
    row = _cooperate_row(
        await check_conformance(VectorStoreCase(make=MinimalVectorStore))
    )
    assert row.status is CheckStatus.PASSED
    assert _STORE_MEMBERS[worst] in row.detail
    assert "90 ms" in row.detail
    others = set(_STORE_MEMBERS) - {_STORE_MEMBERS[worst]}
    assert not [member for member in others if member in row.detail]


@pytest.mark.asyncio
async def test_a_member_over_the_budget_fails_at_once_and_is_named(monkeypatch) -> None:
    remaining = _planted_gaps(monkeypatch, (0.2, 0.01))
    row = _cooperate_row(await check_conformance(EmbedderCase(make=MinimalEmbedder)))
    assert row.status is CheckStatus.FAILED
    assert "aembed_documents held the event loop for 200 ms" in row.detail
    assert remaining == [0.01]


def test_a_passing_loop_verdict_names_its_caller_and_the_gap() -> None:
    finding = loop_cooperation("row", "acall", 0.012)
    assert finding.status is CheckStatus.PASSED
    assert "largest gap" in finding.detail
    assert "acall" in finding.detail
    assert "12 ms" in finding.detail


@pytest.mark.asyncio
async def test_the_collector_is_off_across_the_measure_and_back_on_after_it() -> None:
    seen: List[bool] = []

    async def body() -> None:
        seen.append(gc.isenabled())

    was_on = gc.isenabled()
    gc.enable()
    try:
        await largest_loop_gap(body())
        assert seen == [False]
        assert gc.isenabled()
    finally:
        if not was_on:
            gc.disable()


@pytest.mark.asyncio
async def test_the_collector_comes_back_on_when_the_measured_call_raises() -> None:
    async def body() -> None:
        raise ConfigurationError("what the call raised")

    was_on = gc.isenabled()
    gc.enable()
    try:
        with pytest.raises(ConfigurationError, match="what the call raised"):
            await largest_loop_gap(body())
        assert gc.isenabled()
    finally:
        if not was_on:
            gc.disable()


@pytest.mark.asyncio
async def test_a_collector_that_was_off_stays_off_after_the_measure() -> None:
    async def body() -> None:
        return None

    was_on = gc.isenabled()
    gc.disable()
    try:
        await largest_loop_gap(body())
        assert not gc.isenabled()
    finally:
        if was_on:
            gc.enable()


def _run_alone(check: Check, case: Any) -> ConformanceFinding:
    """Run one check on no subject, awaiting its run as the runner does."""

    async def run() -> ConformanceFinding:
        return await check.run(case, None)

    return asyncio.run(run())


def test_a_body_raising_wrong_ends_its_check_with_what_is_wrong() -> None:
    async def body(case: Any, subject: Any) -> str:
        raise Wrong("the subject answered twice")

    async def raising(case: Any, subject: Any) -> str:
        raise ConfigurationError("refused")

    case = fairlib.conformance.VectorStoreCase(make=MinimalVectorStore)
    wrong = _run_alone(body_check("row", "Duty.member", body), case)
    assert (wrong.status.value, wrong.detail) == (
        "failed",
        "the subject answered twice",
    )
    raised = _run_alone(body_check("row", "Duty.member", raising), case)
    assert raised.detail == "the call raised ConfigurationError: refused"


@pytest.mark.parametrize(
    ("observed", "status", "detail"),
    [
        ("it returned 3", "passed", "it returned 3"),
        ("", "failed", "the check reported nothing it observed"),
    ],
)
def test_a_body_returns_what_it_observed_and_a_silent_body_fails(
    observed: str, status: str, detail: str
) -> None:
    async def body(case: Any, subject: Any) -> str:
        return observed

    case = fairlib.conformance.VectorStoreCase(make=MinimalVectorStore)
    finding = _run_alone(body_check("row", "Duty.member", body), case)
    assert (finding.status.value, finding.detail) == (status, detail)


def test_every_split_of_a_reply_joins_to_it_and_a_quote_is_bounded() -> None:
    reply = "ANSWER\nforty-two, give or take"
    named = splits(reply)
    assert [how for how, _ in named[:2]] == ["whole", "one character at a time"]
    assert len(named) == 5
    assert all("".join(pieces) == reply for _, pieces in named)
    assert splits("x") == [("whole", ["x"]), ("one character at a time", ["x"])]
    assert quoted("a" * 500).startswith("'aaa") and len(quoted("a" * 500)) < 100
