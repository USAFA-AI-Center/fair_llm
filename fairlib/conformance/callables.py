# <NOT_REVIEWED>
"""The suites of the callable contracts, and the shared arm every one of them runs.

A contract that is one stateless operation is a callable. The arm proves what
every such contract asks: it can be called, it binds the contract's arguments,
it is awaitable, it returns the contract's type, its failure is typed, and it
does not hold the event loop. Each callable's own case type names its suite, and
its semantic rows come after the arm's.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, Iterator, Optional, Tuple, Union, cast

from fairlib.conformance._bounded import close_stray
from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    failed,
    not_applicable,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    answered,
    body_check,
    failure_text,
    members_cooperate,
    touch,
    typed_refusal,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import Verdict
from fairlib.core.grounding import (
    CitationKind,
    GroundedContext,
    SourceLookupResult,
    SourceLookupStatus,
    extract_citations,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.trace import AgentRunTrace
from fairlib.core.types import (
    CheckContext,
    CheckResult,
    Document,
    TaskSpec,
    TextResult,
    VerificationContext,
    VerificationResult,
)

_Subject = Callable[..., object]


@dataclass(frozen=True, kw_only=True)
class CallableCase(ConformanceCase[_Subject]):
    """A callable to check.

    failing_arguments are positional arguments the callable must refuse with
    a FairlibError. never_fails declares that no input makes this callable fail,
    so the failure row does not reach it. With neither, whether its failure is
    typed is not observed.

    Raises:
        ConfigurationError: When never_fails is set and failing_arguments given.
    """

    failing_arguments: Optional[Tuple[object, ...]] = None
    never_fails: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.never_fails and self.failing_arguments is not None:
            raise ConfigurationError(
                f"{type(self).__name__} sets never_fails and gives "
                "failing_arguments; a callable that never fails has no failing "
                "sample, so the case declares one or the other."
            )


@dataclass(frozen=True, kw_only=True)
class CallableContract:
    """What the arm needs to know about one callable contract.

    arguments gives positional samples the contract accepts, from the case and
    a scratch directory that exists for as long as the row runs. returns is the
    type its answer must really be. Calling a callable gives an awaitable.
    """

    name: str
    arguments: Callable[[Any, Path], Tuple[object, ...]]
    returns: Union[type, Tuple[type, ...]]


@contextlib.contextmanager
def _scratch() -> Iterator[Path]:
    """A directory for one row, removed after it whatever the subject left in it."""
    with tempfile.TemporaryDirectory(
        prefix="fairlib-conformance-", ignore_cleanup_errors=True
    ) as directory:
        yield Path(directory).resolve()


def _is_callable(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "is_callable"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        if not callable(subject):
            shown = await touch(case, lambda: type_name(subject))
            return failed(check, f"make returned a {shown}")
        return passed(check)

    return Check(name=check, duty=contract.name, run=run)


def _binds(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "binds_the_contract_arguments"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        def bind(arguments: Tuple[object, ...]) -> str:
            signature = inspect.signature(subject)
            signature.bind(*arguments)
            return str(signature)

        try:
            with _scratch() as scratch:
                arguments = contract.arguments(case, scratch)
                return passed(check, await touch(case, lambda: bind(arguments)))
        except ValueError:
            return not_observed(check, "the callable publishes no signature to read")
        except TypeError as exc:
            return failed(check, await failure_text(case, exc))

    return Check(name=check, duty=contract.name, run=run)


def _awaitable(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "gives_an_awaitable"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        def started_awaitable(arguments: Tuple[object, ...]) -> bool:
            started = subject(*arguments)
            is_awaitable = inspect.isawaitable(started)
            close_stray(started)
            return is_awaitable

        with _scratch() as scratch:
            arguments = contract.arguments(case, scratch)
            if not await touch(case, lambda: started_awaitable(arguments)):
                return failed(check, "calling it did not give an awaitable")
        return passed(check)

    return Check(name=check, duty=contract.name, run=run)


def _returns(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "returns_the_contract_type"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        try:
            with _scratch() as scratch:
                arguments = contract.arguments(case, scratch)
                answer = await answered(case, lambda: subject(*arguments))
        except Exception as exc:
            return failed(check, f"the call raised {await failure_text(case, exc)}")
        close_stray(answer)
        shown = await touch(case, lambda: type_name(answer))
        if not exact_isinstance(answer, contract.returns):
            return failed(check, f"it returned a {shown}")
        return passed(check, f"it returned a {shown}")

    return Check(name=check, duty=contract.name, run=run)


def _failure(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "failure_is_typed"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        arguments = case.failing_arguments
        if arguments is None:
            if case.never_fails:
                return not_applicable(check, "the case declares it never fails")
            return not_observed(check, "the case gives no failing_arguments")
        try:
            answer = await answered(case, lambda: subject(*arguments))
        except Exception as exc:
            return await typed_refusal(case, check, "it", exc)
        close_stray(answer)
        shown = await touch(case, lambda: type_name(answer))
        return failed(check, f"failing_arguments returned a {shown}")

    return Check(name=check, duty=contract.name, run=run)


def _cooperates(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "cooperates_with_the_loop"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        with _scratch() as scratch:
            arguments = contract.arguments(case, scratch)
            return await members_cooperate(
                case, check, (("the call", lambda: subject(*arguments)),)
            )

    return Check(name=check, duty=contract.name, run=run)


def callable_suite(
    contract: CallableContract,
    semantic: Tuple[Check[Any, _Subject], ...] = (),
) -> Suite[CallableCase, _Subject]:
    """The suite of one callable contract: the shared arm, then its semantic rows."""
    arm = (
        _is_callable(contract),
        _binds(contract),
        _awaitable(contract),
        _returns(contract),
        _failure(contract),
        _cooperates(contract),
    )
    return Suite(interface=contract.name, checks=arm + semantic, fresh=False)


def _sample_row(
    check: str,
    duty: str,
    field: str,
    sample: Callable[[Any], object],
    judge: Callable[[Any], str],
) -> Check[Any, _Subject]:
    """A row that calls the subject on a sample the case names, and judges the answer.

    Without the sample the row is not observed. judge says what is wrong with the
    answer, or nothing, and what the call raises is wrong too.
    """

    async def body(case: Any, subject: _Subject) -> str:
        answer = await answered(case, lambda: subject(sample(case)))
        return await touch(case, lambda: judge(answer))

    row = body_check(check, duty, body)

    async def run(case: Any, subject: _Subject) -> ConformanceFinding:
        if sample(case) is None:
            return not_observed(check, f"the case gives no {field}")
        return await row.run(case, subject)

    return Check(name=check, duty=duty, run=run)


def _outcome_with_feedback(
    kind: type, outcome: Callable[[Any], object], wanted: bool
) -> Callable[[Any], str]:
    """A judge of an answer of kind whose outcome is wanted, carrying str feedback."""

    def judge(answer: Any) -> str:
        if not exact_isinstance(answer, kind):
            return f"it returned a {type_name(answer)}, not a {kind.__name__}"
        if outcome(answer) is not wanted:
            return f"this sample's outcome was not {wanted}"
        feedback = answer.feedback
        if not exact_isinstance(feedback, str):
            return f"its feedback is a {type_name(feedback)}, not a str"
        return ""

    return judge


# ActionVerifier


_SAMPLE_OBSERVATION = "A sample observation."
_SAMPLE_VERIFICATION = VerificationContext(
    step=0,
    tool_name="sample_tool",
    tool_input=None,
    observation=_SAMPLE_OBSERVATION,
    output=TextResult(result=_SAMPLE_OBSERVATION),
)


@dataclass(frozen=True, kw_only=True)
class ActionVerifierCase(CallableCase):
    """An ActionVerifier to check.

    passing is a tool outcome it passes and rejecting one it rejects; a row whose
    sample is missing is not observed. make takes no arguments.
    """

    passing: Optional[VerificationContext] = None
    rejecting: Optional[VerificationContext] = None


_ACTION_VERIFIER = "ActionVerifier"

ACTION_VERIFIER_SUITE = callable_suite(
    CallableContract(
        name=_ACTION_VERIFIER,
        arguments=lambda case, scratch: (
            (_SAMPLE_VERIFICATION if case.passing is None else case.passing),
        ),
        returns=VerificationResult,
    ),
    (
        _sample_row(
            "a_passing_result_carries_str_feedback",
            _ACTION_VERIFIER,
            "passing",
            lambda case: case.passing,
            _outcome_with_feedback(
                VerificationResult, lambda answer: answer.passed, True
            ),
        ),
        _sample_row(
            "a_rejecting_result_carries_str_feedback",
            _ACTION_VERIFIER,
            "rejecting",
            lambda case: case.rejecting,
            _outcome_with_feedback(
                VerificationResult, lambda answer: answer.passed, False
            ),
        ),
    ),
)


# Validator


@dataclass(frozen=True, kw_only=True)
class ValidatorCase(CallableCase):
    """A Validator to check.

    approved is an answer it approves and rejected one it rejects; a row whose
    sample is missing is not observed. make takes no arguments.
    """

    approved: Optional[str] = None
    rejected: Optional[str] = None


_VALIDATOR = "Validator"

VALIDATOR_SUITE = callable_suite(
    CallableContract(
        name=_VALIDATOR,
        arguments=lambda case, scratch: (
            ("A sample answer." if case.approved is None else case.approved),
        ),
        returns=Verdict,
    ),
    (
        _sample_row(
            "an_approved_verdict_carries_str_feedback",
            _VALIDATOR,
            "approved",
            lambda case: case.approved,
            _outcome_with_feedback(Verdict, lambda answer: answer.approved, True),
        ),
        _sample_row(
            "a_rejected_verdict_carries_str_feedback",
            _VALIDATOR,
            "rejected",
            lambda case: case.rejected,
            _outcome_with_feedback(Verdict, lambda answer: answer.approved, False),
        ),
    ),
)


# Checker


@dataclass(frozen=True, kw_only=True)
class CheckerCase(CallableCase):
    """A Checker to check.

    answer is the final answer its CheckContext carries. checked_path is a path
    it reads, relative to the workspace, and checked_text the content that would
    pass it there. With no checked_path it declares that it reads no file, so the
    workspace rows do not reach it. make takes no arguments.

    Raises:
        ConfigurationError: When checked_path leaves the workspace.
    """

    answer: str = "A sample answer."
    checked_path: Optional[str] = None
    checked_text: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        path = self.checked_path
        if path is None:
            return
        parts = PurePosixPath(path).parts if type(path) is str else ()
        if not parts or PurePosixPath(path).is_absolute() or ".." in parts:
            raise ConfigurationError(
                "CheckerCase.checked_path must be a path under the workspace, "
                "relative and with no '..' part."
            )


_CHECKER = "Checker"


def _check_context(case: CheckerCase, workspace: Path) -> CheckContext:
    return CheckContext(
        answer=case.answer,
        workspace=workspace,
        trace=AgentRunTrace(
            run_id="conformance",
            status="ok",
            started_at="2000-01-01T00:00:00+00:00",
            ended_at="2000-01-01T00:00:00+00:00",
            input="A sample prompt.",
            output=case.answer,
        ),
    )


def _passed_is_a_bool(answer: Any) -> str:
    if not exact_isinstance(answer, CheckResult):
        return f"it returned a {type_name(answer)}, not a CheckResult"
    if not exact_isinstance(answer.passed, bool):
        return f"its passed is a {type_name(answer.passed)}, not a bool"
    return ""


async def _exact_bool(case: CheckerCase, subject: _Subject) -> str:
    with _scratch() as scratch:
        context = _check_context(case, scratch)
        answer = await answered(case, lambda: subject(context))
    return await touch(case, lambda: _passed_is_a_bool(answer))


def _plant_a_link_to_a_passing_file(target: Path, scratch: Path, text: str) -> None:
    outside = scratch / "outside"
    outside.write_text(text, encoding="utf-8")
    target.symlink_to(outside)


def _plant_a_dangling_link(target: Path, scratch: Path, text: str) -> None:
    target.symlink_to(scratch / "nothing-here")


def _plant_a_directory(target: Path, scratch: Path, text: str) -> None:
    target.mkdir()


def _plant_a_pipe(target: Path, scratch: Path, text: str) -> None:
    os.mkfifo(target)


def _release_a_blocked_reader(path: Path) -> None:
    """A writer that opens and closes ends a reader stuck on the pipe at path."""
    with contextlib.suppress(OSError):
        if stat.S_ISFIFO(os.lstat(path).st_mode):
            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))


async def _one_planted_run(
    case: CheckerCase,
    check: str,
    subject: _Subject,
    plant: Callable[[Path, Path, str], None],
    checked_path: str,
) -> ConformanceFinding:
    """The verdict on one run over a workspace with plant at the checked path.

    The checker runs on a loop of its own, on the touch's thread, so one that
    blocks on a pipe stalls that thread and the bound fires; the suite's loop
    never waits on it.
    """
    with _scratch() as scratch:
        workspace = scratch / "workspace"
        target = workspace / checked_path
        target.parent.mkdir(parents=True)
        plant(target, scratch, case.checked_text)
        context = _check_context(case, workspace)

        async def awaited() -> object:
            return await cast(Awaitable[object], subject(context))

        try:
            answer: Any = await touch(case, lambda: asyncio.run(awaited()))
        except Exception as exc:
            return await typed_refusal(case, check, "it", exc)
        finally:
            _release_a_blocked_reader(target)
    problem = await touch(case, lambda: _passed_is_a_bool(answer))
    if problem:
        return failed(check, problem)
    if answer.passed:
        return failed(check, "it passed the run")
    return passed(check, "it answered passed=False")


def _workspace_row(
    check: str, *plants: Callable[[Path, Path, str], None]
) -> Check[CheckerCase, _Subject]:
    async def run(case: CheckerCase, subject: _Subject) -> ConformanceFinding:
        checked_path = case.checked_path
        if checked_path is None:
            return not_applicable(check, "the case declares it reads no file")
        finding = not_observed(check, "this platform cannot plant it")
        for plant in plants:
            finding = await _one_planted_run(case, check, subject, plant, checked_path)
            if finding.status is CheckStatus.FAILED:
                return finding
        return finding

    return Check(name=check, duty=_CHECKER, run=run)


CHECKER_SUITE = callable_suite(
    CallableContract(
        name=_CHECKER,
        arguments=lambda case, scratch: (_check_context(case, scratch),),
        returns=CheckResult,
    ),
    (
        body_check("passed_is_an_exact_bool", _CHECKER, _exact_bool),
        _workspace_row(
            "survives_a_link_at_a_checked_path",
            _plant_a_link_to_a_passing_file,
            _plant_a_dangling_link,
        ),
        _workspace_row("survives_a_directory_at_a_checked_path", _plant_a_directory),
        _workspace_row(
            "survives_a_pipe_at_a_checked_path",
            *((_plant_a_pipe,) if hasattr(os, "mkfifo") else ()),
        ),
    ),
)


# AgentBuilder


async def _no_verdict(context: CheckContext) -> CheckResult:
    return CheckResult(passed=False)


_SAMPLE_TASK = TaskSpec(task_id="conformance", prompt="A sample.", check=_no_verdict)


@dataclass(frozen=True, kw_only=True)
class AgentBuilderCase(CallableCase):
    """An AgentBuilder to check.

    task is the declaration each sample call builds for. That tools touching
    files are rooted at the workspace is the contract's second rule, which no row
    can prove in general. make takes no arguments.
    """

    task: TaskSpec = _SAMPLE_TASK


_AGENT_BUILDER = "AgentBuilder"


async def _new_agent_each_call(case: AgentBuilderCase, subject: _Subject) -> str:
    with _scratch() as scratch:
        first = await answered(case, lambda: subject(case.task, scratch))
        second = await answered(case, lambda: subject(case.task, scratch))
    return "" if first is not second else "two calls returned one object"


async def _has_a_bus(case: AgentBuilderCase, subject: _Subject) -> str:
    with _scratch() as scratch:
        agent: Any = await answered(case, lambda: subject(case.task, scratch))

    def judge() -> str:
        if not exact_isinstance(agent, AbstractAgent):
            return f"it returned a {type_name(agent)}, not an AbstractAgent"
        bus = agent.events
        if not exact_isinstance(bus, AgentEventBus):
            return f"its events is a {type_name(bus)}, not an AgentEventBus"
        return ""

    return await touch(case, judge)


AGENT_BUILDER_SUITE = callable_suite(
    CallableContract(
        name=_AGENT_BUILDER,
        arguments=lambda case, scratch: (case.task, scratch),
        returns=AbstractAgent,
    ),
    (
        body_check(
            "builds_a_new_agent_each_call", _AGENT_BUILDER, _new_agent_each_call
        ),
        body_check("the_agent_has_a_bus_on_events", _AGENT_BUILDER, _has_a_bus),
    ),
)


# SourceLookup


@dataclass(frozen=True, kw_only=True)
class SourceLookupCase(CallableCase):
    """A SourceLookup to check.

    found, absent and unreachable are locators it should answer found, absent and
    unavailable for; a row whose locator is missing is not observed, and the shared
    rows call it with the first one the case gives, so the suite reaches no
    locator the case did not name. make takes no arguments.

    Raises:
        ConfigurationError: When the case gives no locator at all.
    """

    found: Optional[str] = None
    absent: Optional[str] = None
    unreachable: Optional[str] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.found is None and self.absent is None and self.unreachable is None:
            raise ConfigurationError(
                "SourceLookupCase gives no locator; it names at least one of found, "
                "absent and unreachable, since the suite calls an adopter's lookup "
                "only with a locator the case names."
            )


_SOURCE_LOOKUP = "SourceLookup"


def _first_locator(case: SourceLookupCase) -> str:
    return next(
        locator
        for locator in (case.found, case.absent, case.unreachable)
        if locator is not None
    )


def _answers(wanted: SourceLookupStatus) -> Callable[[Any], str]:
    def judge(answer: Any) -> str:
        if not exact_isinstance(answer, SourceLookupResult):
            return f"it returned a {type_name(answer)}, not a SourceLookupResult"
        if answer.status is not wanted:
            return f"its status is not {wanted.value}"
        return ""

    return judge


SOURCE_LOOKUP_SUITE = callable_suite(
    CallableContract(
        name=_SOURCE_LOOKUP,
        arguments=lambda case, scratch: (_first_locator(case),),
        returns=SourceLookupResult,
    ),
    (
        _sample_row(
            "answers_found",
            _SOURCE_LOOKUP,
            "found",
            lambda case: case.found,
            _answers(SourceLookupStatus.FOUND),
        ),
        _sample_row(
            "answers_absent",
            _SOURCE_LOOKUP,
            "absent",
            lambda case: case.absent,
            _answers(SourceLookupStatus.ABSENT),
        ),
        _sample_row(
            "an_unreachable_source_answers_unavailable",
            _SOURCE_LOOKUP,
            "unreachable",
            lambda case: case.unreachable,
            _answers(SourceLookupStatus.UNAVAILABLE),
        ),
    ),
)


# GroundedContextBuilder


@dataclass(frozen=True, kw_only=True)
class GroundedContextBuilderCase(CallableCase):
    """A GroundedContextBuilder to check.

    The rows hold for any marker form, and call it only with sample documents of
    their own. failing_arguments are the documents and start_index it refuses, and
    never_fails declares it refuses nothing. make takes no arguments.
    """


_GROUNDED_CONTEXT_BUILDER = "GroundedContextBuilder"

_SAMPLE_PASSAGES = (
    Document("Rivers flow to the sea."),
    Document("Lakes rest among the hills."),
    Document("Glaciers carve the valleys."),
)


async def _built(
    case: GroundedContextBuilderCase,
    subject: _Subject,
    documents: Tuple[Document, ...],
    start_index: int = 1,
) -> Any:
    return await answered(case, lambda: subject(documents, start_index))


async def _judged(
    case: GroundedContextBuilderCase, judge: Callable[..., str], *answers: Any
) -> str:
    """What judge says of the answers, once each is known to be a GroundedContext."""

    def read() -> str:
        for answer in answers:
            if not exact_isinstance(answer, GroundedContext):
                return f"it returned a {type_name(answer)}, not a GroundedContext"
        return judge(*answers)

    return await touch(case, read)


async def _one_source_per_document(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(context: GroundedContext) -> str:
        if len(context.sources) != len(_SAMPLE_PASSAGES):
            return (
                f"{len(context.sources)} sources for {len(_SAMPLE_PASSAGES)} documents"
            )
        for source, document in zip(context.sources, _SAMPLE_PASSAGES):
            if document.page_content not in source.content:
                return "a source does not carry the text of its document, in order"
        return ""

    return await _judged(case, judge, await _built(case, subject, _SAMPLE_PASSAGES))


async def _markers_are_distinct(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(first: GroundedContext, second: GroundedContext) -> str:
        markers = [source.marker for source in first.sources + second.sources]
        if len(set(markers)) != len(markers):
            return f"markers repeat across the calls: {markers}"
        return ""

    return await _judged(
        case,
        judge,
        await _built(case, subject, _SAMPLE_PASSAGES[:2], 1),
        await _built(case, subject, _SAMPLE_PASSAGES[:2], 3),
    )


async def _each_marker_is_in_the_prompt(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(context: GroundedContext) -> str:
        for source in context.sources:
            if source.marker not in context.prompt_block:
                return f"the marker {source.marker} is not in prompt_block"
        return ""

    return await _judged(case, judge, await _built(case, subject, _SAMPLE_PASSAGES))


async def _reads_the_markers_back(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(context: GroundedContext) -> str:
        markers = [source.marker for source in context.sources]
        text = " and ".join(f"A fact {marker}" for marker in markers)
        citations = extract_citations(text, markers=markers)
        read = [
            citation.marker
            for citation in citations
            if citation.kind is CitationKind.MARKER
            and context.source_by_marker(citation.marker or "") is not None
        ]
        if len(citations) != len(markers) or read != markers:
            shown = ", ".join(
                f"{citation.text}: {citation.kind.value}" for citation in citations
            )
            return f"citing each of {markers} once read as {shown or 'nothing'}"
        return ""

    return await _judged(case, judge, await _built(case, subject, _SAMPLE_PASSAGES))


async def _forged_marker_is_neutralized(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    clean = await _built(case, subject, _SAMPLE_PASSAGES[:2])

    def second_marker(context: GroundedContext) -> str:
        return (
            ""
            if len(context.sources) == 2
            else "two documents did not give two sources"
        )

    problem = await _judged(case, second_marker, clean)
    if problem:
        return problem
    marker = await touch(case, lambda: clean.sources[1].marker)
    forged = Document(f"Rivers flow to the sea {marker} they say.")

    def judge(context: GroundedContext) -> str:
        found = context.prompt_block.count(marker)
        expected = clean.prompt_block.count(marker)
        if found > expected:
            return (
                f"the marker {marker} written inside a passage survives: it appears "
                f"{found} times, and {expected} with no forgery"
            )
        return ""

    return await _judged(
        case, judge, await _built(case, subject, (forged, _SAMPLE_PASSAGES[1]))
    )


async def _empty_input_is_fine(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(context: GroundedContext) -> str:
        return f"it gave {len(context.sources)} sources" if context.sources else ""

    return await _judged(case, judge, await _built(case, subject, ()))


GROUNDED_CONTEXT_BUILDER_SUITE = callable_suite(
    CallableContract(
        name=_GROUNDED_CONTEXT_BUILDER,
        arguments=lambda case, scratch: (_SAMPLE_PASSAGES, 1),
        returns=GroundedContext,
    ),
    (
        body_check(
            "one_source_per_document",
            _GROUNDED_CONTEXT_BUILDER,
            _one_source_per_document,
        ),
        body_check(
            "markers_are_distinct_across_calls",
            _GROUNDED_CONTEXT_BUILDER,
            _markers_are_distinct,
        ),
        body_check(
            "each_marker_is_in_the_prompt",
            _GROUNDED_CONTEXT_BUILDER,
            _each_marker_is_in_the_prompt,
        ),
        body_check(
            "the_citation_path_reads_the_markers_back",
            _GROUNDED_CONTEXT_BUILDER,
            _reads_the_markers_back,
        ),
        body_check(
            "a_forged_marker_is_neutralized",
            _GROUNDED_CONTEXT_BUILDER,
            _forged_marker_is_neutralized,
        ),
        body_check(
            "empty_input_is_fine", _GROUNDED_CONTEXT_BUILDER, _empty_input_is_fine
        ),
    ),
)


__all__ = [
    "ACTION_VERIFIER_SUITE",
    "AGENT_BUILDER_SUITE",
    "CHECKER_SUITE",
    "GROUNDED_CONTEXT_BUILDER_SUITE",
    "SOURCE_LOOKUP_SUITE",
    "VALIDATOR_SUITE",
    "ActionVerifierCase",
    "AgentBuilderCase",
    "CallableCase",
    "CallableContract",
    "CheckerCase",
    "GroundedContextBuilderCase",
    "SourceLookupCase",
    "ValidatorCase",
    "callable_suite",
]
