# <NOT_REVIEWED>
# fairlib/conformance/callables.py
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
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import (
    Any,
    Awaitable,
    Callable,
    Generator,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
    cast,
)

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
    Wrong,
    answered,
    blew_the_bound,
    body_check,
    failure_text,
    failure_words,
    members_cooperate,
    quoted,
    touch,
    traced,
    typed_refusal,
)
from fairlib.conformance._with_partners import (
    answering,
    called,
    delegated,
    gave,
    in_a_cell,
    missed,
    partners_row,
    runs_with_partners,
)
from fairlib.conformance.partners import MinimalWorkspace
from fairlib.core.budget import CostBudget
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InvalidAgentInputError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AgentStepEvent, Verdict
from fairlib.core.grounding import (
    CitationKind,
    GroundedContext,
    SourceLookupResult,
    SourceLookupStatus,
    extract_citations,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.lifecycle_hooks import (
    HookVeto,
    LifecycleHooks,
    ObservationRewrite,
    PostToolHookContext,
    PreModelHookContext,
)
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    optional_float,
    type_name,
)
from fairlib.core.message import Message, Usage, normalize_user_input
from fairlib.core.metadata_filter import checked_document_metadata
from fairlib.core.security_manager import SecurityManager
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

    def _failing_sample(self, scratch: Path) -> Optional[Tuple[object, ...]]:
        """The arguments the failure row calls with, which may live in scratch."""
        return self.failing_arguments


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
def _scratch() -> Generator[Path, None, None]:
    """A directory for one row, removed after it whatever the subject left in it."""
    with tempfile.TemporaryDirectory(
        prefix="fairlib-conformance-", ignore_cleanup_errors=True
    ) as directory:
        yield Path(directory).resolve()


def _is_callable(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "is_callable"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        shown = await touch(case, lambda: type_name(subject))
        if not callable(subject):
            return failed(check, f"make returned a {shown}")
        return passed(check, f"make returned a callable {shown}")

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
        def started_awaitable(arguments: Tuple[object, ...]) -> str:
            started = subject(*arguments)
            shown = type_name(started) if inspect.isawaitable(started) else ""
            close_stray(started)
            return shown

        with _scratch() as scratch:
            arguments = contract.arguments(case, scratch)
            shown = await touch(case, lambda: started_awaitable(arguments))
            if not shown:
                return failed(check, "calling it did not give an awaitable")
        return passed(check, f"calling it gave a {shown}")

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
        with _scratch() as scratch:
            arguments = case._failing_sample(scratch)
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
    partners: Optional[Check[Any, _Subject]] = None,
) -> Suite[CallableCase, _Subject]:
    """The suite of one callable contract: the shared arm, its semantic rows, then partners.

    partners is the row named runs_with_partners. None has a suite's own tool
    call the subject on the contract's samples in a run, for a contract that no
    seam of the agent or its owners takes.
    """
    last = partners or _called_in_a_run(contract)
    arm = (
        _is_callable(contract),
        _binds(contract),
        _awaitable(contract),
        _returns(contract),
        _failure(contract),
        _cooperates(contract),
    )
    return Suite(interface=contract.name, checks=arm + semantic + (last,), fresh=False)


def _called_in_a_run(contract: CallableContract) -> Check[CallableCase, _Subject]:
    """The row named runs_with_partners where a suite's own tool calls the subject in a run."""

    async def body(case: CallableCase, subject: _Subject) -> str:
        with _scratch() as scratch:
            arguments = contract.arguments(case, scratch)

            async def call(text: str) -> str:
                return type_name(await answered(case, lambda: subject(*arguments)))

            return await missed(case, await called(case, call))

    return partners_row(contract.name, body)


def _seam_row(
    duty: str,
    seam: Callable[[Any, Any], Mapping[str, Any]],
    settled: Callable[[List[object]], Optional[Tuple[str, ...]]] = lambda heard: (),
) -> Check[Any, _Subject]:
    """The row named runs_with_partners for a subject passed to a seam a run takes.

    seam gives the keywords of runs_with_partners from the case and the subject,
    watched, and the run calls it at least once. settled reads its answers and
    gives the settling and answer missed holds the run to, or None where how
    the run settles them is the agent's to say.
    """

    async def body(case: Any, subject: _Subject) -> str:
        heard: List[object] = []
        watched = _watched(case, subject, heard)
        ran = await runs_with_partners(case, **seam(case, watched))
        if not heard:
            await missed(case, ran)
            raise Wrong(f"the run never called the {duty}")
        wanted = settled(heard)
        how = f"the {duty} answered, and"
        if wanted is None:
            return f"{how} the run {await gave(case, ran)}"
        return f"{how} {await missed(case, ran, *wanted)}"

    return partners_row(duty, body)


def _watched(case: Any, subject: _Subject, heard: List[object]) -> _Subject:
    """subject, called as the suite calls it, noting in heard each answer it gives."""

    async def watched(*arguments: object) -> object:
        heard.append(await answered(case, lambda: subject(*arguments)))
        return heard[-1]

    return watched


def _approved(heard: List[object]) -> bool:
    return all(
        exact_isinstance(v, Verdict) and cast(Verdict, v).approved for v in heard
    )


def _sample_row(
    check: str,
    duty: str,
    field: str,
    sample: Callable[[Any], object],
    judge: Callable[[Any], str],
) -> Check[Any, _Subject]:
    """A row that calls the subject on a sample the case names, and judges the answer.

    Without the sample the row is not observed. judge says what it saw in the
    answer and raises Wrong with what is wrong, and what the call raises is wrong
    too.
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
            raise Wrong(f"it returned a {type_name(answer)}, not a {kind.__name__}")
        if outcome(answer) is not wanted:
            raise Wrong(f"this sample's outcome was not {wanted}")
        feedback = answer.feedback
        if not exact_isinstance(feedback, str):
            raise Wrong(f"its feedback is a {type_name(feedback)}, not a str")
        return f"a {kind.__name__} whose outcome is {wanted}, with feedback {quoted(feedback)}"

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
    _seam_row(_ACTION_VERIFIER, lambda case, s: {"arun": {"action_verifier": s}}),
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
    _seam_row(
        _VALIDATOR,
        lambda case, s: {"arun": {"validator": s, "max_retries": 0}},
        lambda heard: () if _approved(heard) else ("ended",),
    ),
)


# InputScreen


@dataclass(frozen=True, kw_only=True)
class InputScreenCase(CallableCase):
    """An InputScreen to check.

    clean is a text it approves and flagged one it rejects; a row whose sample
    is missing is not observed. make takes no arguments.
    """

    clean: Optional[str] = None
    flagged: Optional[str] = None


_INPUT_SCREEN = "InputScreen"

INPUT_SCREEN_SUITE = callable_suite(
    CallableContract(
        name=_INPUT_SCREEN,
        arguments=lambda case, scratch: (
            ("A sample text." if case.clean is None else case.clean),
        ),
        returns=Verdict,
    ),
    (
        _sample_row(
            "approves_the_clean_text",
            _INPUT_SCREEN,
            "clean",
            lambda case: case.clean,
            _outcome_with_feedback(Verdict, lambda answer: answer.approved, True),
        ),
        _sample_row(
            "rejects_the_flagged_text_with_a_str_reason",
            _INPUT_SCREEN,
            "flagged",
            lambda case: case.flagged,
            _outcome_with_feedback(Verdict, lambda answer: answer.approved, False),
        ),
    ),
    _seam_row(
        _INPUT_SCREEN,
        lambda case, s: {
            "manager": SecurityManager(MinimalWorkspace(), input_screen=s)
        },
        lambda heard: () if _approved(heard) else None,
    ),
)


# Perception


@dataclass(frozen=True, kw_only=True)
class PerceptionCase(CallableCase):
    """A Perception to check.

    raw is an input it takes, a str when None. make takes no arguments.
    """

    raw: object = None


_PERCEPTION = "Perception"


def _raw(case: PerceptionCase) -> object:
    return "A sample request." if case.raw is None else case.raw


def _a_user_turn(answer: Any) -> str:
    """That answer is a user turn an agent commits; Wrong naming what keeps it from one."""
    if not exact_isinstance(answer, Message):
        raise Wrong(f"it returned a {type_name(answer)}, not a Message")
    try:
        normalize_user_input(answer)
    except InvalidAgentInputError as exc:
        raise Wrong(exception_text(exc)) from None
    return "it returned a Message an agent commits as a user turn"


PERCEPTION_SUITE = callable_suite(
    CallableContract(
        name=_PERCEPTION,
        arguments=lambda case, scratch: (_raw(case),),
        returns=Message,
    ),
    (_sample_row("returns_a_user_turn", _PERCEPTION, "raw", _raw, _a_user_turn),),
    _seam_row(
        _PERCEPTION, lambda case, s: {"agent": {"perception": s}, "goal": _raw(case)}
    ),
)


# PreModelHook and PostToolHook


@dataclass(frozen=True, kw_only=True)
class PreModelHookCase(CallableCase):
    """A PreModelHook to check, on a sample step. make takes no arguments."""


@dataclass(frozen=True, kw_only=True)
class PostToolHookCase(CallableCase):
    """A PostToolHook to check, on a sample settled call. make takes no arguments."""


_SAMPLE_STEP = PreModelHookContext(
    step=0, history=(Message.user("A sample request."),), current_request=None
)
_SAMPLE_CALL = PostToolHookContext(
    step=0,
    tool_name="sample_tool",
    tool_input={},
    observation=_SAMPLE_OBSERVATION,
    succeeded=True,
    output=TextResult(result=_SAMPLE_OBSERVATION),
)

PRE_MODEL_HOOK_SUITE = callable_suite(
    CallableContract(
        name="PreModelHook",
        arguments=lambda case, scratch: (_SAMPLE_STEP,),
        returns=(HookVeto, type(None)),
    ),
    partners=_seam_row(
        "PreModelHook",
        lambda case, s: {"arun": {"lifecycle_hooks": LifecycleHooks(pre_model=s)}},
        lambda heard: (
            ("ran", cast(HookVeto, heard[0]).reason)
            if exact_isinstance(heard[0], HookVeto)
            else ()
        ),
    ),
)

POST_TOOL_HOOK_SUITE = callable_suite(
    CallableContract(
        name="PostToolHook",
        arguments=lambda case, scratch: (_SAMPLE_CALL,),
        returns=(ObservationRewrite, type(None)),
    ),
    partners=_seam_row(
        "PostToolHook",
        lambda case, s: {"arun": {"lifecycle_hooks": LifecycleHooks(post_tool=s)}},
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
        raise Wrong(f"it returned a {type_name(answer)}, not a CheckResult")
    if not exact_isinstance(answer.passed, bool):
        raise Wrong(f"its passed is a {type_name(answer.passed)}, not a bool")
    return f"it returned a CheckResult with passed={answer.passed}"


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
    try:
        await touch(case, lambda: _passed_is_a_bool(answer))
    except Wrong as wrong:
        return failed(check, exact_str(wrong.args[0]))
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


async def _judges_a_cell(case: CheckerCase, subject: _Subject) -> str:
    """A cell whose run answers answer and leaves checked_text at checked_path, settled as the subject judged it."""
    heard: List[object] = []

    def passes() -> bool:
        verdict = heard[0] if heard else None
        return exact_isinstance(verdict, CheckResult) and verdict.passed is True

    async def builder(task: TaskSpec, workspace: Path) -> AbstractAgent:
        if case.checked_path is not None:
            target = workspace / case.checked_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(case.checked_text, encoding="utf-8")
        return answering(case.answer)

    check = _watched(case, subject, heard)
    return await in_a_cell(case, builder, cast(Any, check), passes=passes)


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
    partners_row(_CHECKER, _judges_a_cell),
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
    if first is second:
        raise Wrong("two calls returned one object")
    return "two calls returned two objects"


async def _has_a_bus(case: AgentBuilderCase, subject: _Subject) -> str:
    def judge(agent: Any) -> str:
        if not exact_isinstance(agent, AbstractAgent):
            raise Wrong(f"it returned a {type_name(agent)}, not an AbstractAgent")
        bus = agent.events
        if not exact_isinstance(bus, AgentEventBus):
            raise Wrong(f"its events is a {type_name(bus)}, not an AgentEventBus")
        return ""

    steps: List[object] = []
    with _scratch() as scratch:
        agent: Any = await answered(case, lambda: subject(case.task, scratch))
        await touch(case, lambda: judge(agent))
        await traced(case, agent, case.task.prompt, AgentStepEvent, steps.append)
    if not steps:
        raise Wrong("its run published no AgentStepEvent on events")
    return "its run published AgentStepEvent on events"


async def _works_a_delegation(case: AgentBuilderCase, subject: _Subject) -> str:
    """The agent it builds for the task, as the worker of a manager's run."""
    with _scratch() as scratch:
        agent: Any = await answered(case, lambda: subject(case.task, scratch))
        post = await delegated(case, agent, case.task.prompt)
    if not post.succeeded:
        raise Wrong(f"the delegation failed: {post.observation}")
    return f"a manager's delegation to it settled with {quoted(post.observation)}"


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
    partners_row(_AGENT_BUILDER, _works_a_delegation),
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
            raise Wrong(f"it returned a {type_name(answer)}, not a SourceLookupResult")
        if answer.status is not wanted:
            raise Wrong(f"its status is not {wanted.value}")
        return f"it returned a SourceLookupResult whose status is {wanted.value}"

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
                raise Wrong(f"it returned a {type_name(answer)}, not a GroundedContext")
        return judge(*answers)

    return await touch(case, read)


async def _one_source_per_document(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(context: GroundedContext) -> str:
        if len(context.sources) != len(_SAMPLE_PASSAGES):
            raise Wrong(
                f"{len(context.sources)} sources for {len(_SAMPLE_PASSAGES)} documents"
            )
        for source, document in zip(context.sources, _SAMPLE_PASSAGES):
            if document.page_content not in source.content:
                raise Wrong(
                    "a source does not carry the text of its document, in order"
                )
        return f"{len(context.sources)} sources carry the texts of their documents, in order"

    return await _judged(case, judge, await _built(case, subject, _SAMPLE_PASSAGES))


async def _markers_are_distinct(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(first: GroundedContext, second: GroundedContext) -> str:
        markers = [source.marker for source in first.sources + second.sources]
        if len(set(markers)) != len(markers):
            raise Wrong(f"markers repeat across the calls: {markers}")
        return f"two calls gave the distinct markers {markers}"

    return await _judged(
        case,
        judge,
        await _built(case, subject, _SAMPLE_PASSAGES[:2], 1),
        await _built(case, subject, _SAMPLE_PASSAGES[:2], 3),
    )


async def _a_document_keeps_its_marker_at_its_place(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(whole: GroundedContext, alone: GroundedContext) -> str:
        first = [source.marker for source in whole.sources[1:2]]
        again = [source.marker for source in alone.sources]
        if first != again:
            raise Wrong(
                f"the second document read {first} and, alone at its place, {again}"
            )
        return (
            f"the second document read {first} with the others and alone at its place"
        )

    return await _judged(
        case,
        judge,
        await _built(case, subject, _SAMPLE_PASSAGES, 1),
        await _built(case, subject, _SAMPLE_PASSAGES[1:2], 2),
    )


async def _each_marker_is_in_the_prompt(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(context: GroundedContext) -> str:
        for source in context.sources:
            if source.marker not in context.prompt_block:
                raise Wrong(f"the marker {source.marker} is not in prompt_block")
        return f"prompt_block holds each of {[s.marker for s in context.sources]}"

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
            raise Wrong(f"citing each of {markers} once read as {shown or 'nothing'}")
        return f"citing each of {markers} once read each back as its source"

    return await _judged(case, judge, await _built(case, subject, _SAMPLE_PASSAGES))


async def _forged_marker_is_neutralized(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    clean = await _built(case, subject, _SAMPLE_PASSAGES[:2])

    def second_marker(context: GroundedContext) -> str:
        if len(context.sources) != 2:
            raise Wrong("two documents did not give two sources")
        return ""

    await _judged(case, second_marker, clean)
    marker = await touch(case, lambda: clean.sources[1].marker)
    forged = Document(f"Rivers flow to the sea {marker} they say.")

    def judge(context: GroundedContext) -> str:
        found = context.prompt_block.count(marker)
        expected = clean.prompt_block.count(marker)
        if found > expected:
            raise Wrong(
                f"the marker {marker} written inside a passage survives: it appears "
                f"{found} times, and {expected} with no forgery"
            )
        return f"the marker {marker} written inside a passage appears as often as with no forgery"

    return await _judged(
        case, judge, await _built(case, subject, (forged, _SAMPLE_PASSAGES[1]))
    )


async def _empty_input_is_fine(
    case: GroundedContextBuilderCase, subject: _Subject
) -> str:
    def judge(context: GroundedContext) -> str:
        if context.sources:
            raise Wrong(f"it gave {len(context.sources)} sources")
        return "no documents gave no sources"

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
            "a_document_keeps_its_marker_at_its_place",
            _GROUNDED_CONTEXT_BUILDER,
            _a_document_keeps_its_marker_at_its_place,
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


# Chunker


_SAMPLE_CHUNKER_TEXT = (
    "Rivers flow to the sea. They carve valleys as they go.\n\n"
    "Lakes rest among the hills. Their water is still and deep.\n\n"
    "Glaciers move slowly over rock. They leave long scars behind.\n\n"
    "Deserts hold little water. Their sand shifts with the wind."
)


@dataclass(frozen=True, kw_only=True)
class ChunkerCase(CallableCase):
    """A Chunker to check.

    sample is the text the rows cut; a third of its length, or its longest word
    when that is longer, is the max_chars they ask for. failing_arguments are the
    text and max_chars it refuses, and never_fails declares it refuses nothing. make
    takes no arguments.

    Raises:
        ConfigurationError: When sample is not a str with text in it.
    """

    sample: str = _SAMPLE_CHUNKER_TEXT

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.sample) is not str or not self.sample.strip():
            raise ConfigurationError(
                f"ChunkerCase.sample is a {type_name(self.sample)} with no text in "
                "it; it is a str for the rows to cut."
            )


_CHUNKER = "Chunker"


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _chunk_limit(sample: str) -> int:
    """The max_chars the rows ask of a sample: every word fits, and the whole does not."""
    return max(len(_collapsed(sample)) // 3, max(map(len, sample.split())))


def _chunks_read(answer: Any) -> List[str]:
    """The str chunks of an answer; another type is the job of the row that reads it."""
    if not exact_isinstance(answer, list):
        return []
    return [chunk for chunk in answer if exact_isinstance(chunk, str)]


async def _empty_text_gives_no_chunks(case: ChunkerCase, subject: _Subject) -> str:
    answer = await answered(case, lambda: subject("", _chunk_limit(case.sample)))

    def judge() -> str:
        if not exact_isinstance(answer, list):
            raise Wrong(f"it returned a {type_name(answer)}, not a list")
        if answer:
            raise Wrong(f"empty text gave {len(answer)} chunks")
        return "empty text gave no chunks"

    return await touch(case, judge)


async def _every_chunk_comes_from_the_text(case: ChunkerCase, subject: _Subject) -> str:
    limit = _chunk_limit(case.sample)
    answer = await answered(case, lambda: subject(case.sample, limit))

    def judge() -> str:
        if not exact_isinstance(answer, list):
            raise Wrong(f"it returned a {type_name(answer)}, not a list")
        if not answer:
            raise Wrong("text with words in it gave no chunks")
        whole = _collapsed(case.sample)
        for chunk in answer:
            if not exact_isinstance(chunk, str):
                raise Wrong(f"a chunk is a {type_name(chunk)}, not a str")
            if _collapsed(chunk) not in whole:
                raise Wrong("a chunk is not in the text, whitespace collapsed")
        return "each chunk is in the text, whitespace collapsed"

    return await touch(case, judge)


async def _max_chars_is_honored(case: ChunkerCase, subject: _Subject) -> str:
    limit = _chunk_limit(case.sample)
    answer = await answered(case, lambda: subject(case.sample, limit))

    def judge() -> str:
        chunks = _chunks_read(answer)
        for chunk in chunks:
            if len(chunk) > limit:
                raise Wrong(f"a chunk of {len(chunk)} characters stands over {limit}")
        return f"each chunk holds {limit} characters or fewer"

    return await touch(case, judge)


async def _same_arguments_same_chunks(case: ChunkerCase, subject: _Subject) -> str:
    limit = _chunk_limit(case.sample)
    first = await answered(case, lambda: subject(case.sample, limit))
    second = await answered(case, lambda: subject(case.sample, limit))
    same = await touch(case, lambda: _chunks_read(first) == _chunks_read(second))
    if not same:
        raise Wrong("two calls with the same arguments gave different chunks")
    return "two calls with the same arguments gave the same chunks"


CHUNKER_SUITE = callable_suite(
    CallableContract(
        name=_CHUNKER,
        arguments=lambda case, scratch: (case.sample, _chunk_limit(case.sample)),
        returns=list,
    ),
    (
        body_check("empty_text_gives_no_chunks", _CHUNKER, _empty_text_gives_no_chunks),
        body_check(
            "every_chunk_comes_from_the_text",
            _CHUNKER,
            _every_chunk_comes_from_the_text,
        ),
        body_check(
            "max_chars_is_honored_where_possible", _CHUNKER, _max_chars_is_honored
        ),
        body_check("same_arguments_same_chunks", _CHUNKER, _same_arguments_same_chunks),
    ),
)


# TextExtractor


def _written(scratch: Path, content: bytes, suffix: str) -> Path:
    path = scratch / f"sample{suffix}"
    path.write_bytes(content)
    return path


@dataclass(frozen=True, kw_only=True)
class TextExtractorCase(CallableCase):
    """A TextExtractor to check.

    sample is the bytes of a file of its format with text in it, and suffix the file
    name's ending, such as .html. corrupt is the bytes of a file of that format it
    cannot read whole, which answers the failure row too; without it, that it refuses
    a corrupt file is not observed. never_fails declares it reads any bytes, and
    failing_arguments are a path of the adopter's own it refuses. make takes no
    arguments.

    Raises:
        ConfigurationError: When a field is not the type it states, or never_fails
            is set and corrupt given.
    """

    sample: bytes
    suffix: str
    corrupt: Optional[bytes] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.sample) is not bytes or not self.sample:
            raise ConfigurationError(
                f"TextExtractorCase.sample is a {type_name(self.sample)} and empty or "
                "not bytes; it is the bytes of a file with text in it."
            )
        suffix = self.suffix
        if type(suffix) is not str or not suffix.startswith(".") or "/" in suffix:
            raise ConfigurationError(
                f"TextExtractorCase.suffix, a {type_name(suffix)}, is not a file name "
                "ending such as .html."
            )
        if self.corrupt is not None and type(self.corrupt) is not bytes:
            raise ConfigurationError(
                f"TextExtractorCase.corrupt is a {type_name(self.corrupt)}; it is "
                "bytes or None."
            )
        if self.never_fails and self.corrupt is not None:
            raise ConfigurationError(
                "TextExtractorCase sets never_fails and gives corrupt; an extractor "
                "that reads any bytes has no corrupt file, so the case declares one "
                "or the other."
            )

    def _failing_sample(self, scratch: Path) -> Optional[Tuple[object, ...]]:
        if self.failing_arguments is None and self.corrupt is not None:
            return (str(_written(scratch, self.corrupt, self.suffix)),)
        return self.failing_arguments


_TEXT_EXTRACTOR = "TextExtractor"


def _extractor_arguments(case: TextExtractorCase, scratch: Path) -> Tuple[object, ...]:
    return (str(_written(scratch, case.sample, case.suffix)),)


def _documents_read(answer: Any) -> List[Document]:
    """The Documents of an answer; another type is the job of the row that reads it."""
    if exact_isinstance(answer, str) or not exact_isinstance(answer, Sequence):
        return []
    return [item for item in answer if exact_isinstance(item, Document)]


async def _answers_documents(case: TextExtractorCase, subject: _Subject) -> str:
    with _scratch() as scratch:
        arguments = _extractor_arguments(case, scratch)
        answer = await answered(case, lambda: subject(*arguments))

    def judge() -> str:
        if exact_isinstance(answer, str) or not exact_isinstance(answer, Sequence):
            raise Wrong(
                f"it returned a {type_name(answer)}, not a sequence of Document"
            )
        if not answer:
            raise Wrong("it answered no Document for a file with text in it")
        for item in answer:
            if not exact_isinstance(item, Document):
                raise Wrong(f"it answered a {type_name(item)}, not a Document")
            if not exact_isinstance(item.page_content, str):
                raise Wrong(
                    f"a page_content is a {type_name(item.page_content)}, not a str"
                )
        return "each Document it answered has a str page_content"

    return await touch(case, judge)


async def _metadata_is_scalars(case: TextExtractorCase, subject: _Subject) -> str:
    with _scratch() as scratch:
        arguments = _extractor_arguments(case, scratch)
        answer = await answered(case, lambda: subject(*arguments))

    def judge() -> str:
        documents = _documents_read(answer)
        for document in documents:
            try:
                checked_document_metadata(document.metadata)
            except ConfigurationError as exc:
                raise Wrong(failure_words(exc)) from None
        return "the metadata of each Document holds only scalars"

    return await touch(case, judge)


async def _a_corrupt_file_refuses(
    case: TextExtractorCase, subject: _Subject
) -> ConformanceFinding:
    check = "a_corrupt_file_refuses"
    if case.never_fails:
        return not_applicable(check, "the case declares it never fails")
    corrupt = case.corrupt
    if corrupt is None:
        return not_observed(check, "the case gives no corrupt")
    with _scratch() as scratch:
        path = str(_written(scratch, corrupt, case.suffix))
        try:
            answer = await answered(case, lambda: subject(path))
        except Exception as exc:
            return await typed_refusal(case, check, "it", exc)
    close_stray(answer)
    shown = await touch(case, lambda: type_name(answer))
    return failed(check, f"it answered a {shown} for a corrupt file")


async def _a_repeated_call_is_equal(case: TextExtractorCase, subject: _Subject) -> str:
    with _scratch() as scratch:
        arguments = _extractor_arguments(case, scratch)
        first = await answered(case, lambda: subject(*arguments))
        second = await answered(case, lambda: subject(*arguments))

    def read(answer: Any) -> List[Tuple[object, object]]:
        return [(d.page_content, d.metadata) for d in _documents_read(answer)]

    same = await touch(case, lambda: read(first) == read(second))
    if not same:
        raise Wrong("two calls on one file gave different Documents")
    return "two calls on one file gave equal Documents"


async def _the_file_is_unchanged(case: TextExtractorCase, subject: _Subject) -> str:
    with _scratch() as scratch:
        path = _written(scratch, case.sample, case.suffix)
        await answered(case, lambda: subject(str(path)))
        if not await touch(case, path.is_file):
            raise Wrong("the file is gone after the call")
        after = await touch(case, path.read_bytes)
    if after != case.sample:
        raise Wrong("the file's bytes changed")
    return "the file kept its bytes"


TEXT_EXTRACTOR_SUITE = callable_suite(
    CallableContract(
        name=_TEXT_EXTRACTOR, arguments=_extractor_arguments, returns=Sequence
    ),
    (
        body_check(
            "answers_documents_with_str_content", _TEXT_EXTRACTOR, _answers_documents
        ),
        body_check("metadata_is_scalars", _TEXT_EXTRACTOR, _metadata_is_scalars),
        Check(
            name="a_corrupt_file_refuses",
            duty=_TEXT_EXTRACTOR,
            run=_a_corrupt_file_refuses,
        ),
        body_check(
            "a_repeated_call_is_equal", _TEXT_EXTRACTOR, _a_repeated_call_is_equal
        ),
        body_check("the_file_is_unchanged", _TEXT_EXTRACTOR, _the_file_is_unchanged),
    ),
)


# Pricing


@dataclass(frozen=True, kw_only=True)
class PricingCase(CallableCase):
    """A Pricing to check.

    model is a model it prices, which the usage it must answer for names. It is also
    handed a usage with no model and one with nothing on it, which it answers or
    refuses with a FairlibError. failing_arguments are the Usage it refuses, and
    never_fails declares it refuses nothing. make takes no arguments.

    Raises:
        ConfigurationError: When model is not a str with text in it.
    """

    model: str = "a-sample-model"

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.model) is not str or not self.model:
            raise ConfigurationError(
                f"PricingCase.model is a {type_name(self.model)} with no text in it; "
                "it is the name of a model this pricing prices."
            )


_PRICING = "Pricing"


def _priced_usage(case: PricingCase) -> Usage:
    return Usage(prompt_tokens=1000, completion_tokens=500, model=case.model)


async def _price_problem(case: PricingCase, subject: _Subject, usage: Usage) -> str:
    """What is wrong with the price it answers for usage, or nothing."""
    answer = await answered(case, lambda: subject(usage))
    price = optional_float(answer)
    if price is None or price < 0.0:
        shown = await touch(case, lambda: type_name(answer))
        return f"it answered a {shown} that is not a finite price of 0 or more"
    return ""


async def _answers_a_finite_price(case: PricingCase, subject: _Subject) -> str:
    problem = await _price_problem(case, subject, _priced_usage(case))
    if problem:
        raise Wrong(f"for a usage naming {case.model}, {problem}")
    no_model = Usage(prompt_tokens=1000, completion_tokens=500)
    for usage, what in ((no_model, "with no model"), (Usage(), "with nothing on it")):
        try:
            problem = await _price_problem(case, subject, usage)
        except FairlibError as exc:
            if blew_the_bound(exc):
                raise
            continue
        if problem:
            raise Wrong(f"for a usage {what}, {problem}")
    return (
        f"a usage naming {case.model} got a finite price of 0 or more, and each "
        "usage with no model got one too or a typed refusal"
    )


def _budget(case: PricingCase, pricing: _Subject) -> CostBudget:
    """A budget whose run hands pricing each usage as one of the case's model."""

    async def on_the_model(usage: Usage) -> float:
        return await cast(Awaitable[float], pricing(replace(usage, model=case.model)))

    return CostBudget(pricing=on_the_model)


PRICING_SUITE = callable_suite(
    CallableContract(
        name=_PRICING,
        arguments=lambda case, scratch: (_priced_usage(case),),
        returns=float,
    ),
    (
        body_check(
            "answers_a_finite_price_of_zero_or_more",
            _PRICING,
            _answers_a_finite_price,
        ),
    ),
    _seam_row(_PRICING, lambda case, s: {"agent": {"budget": _budget(case, s)}}),
)


__all__ = [
    "ACTION_VERIFIER_SUITE",
    "AGENT_BUILDER_SUITE",
    "CHECKER_SUITE",
    "CHUNKER_SUITE",
    "GROUNDED_CONTEXT_BUILDER_SUITE",
    "INPUT_SCREEN_SUITE",
    "PERCEPTION_SUITE",
    "POST_TOOL_HOOK_SUITE",
    "PRE_MODEL_HOOK_SUITE",
    "PRICING_SUITE",
    "SOURCE_LOOKUP_SUITE",
    "TEXT_EXTRACTOR_SUITE",
    "VALIDATOR_SUITE",
    "ActionVerifierCase",
    "AgentBuilderCase",
    "CallableCase",
    "CallableContract",
    "CheckerCase",
    "ChunkerCase",
    "GroundedContextBuilderCase",
    "InputScreenCase",
    "PerceptionCase",
    "PostToolHookCase",
    "PreModelHookCase",
    "PricingCase",
    "SourceLookupCase",
    "TextExtractorCase",
    "ValidatorCase",
    "callable_suite",
]
