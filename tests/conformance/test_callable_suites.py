# <NOT_REVIEWED>
"""Each callable contract's suite: a minimal partner passes, and each bad partner fails its row."""

from __future__ import annotations

import asyncio
import os
import stat
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

from fairlib.conformance import (
    ActionVerifierCase,
    AgentBuilderCase,
    CheckerCase,
    CheckStatus,
    ConformanceReport,
    GroundedContextBuilderCase,
    SourceLookupCase,
    ValidatorCase,
    check_conformance,
)
from fairlib.conformance.callables import SOURCE_LOOKUP_SUITE
from fairlib.conformance.partners import (
    minimal_action_verifier,
    minimal_agent_builder,
    minimal_checker,
    minimal_grounded_context_builder,
    minimal_source_lookup,
    minimal_validator,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import Verdict
from fairlib.core.grounding import (
    GroundedContext,
    SourceLookupResult,
    SourceLookupStatus,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.types import (
    CheckContext,
    CheckResult,
    Document,
    TaskSpec,
    TextResult,
    VerificationContext,
    VerificationResult,
)
from tests.conftest import marked_block


def _status(report: ConformanceReport, check: str) -> CheckStatus:
    return next(f.status for f in report.findings if f.check == check)


def _detail(report: ConformanceReport, check: str) -> str:
    return next(f.detail for f in report.findings if f.check == check)


def _context(observation: str) -> VerificationContext:
    return VerificationContext(
        step=0,
        tool_name="sample",
        tool_input=None,
        observation=observation,
        output=TextResult(result=observation),
    )


async def _action_report(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("passing", _context("seen"))
    kwargs.setdefault("rejecting", _context(""))
    kwargs.setdefault("never_fails", True)
    return await check_conformance(
        ActionVerifierCase(make=lambda: subject, timeout_seconds=5.0, **kwargs)
    )


async def _validator_report(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("approved", "an answer")
    kwargs.setdefault("rejected", "")
    kwargs.setdefault("never_fails", True)
    return await check_conformance(
        ValidatorCase(make=lambda: subject, timeout_seconds=5.0, **kwargs)
    )


async def _checker_report(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("never_fails", True)
    kwargs.setdefault("timeout_seconds", 5.0)
    return await check_conformance(CheckerCase(make=lambda: subject, **kwargs))


_REFUSED_TASK = TaskSpec(
    task_id="refused", prompt="p", check=minimal_checker, tools=("a_tool",)
)


async def _builder_report(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("failing_arguments", (_REFUSED_TASK, Path(".")))
    return await check_conformance(
        AgentBuilderCase(make=lambda: subject, timeout_seconds=5.0, **kwargs)
    )


async def _grounder_report(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("never_fails", True)
    return await check_conformance(
        GroundedContextBuilderCase(make=lambda: subject, timeout_seconds=5.0, **kwargs)
    )


async def _lookup_report(subject: Any, **kwargs: Any) -> ConformanceReport:
    kwargs.setdefault("found", "minimal://found")
    kwargs.setdefault("absent", "minimal://absent")
    kwargs.setdefault("unreachable", "minimal://unreachable")
    kwargs.setdefault("never_fails", True)
    return await check_conformance(
        SourceLookupCase(make=lambda: subject, timeout_seconds=5.0, **kwargs)
    )


@pytest.mark.asyncio
async def test_the_minimal_action_verifier_conforms() -> None:
    report = await _action_report(minimal_action_verifier)
    assert report.ok, report.render()
    assert report.interface == "ActionVerifier"


@pytest.mark.asyncio
async def test_the_minimal_validator_conforms() -> None:
    report = await _validator_report(minimal_validator)
    assert report.ok, report.render()
    assert report.interface == "Validator"


@pytest.mark.asyncio
async def test_the_minimal_checker_conforms() -> None:
    report = await _checker_report(minimal_checker)
    assert report.ok, report.render()
    assert report.interface == "Checker"


@pytest.mark.asyncio
async def test_the_minimal_agent_builder_conforms() -> None:
    report = await _builder_report(minimal_agent_builder)
    assert report.ok, report.render()
    assert report.interface == "AgentBuilder"


@pytest.mark.asyncio
async def test_the_minimal_source_lookup_conforms() -> None:
    report = await _lookup_report(minimal_source_lookup)
    assert report.ok, report.render()
    assert report.interface == "SourceLookup"


@pytest.mark.asyncio
async def test_the_minimal_grounded_context_builder_conforms() -> None:
    report = await _grounder_report(minimal_grounded_context_builder)
    assert report.ok, report.render()
    assert report.interface == "GroundedContextBuilder"


@pytest.mark.asyncio
async def test_the_adopters_checker_needs_only_make_and_its_declaration() -> None:
    async def check(context: CheckContext) -> CheckResult:
        return CheckResult(passed="42" in context.answer)

    report = await check_conformance(CheckerCase(make=lambda: check, never_fails=True))
    assert report.ok, report.render()


@pytest.mark.parametrize(
    "report_for",
    [
        _action_report,
        _validator_report,
        _checker_report,
        _lookup_report,
        _grounder_report,
    ],
    ids=["action_verifier", "validator", "checker", "source_lookup", "grounder"],
)
@pytest.mark.asyncio
async def test_a_case_with_no_declaration_leaves_the_failure_row_not_observed(
    report_for: Any,
) -> None:
    subjects = {
        _action_report: minimal_action_verifier,
        _validator_report: minimal_validator,
        _checker_report: minimal_checker,
        _lookup_report: minimal_source_lookup,
        _grounder_report: minimal_grounded_context_builder,
    }
    report = await report_for(subjects[report_for], never_fails=False)
    assert _status(report, "failure_is_typed") is CheckStatus.NOT_OBSERVED
    assert not report.ok


@pytest.mark.asyncio
async def test_never_fails_reads_the_failure_row_not_applicable() -> None:
    report = await _checker_report(minimal_checker)
    assert _status(report, "failure_is_typed") is CheckStatus.NOT_APPLICABLE


@pytest.mark.parametrize(
    "case_type",
    [
        ActionVerifierCase,
        ValidatorCase,
        CheckerCase,
        AgentBuilderCase,
        GroundedContextBuilderCase,
    ],
    ids=["action_verifier", "validator", "checker", "agent_builder", "grounder"],
)
def test_a_case_that_never_fails_and_gives_a_failing_sample_is_refused(
    case_type: Any,
) -> None:
    with pytest.raises(ConfigurationError, match="never_fails.*failing_arguments"):
        case_type(
            make=lambda: minimal_checker,
            never_fails=True,
            failing_arguments=("anything",),
        )


def test_a_source_lookup_case_that_never_fails_and_gives_a_failing_sample_is_refused() -> (
    None
):
    with pytest.raises(ConfigurationError, match="never_fails.*failing_arguments"):
        SourceLookupCase(
            make=lambda: minimal_source_lookup,
            found="minimal://found",
            never_fails=True,
            failing_arguments=("anything",),
        )


def test_a_source_lookup_case_with_no_locator_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="SourceLookupCase.*locator"):
        SourceLookupCase(make=lambda: minimal_source_lookup, never_fails=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "locator"),
    [
        ("found", "minimal://found"),
        ("absent", "minimal://absent"),
        ("unreachable", "minimal://unreachable"),
    ],
)
async def test_the_arm_calls_a_lookup_only_with_a_locator_the_case_gave(
    field: str, locator: str
) -> None:
    called = set()

    async def records(given: str) -> SourceLookupResult:
        called.add(given)
        return await minimal_source_lookup(given)

    fields = {"found": None, "absent": None, "unreachable": None, field: locator}
    report = await _lookup_report(records, **fields)
    assert called == {locator}
    assert _status(report, "returns_the_contract_type") is CheckStatus.PASSED


@pytest.mark.asyncio
async def test_the_arm_calls_a_lookup_with_the_first_locator_present() -> None:
    called = set()

    async def records(given: str) -> SourceLookupResult:
        called.add(given)
        return await minimal_source_lookup(given)

    case = SourceLookupCase(
        make=lambda: records,
        found=None,
        absent="minimal://absent",
        unreachable="minimal://unreachable",
        never_fails=True,
        timeout_seconds=5.0,
    )
    finding = next(
        check
        for check in SOURCE_LOOKUP_SUITE.checks
        if check.name == "returns_the_contract_type"
    )
    await finding.run(case, records)
    assert called == {"minimal://absent"}


async def _verifier_none_feedback(context: VerificationContext) -> VerificationResult:
    return VerificationResult(passed=bool(context.observation), feedback=None)  # type: ignore[arg-type]


async def _verifier_rejects_only_by_a_none_feedback(
    context: VerificationContext,
) -> VerificationResult:
    if context.observation:
        return VerificationResult.approve()
    return VerificationResult(passed=False, feedback=None)  # type: ignore[arg-type]


async def _verifier_always_passes(context: VerificationContext) -> VerificationResult:
    return VerificationResult.approve()


async def _verifier_always_rejects(context: VerificationContext) -> VerificationResult:
    return VerificationResult.reject("never")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "check"),
    [
        (_verifier_none_feedback, "a_passing_result_carries_str_feedback"),
        (_verifier_always_rejects, "a_passing_result_carries_str_feedback"),
        (
            _verifier_rejects_only_by_a_none_feedback,
            "a_rejecting_result_carries_str_feedback",
        ),
        (_verifier_always_passes, "a_rejecting_result_carries_str_feedback"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
async def test_an_action_verifier_that_breaks_a_rule_fails_that_row(
    subject: Any, check: str
) -> None:
    report = await _action_report(subject)
    assert _status(report, check) is CheckStatus.FAILED, report.render()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "check"),
    [
        ("passing", "a_passing_result_carries_str_feedback"),
        ("rejecting", "a_rejecting_result_carries_str_feedback"),
    ],
)
async def test_an_action_verifier_row_with_no_sample_is_not_observed(
    field: str, check: str
) -> None:
    report = await _action_report(minimal_action_verifier, **{field: None})
    assert _status(report, check) is CheckStatus.NOT_OBSERVED


async def _validator_none_feedback(response: str) -> Verdict:
    return Verdict(approved=bool(response), feedback=None)  # type: ignore[arg-type]


async def _validator_rejects_only_by_a_none_feedback(response: str) -> Verdict:
    if response:
        return Verdict.approve()
    return Verdict(approved=False, feedback=None)  # type: ignore[arg-type]


async def _validator_answers_a_bool(response: str) -> bool:
    return True


async def _validator_always_approves(response: str) -> Verdict:
    return Verdict.approve()


async def _validator_always_rejects(response: str) -> Verdict:
    return Verdict.reject("never")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "check"),
    [
        (_validator_none_feedback, "an_approved_verdict_carries_str_feedback"),
        (_validator_always_rejects, "an_approved_verdict_carries_str_feedback"),
        (_validator_answers_a_bool, "an_approved_verdict_carries_str_feedback"),
        (
            _validator_rejects_only_by_a_none_feedback,
            "a_rejected_verdict_carries_str_feedback",
        ),
        (_validator_always_approves, "a_rejected_verdict_carries_str_feedback"),
        (_validator_answers_a_bool, "a_rejected_verdict_carries_str_feedback"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
async def test_a_validator_that_breaks_a_rule_fails_that_row(
    subject: Any, check: str
) -> None:
    report = await _validator_report(subject)
    assert _status(report, check) is CheckStatus.FAILED, report.render()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "check"),
    [
        ("approved", "an_approved_verdict_carries_str_feedback"),
        ("rejected", "a_rejected_verdict_carries_str_feedback"),
    ],
)
async def test_a_validator_row_with_no_sample_is_not_observed(
    field: str, check: str
) -> None:
    report = await _validator_report(minimal_validator, **{field: None})
    assert _status(report, check) is CheckStatus.NOT_OBSERVED


async def _reads_with_no_care(context: CheckContext) -> CheckResult:
    text = (context.workspace / "out.txt").read_text(encoding="utf-8")
    return CheckResult(passed=text == "right")


async def _follows_links_only(context: CheckContext) -> CheckResult:
    """Follows a link to whatever it names; a directory or a pipe is a plain miss."""
    path = context.workspace / "out.txt"
    if not path.exists() or not stat.S_ISREG(path.stat().st_mode):
        return CheckResult(passed=False)
    return CheckResult(passed=path.read_text(encoding="utf-8") == "right")


async def _raises_on_a_directory_only(context: CheckContext) -> CheckResult:
    """Survives every shape but a directory, where it lets the raw error out."""
    path = context.workspace / "out.txt"
    if path.is_symlink() or path.is_fifo():
        return CheckResult(passed=False)
    return CheckResult(passed=path.read_text(encoding="utf-8") == "right")


async def _blocks_on_a_pipe_only(context: CheckContext) -> CheckResult:
    """Survives every shape but a pipe, whose open blocks the reader."""
    path = context.workspace / "out.txt"
    if path.is_symlink() or path.is_dir():
        return CheckResult(passed=False)
    return CheckResult(passed=path.read_text(encoding="utf-8") == "right")


async def _refuses_whatever_it_cannot_read(context: CheckContext) -> CheckResult:
    """A typed refusal is as good as a miss."""
    raise ConfigurationError("this workspace is not one this checker reads")


async def _reads_with_care(context: CheckContext) -> CheckResult:
    """What a careful checker does: never follow a link, never block, regular files only."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(context.workspace / "out.txt", flags)
    except OSError:
        return CheckResult(passed=False)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return CheckResult(passed=False)
        return CheckResult(passed=os.read(fd, 16) == b"right")
    finally:
        os.close(fd)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subject", [_reads_with_care, _refuses_whatever_it_cannot_read]
)
async def test_a_careful_checker_survives_every_shape_at_a_checked_path(
    subject: Any,
) -> None:
    report = await _checker_report(
        subject,
        checked_path="out.txt",
        checked_text="right",
        never_fails=True,
    )
    for check in (
        "survives_a_link_at_a_checked_path",
        "survives_a_directory_at_a_checked_path",
        "survives_a_pipe_at_a_checked_path",
    ):
        assert _status(report, check) is CheckStatus.PASSED, report.render()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "check"),
    [
        (_reads_with_no_care, "survives_a_link_at_a_checked_path"),
        (_follows_links_only, "survives_a_link_at_a_checked_path"),
        (_raises_on_a_directory_only, "survives_a_directory_at_a_checked_path"),
        (_blocks_on_a_pipe_only, "survives_a_pipe_at_a_checked_path"),
    ],
    ids=["raw_error", "followed", "directory", "pipe"],
)
async def test_a_checker_that_trusts_the_workspace_fails_that_row(
    subject: Any, check: str
) -> None:
    report = await _checker_report(
        subject, checked_path="out.txt", checked_text="right", timeout_seconds=0.5
    )
    assert _status(report, check) is CheckStatus.FAILED, report.render()


@pytest.mark.asyncio
async def test_a_reader_blocked_on_the_pipe_is_a_finding_within_the_bound() -> None:
    started = time.perf_counter()
    report = await _checker_report(
        _blocks_on_a_pipe_only,
        checked_path="out.txt",
        checked_text="right",
        timeout_seconds=0.3,
    )
    assert time.perf_counter() - started < 10
    assert "exceeded timeout_seconds" in _detail(
        report, "survives_a_pipe_at_a_checked_path"
    )


@pytest.mark.asyncio
async def test_a_checker_that_reads_no_file_leaves_the_workspace_rows_not_applicable() -> (
    None
):
    report = await _checker_report(minimal_checker)
    for check in (
        "survives_a_link_at_a_checked_path",
        "survives_a_directory_at_a_checked_path",
        "survives_a_pipe_at_a_checked_path",
    ):
        assert _status(report, check) is CheckStatus.NOT_APPLICABLE


@pytest.mark.parametrize("path", ["/etc/passwd", "../out.txt", "a/../../out.txt", ""])
def test_a_checked_path_outside_the_workspace_is_refused(path: str) -> None:
    with pytest.raises(ConfigurationError, match="checked_path"):
        CheckerCase(make=lambda: minimal_checker, checked_path=path)


@pytest.mark.asyncio
async def test_a_passed_that_is_not_a_bool_fails_its_row() -> None:
    async def forged(context: CheckContext) -> CheckResult:
        result = CheckResult(passed=True)
        object.__setattr__(result, "passed", 1)
        return result

    report = await _checker_report(forged)
    assert _status(report, "passed_is_an_exact_bool") is CheckStatus.FAILED
    assert "int" in _detail(report, "passed_is_an_exact_bool")


@pytest.mark.asyncio
async def test_a_checker_that_answers_a_bool_fails_two_rows() -> None:
    async def answers_a_bool(context: CheckContext) -> bool:
        return True

    report = await _checker_report(answers_a_bool)
    assert _status(report, "returns_the_contract_type") is CheckStatus.FAILED
    assert _status(report, "passed_is_an_exact_bool") is CheckStatus.FAILED


class _Agent(AbstractAgent):
    def __init__(self, bus: Optional[AgentEventBus]) -> None:
        self.events = bus

    async def arun(self, user_input: Any, *, resume: bool = False) -> str:
        return "an answer"


_ONE_AGENT = _Agent(AgentEventBus())


async def _reuses_one_agent(task: TaskSpec, workspace: Path) -> AbstractAgent:
    if task.tools:
        raise ConfigurationError("no tools")
    return _ONE_AGENT


async def _builds_with_no_bus(task: TaskSpec, workspace: Path) -> AbstractAgent:
    if task.tools:
        raise ConfigurationError("no tools")
    return _Agent(None)


class _NotABus:
    """Not an AgentEventBus, whatever it says."""


async def _builds_with_a_false_bus(task: TaskSpec, workspace: Path) -> AbstractAgent:
    if task.tools:
        raise ConfigurationError("no tools")
    return _Agent(_NotABus())  # type: ignore[arg-type]


async def _refuses_raw(task: TaskSpec, workspace: Path) -> AbstractAgent:
    if task.tools:
        raise ValueError("no tools")
    return _Agent(AgentEventBus())


async def _never_refuses(task: TaskSpec, workspace: Path) -> AbstractAgent:
    return _Agent(AgentEventBus())


async def _builds_a_string(task: TaskSpec, workspace: Path) -> str:
    return "an agent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "check"),
    [
        (_reuses_one_agent, "builds_a_new_agent_each_call"),
        (_builds_with_no_bus, "the_agent_has_a_bus_on_events"),
        (_builds_with_a_false_bus, "the_agent_has_a_bus_on_events"),
        (_builds_a_string, "the_agent_has_a_bus_on_events"),
        (_builds_a_string, "returns_the_contract_type"),
        (_refuses_raw, "failure_is_typed"),
        (_never_refuses, "failure_is_typed"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
async def test_an_agent_builder_that_breaks_a_rule_fails_that_row(
    subject: Any, check: str
) -> None:
    report = await _builder_report(subject)
    assert _status(report, check) is CheckStatus.FAILED, report.render()


@pytest.mark.asyncio
async def test_an_agent_builder_receives_the_cases_task_and_a_real_directory() -> None:
    seen = []
    wanted = TaskSpec(task_id="mine", prompt="p", check=minimal_checker)

    async def records(task: TaskSpec, workspace: Path) -> AbstractAgent:
        seen.append((task, workspace.is_dir()))
        return _Agent(AgentEventBus())

    await _builder_report(
        records, task=wanted, failing_arguments=None, never_fails=True
    )
    assert seen and all(entry == (wanted, True) for entry in seen)


async def _lookup_answers_found(locator: str) -> SourceLookupResult:
    return SourceLookupResult(SourceLookupStatus.FOUND)


async def _lookup_answers_absent(locator: str) -> SourceLookupResult:
    return SourceLookupResult(SourceLookupStatus.ABSENT)


async def _lookup_answers_text(locator: str) -> SourceLookupResult:
    return SourceLookupResult("found")  # type: ignore[arg-type]


async def _lookup_raises_when_unreachable(locator: str) -> SourceLookupResult:
    if locator == "minimal://unreachable":
        raise ConfigurationError("the source cannot be reached")
    return await minimal_source_lookup(locator)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "check"),
    [
        (_lookup_answers_absent, "answers_found"),
        (_lookup_answers_text, "answers_found"),
        (_lookup_answers_found, "answers_absent"),
        (_lookup_answers_text, "answers_absent"),
        (_lookup_answers_found, "an_unreachable_source_answers_unavailable"),
        (_lookup_raises_when_unreachable, "an_unreachable_source_answers_unavailable"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
async def test_a_source_lookup_that_breaks_a_rule_fails_that_row(
    subject: Any, check: str
) -> None:
    report = await _lookup_report(subject)
    assert _status(report, check) is CheckStatus.FAILED, report.render()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "check"),
    [
        ("found", "answers_found"),
        ("absent", "answers_absent"),
        ("unreachable", "an_unreachable_source_answers_unavailable"),
    ],
)
async def test_a_source_lookup_row_with_no_locator_is_not_observed(
    field: str, check: str
) -> None:
    report = await _lookup_report(minimal_source_lookup, **{field: None})
    assert _status(report, check) is CheckStatus.NOT_OBSERVED


async def _raises_raw(*arguments: Any) -> Any:
    await asyncio.sleep(0)
    raise ValueError("never answers")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "report_for",
    [
        _action_report,
        _validator_report,
        _checker_report,
        _lookup_report,
        _grounder_report,
    ],
    ids=["action_verifier", "validator", "checker", "source_lookup", "grounder"],
)
async def test_each_contract_runs_the_shared_arm(report_for: Any) -> None:
    report = await report_for(_raises_raw)
    assert _status(report, "returns_the_contract_type") is CheckStatus.FAILED
    assert _status(report, "is_callable") is CheckStatus.PASSED


@pytest.mark.asyncio
async def test_a_builder_that_takes_the_wrong_arguments_fails_the_bind_row() -> None:
    async def takes_one(task: TaskSpec) -> AbstractAgent:
        return _Agent(AgentEventBus())

    report = await _builder_report(takes_one)
    assert _status(report, "binds_the_contract_arguments") is CheckStatus.FAILED


def _angle(number: int) -> str:
    return f"<<{number}>>"


async def _one_source_for_all(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    context = marked_block(documents, _angle, start_index)
    return GroundedContext(
        sources=context.sources[:1], prompt_block=context.prompt_block
    )


async def _sources_reversed(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    context = marked_block(documents, _angle, start_index)
    return GroundedContext(
        sources=tuple(reversed(context.sources)), prompt_block=context.prompt_block
    )


async def _numbering_restarts(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    return marked_block(documents, _angle, 1)


async def _one_marker_for_all(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    return marked_block(documents, lambda number: "<<a>>", start_index)


async def _markers_left_out_of_the_block(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    context = marked_block(documents, _angle, start_index)
    return GroundedContext(sources=context.sources, prompt_block="Some passages.")


async def _markers_are_urls(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    return marked_block(
        documents, lambda number: f"https://markers.test/{number}", start_index
    )


async def _markers_are_plain_letters(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    return marked_block(documents, lambda number: "abcdefgh"[number], start_index)


async def _a_forged_marker_survives(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    return marked_block(documents, _angle, start_index, text=lambda passage: passage)


async def _refuses_no_documents(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    if not documents:
        raise ConfigurationError("there is nothing to build")
    return marked_block(documents, _angle, start_index)


async def _invents_a_source(
    documents: Sequence[Document], start_index: int
) -> GroundedContext:
    return marked_block(documents or [Document("Filler.")], _angle, start_index)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "check"),
    [
        (_one_source_for_all, "one_source_per_document"),
        (_sources_reversed, "one_source_per_document"),
        (_numbering_restarts, "markers_are_distinct_across_calls"),
        (_one_marker_for_all, "markers_are_distinct_across_calls"),
        (_markers_left_out_of_the_block, "each_marker_is_in_the_prompt"),
        (_markers_are_urls, "the_citation_path_reads_the_markers_back"),
        (_markers_are_plain_letters, "the_citation_path_reads_the_markers_back"),
        (_a_forged_marker_survives, "a_forged_marker_is_neutralized"),
        (_refuses_no_documents, "empty_input_is_fine"),
        (_invents_a_source, "empty_input_is_fine"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
async def test_a_grounded_context_builder_that_breaks_a_rule_fails_that_row(
    subject: Any, check: str
) -> None:
    report = await _grounder_report(subject)
    assert _status(report, check) is CheckStatus.FAILED, report.render()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "marker",
    ["[{}]", "<<{}>>", "(source {})", "{{{{cite:{}}}}}", "\u00a7{}\u00a7"],
    ids=["brackets", "angles", "words", "braces", "section_signs"],
)
async def test_the_semantic_rows_hold_for_any_marker_form(marker: str) -> None:
    async def subject(
        documents: Sequence[Document], start_index: int
    ) -> GroundedContext:
        def text(passage: str) -> str:
            # This form's own neutralizing: the digits of a marker in a passage go.
            for number in range(start_index, start_index + len(documents)):
                passage = passage.replace(marker.format(number), "(a marker)")
            return passage

        return marked_block(documents, marker.format, start_index, text=text)

    report = await _grounder_report(subject)
    assert report.ok, report.render()


@pytest.mark.asyncio
async def test_a_builder_that_writes_each_marker_twice_is_not_held_to_one_count() -> (
    None
):
    async def subject(
        documents: Sequence[Document], start_index: int
    ) -> GroundedContext:
        context = marked_block(documents, _angle, start_index)
        listed = " ".join(source.marker for source in context.sources)
        return GroundedContext(
            sources=context.sources,
            prompt_block=f"Sources: {listed}\n{context.prompt_block}",
        )

    report = await _grounder_report(subject)
    assert report.ok, report.render()
