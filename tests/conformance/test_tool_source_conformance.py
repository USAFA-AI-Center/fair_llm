# <NOT_REVIEWED>
# tests/conformance/test_tool_source_conformance.py
"""The tool source suite: each row passes a conforming source and fails a broken one."""

from __future__ import annotations

import asyncio
import time
from typing import Any, List, Sequence

import pytest
from pydantic import BaseModel

import fairlib.conformance
from fairlib.conformance import (
    CheckStatus,
    ConformanceReport,
    ToolSourceCase,
    check_conformance,
)
from fairlib.conformance.partners import MinimalToolSource
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.types import (
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
    ToolSourceContext,
)

_ROWS = (
    "declares_an_id",
    "tools_returns_tools",
    "names_are_unique",
    "a_listed_tool_resolves",
    "same_object_within_a_step",
    "open_and_close_bracket_a_run",
    "close_runs_after_an_error",
    "a_per_step_change_is_honored",
    "tools_cooperates_with_the_loop",
    "runs_with_partners",
)


class _Input(BaseModel):
    text: str


class _Tool(AbstractTool):
    description = "Answers with its input."
    input_schema = _Input
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str) -> None:
        self.name = name

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        return TextResult(result=tool_input.text)


class _Good(ToolSource):
    """A conforming source a test breaks one member of."""

    id = "good"

    def __init__(self) -> None:
        self._held = (_Tool("alpha"), _Tool("beta"))

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        return self._held


def _check(make: Any, **kwargs: Any) -> ConformanceReport:
    return asyncio.run(
        check_conformance(ToolSourceCase(make=make, timeout_seconds=5, **kwargs))
    )


def _status(report: ConformanceReport, row: str) -> CheckStatus:
    return next(item.status for item in report.findings if item.check == row)


def _detail(report: ConformanceReport, row: str) -> str:
    return next(item.detail for item in report.findings if item.check == row)


def test_the_suite_has_its_rows_in_order() -> None:
    report = _check(_Good)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "ToolSource"


def test_a_conforming_source_passes_every_row() -> None:
    report = _check(_Good)
    assert [
        (item.check, item.detail)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ] == []


def test_the_partner_passes_with_tools_and_with_none() -> None:
    for make in (
        lambda: MinimalToolSource((_Tool("a"), _Tool("b"))),
        lambda: MinimalToolSource(),
    ):
        report = _check(make)
        assert [
            (item.check, item.detail)
            for item in report.findings
            if item.status is not CheckStatus.PASSED
        ] == []


def test_the_partner_declares_the_least_and_answers_what_it_was_given() -> None:
    tool = _Tool("a")
    source = MinimalToolSource((tool,))
    assert list(asyncio.run(source.tools(ToolSourceContext("r", 0)))) == [tool]
    assert type(source).open is ToolSource.open
    assert type(source).close is ToolSource.close


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "ToolSourceCase" in fairlib.conformance.__all__


def test_make_must_return_a_tool_source() -> None:
    report = _check(lambda: object())
    assert all(item.status is CheckStatus.FAILED for item in report.findings)
    assert "an instance of object, not of ToolSource" in report.findings[0].detail


@pytest.mark.parametrize("bad_id", ["", "  ", 7, None])
def test_an_id_that_is_not_a_name_fails(bad_id: object) -> None:
    class _BadId(_Good):
        id = bad_id  # type: ignore[assignment]

    report = _check(_BadId)
    assert _status(report, "declares_an_id") is CheckStatus.FAILED


def test_a_tools_that_is_not_async_fails() -> None:
    class _Sync(_Good):
        def tools(self, context: ToolSourceContext) -> Any:  # type: ignore[override]
            return self._held

    report = _check(_Sync)
    assert _status(report, "tools_returns_tools") is CheckStatus.FAILED
    assert "awaitable" in _detail(report, "tools_returns_tools")


@pytest.mark.parametrize(
    "answer", [None, "alpha", 7, {"alpha": 1}], ids=["none", "str", "int", "dict"]
)
def test_an_answer_that_is_not_a_sequence_fails(answer: object) -> None:
    class _Odd(_Good):
        async def tools(self, context: ToolSourceContext) -> Any:
            return answer

    report = _check(_Odd)
    assert _status(report, "tools_returns_tools") is CheckStatus.FAILED


def test_a_listed_object_that_is_no_tool_fails() -> None:
    class _NotTools(_Good):
        async def tools(self, context: ToolSourceContext) -> Any:
            return [object()]

    report = _check(_NotTools)
    assert _status(report, "tools_returns_tools") is CheckStatus.FAILED


def test_a_repeated_name_fails() -> None:
    class _Twins(_Good):
        def __init__(self) -> None:
            self._held = (_Tool("twin"), _Tool("twin"))

    report = _check(_Twins)
    assert _status(report, "names_are_unique") is CheckStatus.FAILED
    assert "twin" in _detail(report, "names_are_unique")


def test_a_new_object_on_every_read_fails_the_same_object_row() -> None:
    class _Fresh(_Good):
        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            return (_Tool("alpha"),)

    report = _check(_Fresh)
    assert _status(report, "same_object_within_a_step") is CheckStatus.FAILED
    assert "alpha" in _detail(report, "same_object_within_a_step")


def test_a_listing_only_the_registry_cannot_take_fails_the_resolve_row() -> None:
    class _Reserved(_Good):
        def __init__(self) -> None:
            self._held = (_Tool("final_answer"),)

    report = _check(_Reserved)
    assert _status(report, "a_listed_tool_resolves") is CheckStatus.FAILED
    assert "reserved" in _detail(report, "a_listed_tool_resolves")


def test_an_open_that_raises_fails_the_bracket_row() -> None:
    class _NoOpen(_Good):
        async def open(self, context: ToolSourceContext) -> None:
            raise ValueError("cannot connect")

    report = _check(_NoOpen)
    assert _status(report, "open_and_close_bracket_a_run") is CheckStatus.FAILED
    assert "open" in _detail(report, "open_and_close_bracket_a_run")


def test_a_close_that_raises_fails_both_close_rows() -> None:
    class _NoClose(_Good):
        async def close(self) -> None:
            raise ValueError("cannot hang up")

    report = _check(_NoClose)
    assert _status(report, "open_and_close_bracket_a_run") is CheckStatus.FAILED
    assert _status(report, "close_runs_after_an_error") is CheckStatus.FAILED
    assert "cannot hang up" in _detail(report, "close_runs_after_an_error")


def test_a_source_that_cannot_open_again_fails_the_bracket_row() -> None:
    class _Once(_Good):
        def __init__(self) -> None:
            super().__init__()
            self._opens = 0

        async def open(self, context: ToolSourceContext) -> None:
            self._opens += 1
            if self._opens > 1:
                raise ConfigurationError("already used")

    report = _check(_Once)
    assert _status(report, "open_and_close_bracket_a_run") is CheckStatus.FAILED
    assert "already used" in _detail(report, "open_and_close_bracket_a_run")


def test_a_source_that_cannot_open_again_after_an_error_fails_the_error_row() -> None:
    class _BrokenAfterError(_Good):
        def __init__(self) -> None:
            super().__init__()
            self._closes = 0

        async def close(self) -> None:
            self._closes += 1

        async def open(self, context: ToolSourceContext) -> None:
            if self._closes:
                raise ConfigurationError("closed for good")

    report = _check(_BrokenAfterError)
    assert _status(report, "close_runs_after_an_error") is CheckStatus.FAILED


def test_a_source_that_changes_per_step_passes_and_is_read_per_step() -> None:
    class _PerStep(ToolSource):
        id = "per_step"

        def __init__(self) -> None:
            self._by_step = [(_Tool("zero"),), (_Tool("one"),), (_Tool("two"),)]

        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            return self._by_step[min(context.step, 2)]

    report = _check(_PerStep)
    assert _status(report, "a_per_step_change_is_honored") is CheckStatus.PASSED
    assert "3 different" in _detail(report, "a_per_step_change_is_honored")
    assert _status(report, "same_object_within_a_step") is CheckStatus.PASSED


def test_a_source_that_answers_one_read_apart_fails_the_per_step_row() -> None:
    class _Drifts(ToolSource):
        id = "drifts"

        def __init__(self) -> None:
            self._reads = 0
            self._alpha, self._beta = _Tool("alpha"), _Tool("beta")

        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            self._reads += 1
            return (self._alpha,) if self._reads % 2 else (self._beta,)

    report = _check(_Drifts)
    assert _status(report, "a_per_step_change_is_honored") is CheckStatus.FAILED


def test_a_tools_that_blocks_the_loop_fails_the_cooperation_row() -> None:
    class _Blocks(_Good):
        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            time.sleep(0.3)
            return self._held

    report = _check(_Blocks)
    assert _status(report, "tools_cooperates_with_the_loop") is CheckStatus.FAILED


def test_a_source_that_hangs_is_a_failed_finding_within_the_bound() -> None:
    class _Hangs(_Good):
        async def open(self, context: ToolSourceContext) -> None:
            await asyncio.sleep(60)

    started = time.monotonic()
    report = asyncio.run(
        check_conformance(ToolSourceCase(make=_Hangs, timeout_seconds=0.05))
    )
    assert time.monotonic() - started < 10
    assert _status(report, "open_and_close_bracket_a_run") is CheckStatus.FAILED


def test_the_same_source_twice_from_make_fails_every_row() -> None:
    shared = _Good()
    report = _check(lambda: shared)
    assert all(item.status is CheckStatus.FAILED for item in report.findings)


def test_the_rows_read_only_the_contract() -> None:
    """A source holding nothing beyond the contract's members passes."""
    calls: List[str] = []

    class _Minimal(ToolSource):
        id = "minimal"

        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            calls.append("tools")
            return ()

    report = _check(_Minimal)
    assert report.ok
    assert calls
