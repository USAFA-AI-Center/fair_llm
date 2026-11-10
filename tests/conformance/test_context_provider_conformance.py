# <NOT_REVIEWED>
# tests/conformance/test_context_provider_conformance.py
"""The context provider suite: each row passes a conforming provider and fails a broken one."""

from __future__ import annotations

import asyncio
import time
from typing import Any, List, Optional, Sequence

import pytest

import fairlib
import fairlib.conformance
from fairlib.conformance import (
    CheckStatus,
    ConformanceReport,
    ContextProviderCase,
    check_conformance,
)
from fairlib.conformance.partners import MinimalContextProvider
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.message import MediaBlock, Message, TextBlock, ToolCallBlock
from fairlib.core.session_log import TranscriptView
from fairlib.core.session_records import Commit
from fairlib.core.types import Taint
from tests.core.log_view import TEXT

_ROWS = (
    "id_is_a_stable_name",
    "provide_gives_an_awaitable",
    "provide_answers_user_messages",
    "provide_reads_the_view_only",
    "provide_answers_without_a_request",
    "bind_event_bus_takes_a_bus_and_none",
    "provide_cooperates_with_the_loop",
    "runs_with_partners",
)


class _Good(ContextProvider):
    """Names the request it was given; a test breaks one duty."""

    @property
    def id(self) -> str:
        return "good"

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        if request is None:
            return (Message.user("No request is in progress."),)
        return [Message.user(f"Notes for: {request.text}")]


def _check(make: Any, **kwargs: Any) -> ConformanceReport:
    return asyncio.run(
        check_conformance(ContextProviderCase(make=make, timeout_seconds=5, **kwargs))
    )


def _status(report: ConformanceReport, row: str) -> CheckStatus:
    return next(item.status for item in report.findings if item.check == row)


def _failed(report: ConformanceReport) -> List[str]:
    return [item.check for item in report.failures]


def _not_passed(report: ConformanceReport) -> List[tuple]:
    return [
        (item.check, item.status.value, item.detail)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ]


def test_the_suite_has_its_rows_in_order() -> None:
    report = _check(_Good)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "ContextProvider"


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "ContextProviderCase" in fairlib.conformance.__all__
    assert fairlib.ContextProviderCase is ContextProviderCase
    assert fairlib.ContextProvider is ContextProvider
    assert "ContextProvider" in fairlib.__all__


@pytest.mark.parametrize(
    "make", [_Good, MinimalContextProvider], ids=["good", "minimal"]
)
def test_a_conforming_provider_passes_every_row(make: Any) -> None:
    assert _not_passed(_check(make)) == []


def test_a_provider_answering_media_passes_every_row() -> None:
    class _Media(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Sequence[Message]:
            image = MediaBlock(media_type="image/png", data=b"\x89PNG")
            return (Message("user", (TextBlock("A diagram:"), image)),)

    assert _not_passed(_check(_Media)) == []


def test_the_partner_answers_its_text_under_its_id_and_keeps_the_default_bind() -> None:
    partner = MinimalContextProvider("Project rules.", id="rules")
    assert partner.id == "rules"
    assert MinimalContextProvider().id == "minimal"
    assert type(partner).bind_event_bus is ContextProvider.bind_event_bus
    assert partner.bind_event_bus(AgentEventBus()) is None

    async def asked() -> Sequence[Message]:
        from fairlib.core.session_log import SessionLog

        return await partner.provide(TranscriptView(SessionLog(), TEXT), None)

    assert list(asyncio.run(asked())) == [Message.user("Project rules.")]


def test_make_must_return_a_context_provider() -> None:
    report = _check(lambda: object())
    assert all(item.status is CheckStatus.FAILED for item in report.findings)
    assert "an instance of object, not of ContextProvider" in report.findings[0].detail


def test_an_id_that_changes_between_reads_fails_the_id_row_only() -> None:
    class _Drifts(_Good):
        def __init__(self) -> None:
            self._reads = 0

        @property
        def id(self) -> str:
            self._reads += 1
            return f"drift-{self._reads}"

    assert _failed(_check(_Drifts)) == ["id_is_a_stable_name"]


@pytest.mark.parametrize("bad_id", ["", "  ", 7, None])
def test_an_id_that_is_not_a_name_fails_the_id_row(bad_id: object) -> None:
    """A run refuses an id that is no str or an empty one, and runs a blank one."""

    class _BadId(_Good):
        @property
        def id(self) -> str:
            return bad_id  # type: ignore[return-value]

    run = [] if bad_id == "  " else ["runs_with_partners"]
    assert _failed(_check(_BadId)) == ["id_is_a_stable_name", *run]


def test_a_sync_provide_fails_the_awaitable_row_and_the_run() -> None:
    class _Sync(_Good):
        def provide(self, view: TranscriptView, request: Optional[Message]) -> Any:  # type: ignore[override]
            return [Message.user("sync")]

    report = _check(_Sync)
    assert _failed(report) == ["provide_gives_an_awaitable", "runs_with_partners"]
    assert not report.ok


class _Note(Message):
    """A Message subclass, which the agent refuses as a contribution."""


_NOT_USER_MESSAGES = [
    "a plain string",
    7,
    None,
    [Message.assistant("an assistant turn")],
    [Message.system("a system turn")],
    [Message.tool_result("c1", "a tool result")],
    [Message("user", (ToolCallBlock("c1", "lookup", {}),))],
    ["text, not a Message"],
    {"text": "a mapping"},
    [_Note("user", (TextBlock("a note"),))],
]


@pytest.mark.parametrize(
    "answer",
    _NOT_USER_MESSAGES,
    ids=[
        "str",
        "int",
        "none",
        "assistant",
        "system",
        "tool",
        "tool-block",
        "str-item",
        "mapping",
        "message-subclass",
    ],
)
def test_an_answer_of_anything_but_user_messages_fails_the_shape_rows(
    answer: object,
) -> None:
    class _Odd(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Any:
            return answer

    assert _failed(_check(_Odd)) == [
        "provide_answers_user_messages",
        "provide_answers_without_a_request",
        "runs_with_partners",
    ]


def test_a_bad_answer_to_a_request_fails_the_user_messages_row_and_the_run() -> None:
    class _OddWithARequest(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Any:
            if request is None:
                return ()
            return [Message.assistant("an assistant turn")]

    assert _failed(_check(_OddWithARequest)) == [
        "provide_answers_user_messages",
        "runs_with_partners",
    ]


def test_a_raise_without_a_request_fails_the_no_request_row_only() -> None:
    class _NeedsARequest(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Sequence[Message]:
            if request is None:
                raise fairlib.ConfigurationError("no request to read")
            return await super().provide(view, request)

    assert _failed(_check(_NeedsARequest)) == ["provide_answers_without_a_request"]


def test_the_request_given_is_the_one_the_view_holds() -> None:
    seen: List[Optional[Message]] = []

    class _Records(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Sequence[Message]:
            seen.append(request)
            return await super().provide(view, request)

    _check(_Records)
    texts = {message.text for message in seen if message is not None}
    assert texts == {"the question", "Do the suite's task."}
    assert None in seen


def test_a_provider_that_answers_nothing_is_not_proven() -> None:
    class _Quiet(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Sequence[Message]:
            return []

    report = _check(_Quiet)
    assert _failed(report) == []
    assert _status(report, "provide_answers_user_messages") is CheckStatus.NOT_OBSERVED
    assert report.not_observed and not report.ok


def test_a_provider_that_writes_the_log_fails_the_reads_only_row_only() -> None:
    class _Writes(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Sequence[Message]:
            log = view._session_log
            note = Message.user("a note the provider kept")
            await log.append([Commit("user", note, taint=Taint.CLEAN)])
            return await super().provide(view, request)

    assert _failed(_check(_Writes)) == ["provide_reads_the_view_only"]


def test_a_bind_that_refuses_none_fails_the_bind_row_and_the_run() -> None:
    class _Refuses(_Good):
        def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
            if events is None:
                raise fairlib.ConfigurationError("no bus")

    assert _failed(_check(_Refuses)) == [
        "bind_event_bus_takes_a_bus_and_none",
        "runs_with_partners",
    ]


def test_a_bind_that_returns_a_value_fails_the_bind_row_only() -> None:
    class _Answers(_Good):
        def bind_event_bus(self, events: Optional[AgentEventBus]) -> Any:
            return "bound"

    assert _failed(_check(_Answers)) == ["bind_event_bus_takes_a_bus_and_none"]


def test_a_provide_that_blocks_the_loop_fails_the_cooperation_row_only() -> None:
    class _Blocks(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Sequence[Message]:
            time.sleep(0.3)
            return await super().provide(view, request)

    assert _failed(_check(_Blocks)) == ["provide_cooperates_with_the_loop"]


def test_a_provide_that_hangs_is_a_failed_finding_within_the_bound() -> None:
    class _Hangs(_Good):
        async def provide(
            self, view: TranscriptView, request: Optional[Message]
        ) -> Sequence[Message]:
            await asyncio.sleep(60)
            return ()

    started = time.monotonic()
    report = asyncio.run(
        check_conformance(ContextProviderCase(make=_Hangs, timeout_seconds=0.05))
    )
    assert time.monotonic() - started < 10
    assert _status(report, "provide_gives_an_awaitable") is CheckStatus.FAILED
    assert _status(report, "provide_answers_user_messages") is CheckStatus.FAILED


def test_the_same_provider_twice_from_make_fails_every_row() -> None:
    shared = _Good()
    report = _check(lambda: shared)
    assert all(item.status is CheckStatus.FAILED for item in report.findings)
