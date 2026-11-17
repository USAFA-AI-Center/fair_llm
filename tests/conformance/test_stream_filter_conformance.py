# tests/conformance/test_stream_filter_conformance.py
"""The stream filter suite: each row passes a conforming filter and fails a broken one."""

from __future__ import annotations

import asyncio
import gc
import time
import warnings
from typing import Any, ClassVar, Dict, List

import pytest

import fairlib
import fairlib.conformance
from fairlib import ReplyFormat
from fairlib.conformance import (
    CheckStatus,
    ConformanceReport,
    StreamFilterCase,
    check_conformance,
)
from fairlib.conformance.partners import (
    MinimalStreamFilter,
    MinimalTool,
    ScriptedAdapter,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.message import Action, FinalAnswer, Thought, ToolCallBatch
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.streaming import (
    JsonFinalAnswerStreamFilter,
    KVFinalAnswerStreamFilter,
)

_ROWS = (
    "feed_and_finish_give_text",
    "an_empty_delta_gives_nothing",
    "every_split_joins_to_the_answer",
    "spent_after_finish",
    "instances_share_nothing",
    "runs_with_partners",
)

_ANSWER_REPLY = "ANSWER\nforty-two, give or take"
_ANSWER = "forty-two, give or take"
_CALL_REPLY = 'CALL\n{"tool": "minimal_echo", "input": {"input": "hi"}}'


def _check(make: Any, reply: str = _ANSWER_REPLY, answer: str = _ANSWER, **kw: Any):
    return asyncio.run(
        check_conformance(
            StreamFilterCase(
                make=make, reply=reply, answer=answer, timeout_seconds=5, **kw
            )
        )
    )


def _failed(report: ConformanceReport) -> List[str]:
    return [item.check for item in report.failures]


def _not_passed(report: ConformanceReport) -> List[tuple]:
    return [
        (item.check, item.status.value, item.detail)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ]


def _detail(report: ConformanceReport, row: str) -> str:
    return next(item.detail for item in report.findings if item.check == row)


def _react(reply_format: ReplyFormat) -> ReActPlanner:
    registry = ToolRegistry()
    registry.register_tool(MinimalTool())
    return ReActPlanner(
        ChatModel(ScriptedAdapter([])), registry, reply_format=reply_format
    )


def _batch() -> ToolCallBatch:
    return ToolCallBatch(
        Thought("echo it"),
        (Action("minimal_echo", {"input": "hi"}, call_id="c1"),),
    )


def test_the_suite_has_its_rows_in_order() -> None:
    report = _check(MinimalStreamFilter)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "AbstractStreamFilter"
    assert report.subject == "MinimalStreamFilter"


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "StreamFilterCase" in fairlib.conformance.__all__
    assert fairlib.StreamFilterCase is StreamFilterCase
    assert "StreamFilterCase" in fairlib.__all__


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        (_ANSWER_REPLY, _ANSWER),
        (_CALL_REPLY, ""),
        ("ANSWER", ""),
        ("ANSWER\n", ""),
        ("ANSWER\nline one\nline two\n", "line one\nline two\n"),
        ("not a header at all", ""),
        ("", ""),
    ],
    ids=["answer", "call", "header-only", "header-newline", "lines", "other", "empty"],
)
def test_the_minimal_partner_passes_every_row(reply: str, answer: str) -> None:
    assert _not_passed(_check(MinimalStreamFilter, reply, answer)) == []


@pytest.mark.parametrize(
    ("reply_format", "make"),
    [
        (ReplyFormat.KEY_VALUE, KVFinalAnswerStreamFilter),
        (ReplyFormat.JSON_ACTION, JsonFinalAnswerStreamFilter),
    ],
    ids=["key-value", "json"],
)
def test_the_shipped_filters_pass_on_replies_their_planner_writes(
    reply_format: ReplyFormat, make: Any
) -> None:
    planner = _react(reply_format)
    answer = planner.render_step(FinalAnswer("forty-two, give or take"))
    call = planner.render_step(_batch())
    assert _not_passed(_check(make, answer.text, "forty-two, give or take")) == []
    assert _not_passed(_check(make, call.text, "")) == []


@pytest.mark.parametrize("field", ["reply", "answer"])
@pytest.mark.parametrize("value", [None, 7, b"bytes"])
def test_the_case_refuses_a_reply_or_answer_that_is_not_text(
    field: str, value: object
) -> None:
    given: Dict[str, Any] = {"reply": _ANSWER_REPLY, "answer": _ANSWER, field: value}
    with pytest.raises(ConfigurationError, match=f"StreamFilterCase.{field}"):
        StreamFilterCase(make=MinimalStreamFilter, **given)


def test_make_must_return_a_stream_filter() -> None:
    report = _check(lambda: object())
    assert all(item.status is CheckStatus.FAILED for item in report.findings)
    assert (
        "an instance of object, not of AbstractStreamFilter"
        in report.findings[0].detail
    )


def test_make_must_return_a_fresh_filter_each_time() -> None:
    one = MinimalStreamFilter()
    report = _check(lambda: one)
    assert _failed(report) == list(_ROWS)
    assert "same object twice" in report.findings[0].detail


class _FinishGivesNone(MinimalStreamFilter):
    def finish(self) -> str:
        super().finish()
        return None  # pyright: ignore[reportReturnType]


class _AsyncFeed(AbstractStreamFilter):
    """Its feed is a coroutine function, where the contract's feed is synchronous."""

    async def feed(self, delta: str) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        return delta

    def finish(self) -> str:
        return ""


@pytest.mark.parametrize("make", [_FinishGivesNone, _AsyncFeed], ids=["none", "async"])
def test_a_member_that_gives_no_text_fails_the_text_row(make: Any) -> None:
    report = _check(make)
    assert "feed_and_finish_give_text" in _failed(report)
    assert "not a str" in _detail(report, "feed_and_finish_give_text")


def test_a_refused_coroutine_feed_is_closed_never_left_unawaited() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _check(_AsyncFeed)
        gc.collect()
    assert not [w for w in caught if "never awaited" in str(w.message)]


class _ForgetsOnEmpty(MinimalStreamFilter):
    """An empty delta drops the header it was holding."""

    def feed(self, delta: str) -> str:
        if not delta:
            self._head = ""
        return super().feed(delta)


class _EmptyGivesANewline(MinimalStreamFilter):
    def feed(self, delta: str) -> str:
        return "\n" if not delta else super().feed(delta)


@pytest.mark.parametrize(
    "make", [_ForgetsOnEmpty, _EmptyGivesANewline], ids=["forgets", "newline"]
)
def test_an_empty_delta_that_changes_the_stream_fails_its_row_only(make: Any) -> None:
    assert _failed(_check(make)) == ["an_empty_delta_gives_nothing"]


class _HeaderInOneDelta(AbstractStreamFilter):
    """Reads the header only when it arrives whole in the first delta."""

    def __init__(self) -> None:
        self._passing = None
        self._spent = False

    def feed(self, delta: str) -> str:
        if self._spent:
            raise ConfigurationError("spent")
        if self._passing is None:
            head, _, rest = delta.partition("\n")
            self._passing = head.strip() == "ANSWER"
            return rest if self._passing else ""
        return delta if self._passing else ""

    def finish(self) -> str:
        if self._spent:
            raise ConfigurationError("spent")
        self._spent = True
        return ""


def test_a_filter_that_reads_only_a_whole_header_fails_the_split_row() -> None:
    report = _check(_HeaderInOneDelta)
    assert "every_split_joins_to_the_answer" in _failed(report)
    assert "feed_and_finish_give_text" not in _failed(report)
    assert "one character at a time" in _detail(
        report, "every_split_joins_to_the_answer"
    )


class _LosesText(MinimalStreamFilter):
    """Drops the last character of every output longer than one."""

    def feed(self, delta: str) -> str:
        text = super().feed(delta)
        return text[:-1] if len(text) > 1 else text


def test_a_filter_that_loses_text_fails_the_split_row() -> None:
    assert "every_split_joins_to_the_answer" in _failed(_check(_LosesText))


class _NeverSpent(MinimalStreamFilter):
    def finish(self) -> str:
        return ""


class _SpentWith(MinimalStreamFilter):
    failure: ClassVar[BaseException] = ValueError("spent")

    def finish(self) -> str:
        if self._spent:
            raise self.failure
        return super().finish()

    def feed(self, delta: str) -> str:
        if self._spent:
            raise self.failure
        return super().feed(delta)


class _SpentWithAValueError(_SpentWith):
    failure = ValueError("spent")


class _SpentWithAnotherFairlibError(_SpentWith):
    failure = FairlibError("spent")


class _SpentFeedOnly(MinimalStreamFilter):
    """Refuses a feed after finish, but answers a second finish."""

    def finish(self) -> str:
        if self._spent:
            return ""
        return super().finish()


class _SpentOnlyWhenFed(MinimalStreamFilter):
    """Refuses after finish only when it was fed before it."""

    _fed = False

    def feed(self, delta: str) -> str:
        self._fed = True
        return super().feed(delta)

    def finish(self) -> str:
        text = super().finish()
        self._spent = self._fed
        return text


@pytest.mark.parametrize(
    ("make", "words"),
    [
        (_NeverSpent, "returned instead of refusing"),
        (_SpentWithAValueError, "not a FairlibError"),
        (_SpentWithAnotherFairlibError, "not a ConfigurationError"),
        (_SpentFeedOnly, "a second finish"),
        (_SpentOnlyWhenFed, "a feed after a finish with nothing fed"),
    ],
    ids=["never", "value-error", "fairlib-error", "feed-only", "only-when-fed"],
)
def test_a_filter_that_is_not_spent_after_finish_fails_its_row_only(
    make: Any, words: str
) -> None:
    report = _check(make)
    assert _failed(report) == ["spent_after_finish"]
    assert words in _detail(report, "spent_after_finish")


class _Shared(AbstractStreamFilter):
    """Keeps its state on the class, so two instances read one stream."""

    state: ClassVar[Dict[str, Any]] = {}

    def __init__(self) -> None:
        _Shared.state.update(head="", passing=None, spent=False)

    def feed(self, delta: str) -> str:
        state = _Shared.state
        if state["spent"]:
            raise ConfigurationError("spent")
        if state["passing"] is None:
            state["head"] += delta
            head, newline, rest = state["head"].partition("\n")
            if not newline:
                return ""
            state["passing"] = head.strip() == "ANSWER"
            delta = rest
        return delta if state["passing"] else ""

    def finish(self) -> str:
        if _Shared.state["spent"]:
            raise ConfigurationError("spent")
        _Shared.state["spent"] = True
        return ""


def test_filters_that_share_state_fail_the_instances_row_only() -> None:
    assert _failed(_check(_Shared)) == ["instances_share_nothing"]


class _Hangs(MinimalStreamFilter):
    def feed(self, delta: str) -> str:
        time.sleep(0.2)
        return super().feed(delta)


def test_a_filter_that_overruns_the_bound_fails_with_a_timeout() -> None:
    report = asyncio.run(
        check_conformance(
            StreamFilterCase(
                make=_Hangs, reply="ANSWER\nx", answer="x", timeout_seconds=0.05
            )
        )
    )
    assert "feed_and_finish_give_text" in _failed(report)
    assert "timeout" in _detail(report, "feed_and_finish_give_text")


def test_the_minimal_partner_holds_the_header_and_passes_the_rest() -> None:
    piece = MinimalStreamFilter()
    assert piece.feed("ANS") == ""
    assert piece.feed("WER\nfor") == "for"
    assert piece.feed("ty") == "ty"
    assert piece.finish() == ""
    with pytest.raises(ConfigurationError, match="finished"):
        piece.feed("x")
    with pytest.raises(ConfigurationError, match="finished"):
        piece.finish()
