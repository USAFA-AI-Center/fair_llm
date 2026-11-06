# <NOT_REVIEWED>
"""The compactor suite: each row passes a conforming compactor and fails a broken one."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Any, List, Optional, Sequence

import pytest

import fairlib
import fairlib.conformance
from fairlib.conformance import (
    CheckStatus,
    CompactorCase,
    ConformanceReport,
    check_conformance,
)
from fairlib.conformance.partners import MinimalCompactor, ScriptedAdapter
from fairlib.core import session_log as session_log_module
from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import CompactionFailedEvent, MemorySummarizedEvent
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.session_log import TranscriptView, ViewGroup
from fairlib.core.session_records import Compaction, Range
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelNeeds,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
from tests.fake_adapter import FakeAdapter

_ROWS = (
    "id_is_a_stable_name",
    "compact_gives_an_awaitable",
    "compact_answers_a_compaction_or_none",
    "never_covers_an_unfinished_step",
    "keeps_the_request_and_pins",
    "leaves_no_orphan_observation",
    "a_left_out_item_before_the_change",
    "the_change_keeps_the_taint_it_replaced",
    "bind_event_bus_takes_a_bus_and_none",
    "compact_cooperates_with_the_loop",
)


def _droppable(group: ViewGroup) -> bool:
    return not (group.request or group.pinned)


class _Good(Compactor):
    """Drops the oldest group that is neither the request nor pinned; a test breaks one duty."""

    @property
    def id(self) -> str:
        return "good"

    def _index(self, groups: Sequence[ViewGroup]) -> Optional[int]:
        for index, group in enumerate(groups[:-1]):
            if _droppable(group):
                return index
        return None

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        index = self._index(view.groups)
        if index is None:
            return None
        return Compaction(index, index + 1, cause="trim")


def _check(make: Any, **kwargs: Any) -> ConformanceReport:
    return asyncio.run(
        check_conformance(CompactorCase(make=make, timeout_seconds=5, **kwargs))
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


def _summarizing() -> SummarizingCompactor:
    return SummarizingCompactor(
        ChatModel(FakeAdapter(["the earlier turns, summarized"])),
        max_history_length=4,
        messages_to_keep_at_end=2,
    )


def test_the_suite_has_its_rows_in_order() -> None:
    report = _check(_Good)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "Compactor"


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "CompactorCase" in fairlib.conformance.__all__
    assert fairlib.CompactorCase is CompactorCase


@pytest.mark.parametrize(
    "make",
    [
        _Good,
        MinimalCompactor,
        lambda: WindowCompactor(max_size=4),
        _summarizing,
    ],
    ids=["good", "minimal", "window", "summarizing"],
)
def test_a_conforming_compactor_passes_every_row(make: Any) -> None:
    assert _not_passed(_check(make)) == []


def test_the_partner_drops_the_oldest_droppable_group_and_keeps_the_default_bind() -> (
    None
):
    partner = MinimalCompactor()
    assert partner.id == "minimal"
    assert type(partner).bind_event_bus is Compactor.bind_event_bus
    assert partner.bind_event_bus(AgentEventBus()) is None


def test_make_must_return_a_compactor() -> None:
    report = _check(lambda: object())
    assert all(item.status is CheckStatus.FAILED for item in report.findings)
    assert "an instance of object, not of Compactor" in report.findings[0].detail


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
    class _BadId(_Good):
        @property
        def id(self) -> str:
            return bad_id  # type: ignore[return-value]

    assert _failed(_check(_BadId)) == ["id_is_a_stable_name"]


def test_a_sync_compact_fails_the_awaitable_row_only() -> None:
    class _Sync(_Good):
        def compact(self, view: TranscriptView) -> Any:  # type: ignore[override]
            return None

    report = _check(_Sync)
    assert _failed(report) == ["compact_gives_an_awaitable"]
    assert not report.ok


@pytest.mark.parametrize(
    "answer",
    ["a summary", Compaction(0, 99)],
    ids=["not-a-compaction", "past-the-view"],
)
def test_an_answer_that_is_no_compaction_of_the_view_fails_the_shape_row_only(
    answer: object,
) -> None:
    class _Odd(_Good):
        async def compact(self, view: TranscriptView) -> Any:
            return answer

    assert _failed(_check(_Odd)) == ["compact_answers_a_compaction_or_none"]


def test_covering_the_newest_group_fails_the_unfinished_step_row_only() -> None:
    class _Newest(_Good):
        def _index(self, groups: Sequence[ViewGroup]) -> Optional[int]:
            for index in range(len(groups) - 1, -1, -1):
                if _droppable(groups[index]):
                    return index
            return None

    assert _failed(_check(_Newest)) == ["never_covers_an_unfinished_step"]


class _KeepRecent(_Good):
    """Spans every group but the newest and carries nothing, so the log keeps the rest."""

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        stop = len(view.groups) - 1
        return Compaction(0, stop, cause="trim") if stop > 0 else None


def test_spanning_the_request_and_pins_without_carrying_them_passes_every_row() -> None:
    assert _not_passed(_check(_KeepRecent)) == []


def test_spanning_the_request_alone_passes_every_row() -> None:
    class _SpansTheRequest(_Good):
        def _index(self, groups: Sequence[ViewGroup]) -> Optional[int]:
            for index, group in enumerate(groups[:-1]):
                if not group.pinned:
                    return index
            return None

    assert _failed(_check(_SpansTheRequest)) == []


def test_spanning_a_pin_alone_passes_every_row() -> None:
    class _SpansAPin(_Good):
        def _index(self, groups: Sequence[ViewGroup]) -> Optional[int]:
            for index, group in enumerate(groups[:-1]):
                if not group.request:
                    return index
            return None

    assert _failed(_check(_SpansAPin)) == []


def test_a_log_that_drops_the_request_and_pins_fails_their_row_only(
    monkeypatch,
) -> None:
    """The log keeps them, so the row is proven against a log made to drop them."""
    monkeypatch.setattr(session_log_module, "_kept", lambda groups, compaction: [])
    assert _failed(_check(_KeepRecent)) == ["keeps_the_request_and_pins"]


def test_keeping_an_observation_whose_call_it_drops_fails_the_orphan_row_only() -> None:
    class _Orphans(_Good):
        async def compact(self, view: TranscriptView) -> Optional[Compaction]:
            for index, group in enumerate(view.groups[:-1]):
                if _droppable(group) and len(group.messages) > 1:
                    return Compaction(index, index + 1, group.messages[1:])
            return None

    assert _failed(_check(_Orphans)) == ["leaves_no_orphan_observation"]


def test_putting_back_a_left_out_item_fails_the_left_out_row_only() -> None:
    class _PutsBack(_Good):
        async def compact(self, view: TranscriptView) -> Optional[Compaction]:
            read = {id(message) for message in view.messages}
            lost = tuple(
                message
                for record in view.records
                if isinstance(record, Range)
                for message in record.messages
                if id(message) not in read
            )
            answer = await super().compact(view)
            if not lost or answer is None:
                return answer
            return Compaction(answer.start, answer.stop, lost)

    assert _failed(_check(_PutsBack)) == ["a_left_out_item_before_the_change"]


def test_a_log_that_lowers_the_taint_fails_the_taint_row_only(monkeypatch) -> None:
    """The log sets a Range's taint, so the row is proven against a log made to lower it."""
    rewrite = session_log_module._rewrite

    def lowering(*args: Any, **kwargs: Any) -> Optional[Range]:
        entry = rewrite(*args, **kwargs)
        return None if entry is None else replace(entry, taint=fairlib.Taint.CLEAN)

    monkeypatch.setattr(session_log_module, "_rewrite", lowering)
    assert _failed(_check(_Good)) == ["the_change_keeps_the_taint_it_replaced"]


def test_a_bind_that_refuses_none_fails_the_bind_row_only() -> None:
    class _Refuses(_Good):
        def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
            if events is None:
                raise fairlib.ConfigurationError("no bus")

    assert _failed(_check(_Refuses)) == ["bind_event_bus_takes_a_bus_and_none"]


def test_a_compact_that_blocks_the_loop_fails_the_cooperation_row_only() -> None:
    class _Blocks(_Good):
        async def compact(self, view: TranscriptView) -> Optional[Compaction]:
            time.sleep(0.3)
            return await super().compact(view)

    assert _failed(_check(_Blocks)) == ["compact_cooperates_with_the_loop"]


def test_a_compactor_that_never_compacts_is_not_proven() -> None:
    class _Never(_Good):
        async def compact(self, view: TranscriptView) -> Optional[Compaction]:
            return None

    report = _check(_Never)
    assert _failed(report) == []
    assert report.not_observed and not report.ok


def test_a_compact_that_hangs_is_a_failed_finding_within_the_bound() -> None:
    class _Hangs(_Good):
        async def compact(self, view: TranscriptView) -> Optional[Compaction]:
            await asyncio.sleep(60)
            return None

    started = time.monotonic()
    report = asyncio.run(
        check_conformance(CompactorCase(make=_Hangs, timeout_seconds=0.05))
    )
    assert time.monotonic() - started < 10
    assert _status(report, "compact_gives_an_awaitable") is CheckStatus.FAILED


def test_the_same_compactor_twice_from_make_fails_every_row() -> None:
    shared = _Good()
    report = _check(lambda: shared)
    assert all(item.status is CheckStatus.FAILED for item in report.findings)


class _EchoTool(AbstractTool):
    name = "echo"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"echo {tool_input.input}")


class _Calls(AbstractPlanner):
    """Calls echo a fixed number of times, then answers."""

    model_needs = ModelNeeds()

    def __init__(self, calls: int) -> None:
        self._left = calls

    async def aplan(self, messages, request, *, step, generation_options) -> Any:
        if self._left == 0:
            return FinalAnswer("done")
        self._left -= 1
        return ToolCallBatch(
            Thought(f"call {self._left}"),
            (Action("echo", {"input": f"{self._left}"}),),
        )

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return Message.assistant(step.thought.text)

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


@pytest.mark.parametrize(
    "make",
    [MinimalCompactor, lambda: WindowCompactor(max_size=4), _summarizing],
    ids=["minimal", "window", "summarizing"],
)
def test_the_last_row_a_simple_agent_runs_with_the_compactor(make: Any) -> None:
    """A real SimpleAgent asks the compactor once per step and the log records its changes."""
    compactor = make()
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    agent = SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        _Calls(6),
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        compactor=compactor,
    )
    recorded: List[MemorySummarizedEvent] = []
    refused: List[CompactionFailedEvent] = []
    agent.events.subscribe(MemorySummarizedEvent, recorded.append)
    agent.events.subscribe(CompactionFailedEvent, refused.append)

    async def run() -> str:
        await agent.session_log.append(
            [fairlib.Commit("user", Message.user("an earlier question"))]
        )
        return await asyncio.wait_for(agent.arun("the question"), 20)

    assert asyncio.run(run()) == "done"
    assert refused == []
    named = [event.compactor_id for event in recorded]
    assert named and set(named) == {compactor.id}
    texts = [message.text for message in agent.transcript.messages]
    assert "the question" in texts and texts[-1] == "done"
