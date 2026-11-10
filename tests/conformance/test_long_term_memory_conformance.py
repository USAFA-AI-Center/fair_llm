# <NOT_REVIEWED>
# tests/conformance/test_long_term_memory_conformance.py
"""The long-term memory suite: each row passes a conforming memory and fails a broken one."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import Any, Callable, List, Mapping, Optional, Sequence

import pytest

import fairlib
import fairlib.conformance
from fairlib.conformance import (
    CheckStatus,
    ConformanceReport,
    LongTermMemoryCase,
    check_conformance,
)
from fairlib.conformance.partners import MinimalLongTermMemory
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.long_term_memory import AbstractLongTermMemory
from fairlib.core.message import Message

_ROWS = (
    "members_give_awaitables",
    "members_cooperate",
    "recall_gives_each_message_back_first_by_its_text",
    "recall_answers_user_messages",
    "top_k_is_a_ceiling",
    "nothing_to_recall_answers_nothing",
    "remember_refuses_non_scalar_metadata",
    "remember_refuses_a_message_with_no_text",
    "forget_removes_what_matches_and_counts_it",
    "forget_refuses_no_filter",
    "forget_refuses_a_filter_outside_the_vocabulary",
    "concurrent_remembers_lose_none",
    "bind_event_bus_takes_a_bus_and_none",
    "runs_with_partners",
)


def _check(make: Any) -> ConformanceReport:
    return asyncio.run(
        check_conformance(LongTermMemoryCase(make=make, timeout_seconds=5))
    )


def _failed(report: ConformanceReport) -> List[str]:
    return [item.check for item in report.failures]


def test_the_suite_has_its_rows_in_order_and_the_partner_passes_them() -> None:
    report = _check(MinimalLongTermMemory)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "AbstractLongTermMemory"
    assert report.ok, report.render()


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "LongTermMemoryCase" in fairlib.conformance.__all__
    assert fairlib.LongTermMemoryCase is LongTermMemoryCase
    assert fairlib.AbstractLongTermMemory is AbstractLongTermMemory
    assert "AbstractLongTermMemory" in fairlib.__all__


def _recalls(change: Callable[[Sequence[Message]], Any]) -> type:
    """The partner, its recall answer changed."""

    class _Changed(MinimalLongTermMemory):
        async def recall(self, query: str, top_k: int = 5) -> Any:
            return change(await super().recall(query, top_k))

    return _Changed


class _Sync(MinimalLongTermMemory):
    def forget(self, metadata_filter: Mapping[str, Any]) -> Any:  # type: ignore[override]
        return 0


class _Blocks(MinimalLongTermMemory):
    async def recall(self, query: str, top_k: int = 5) -> Sequence[Message]:
        time.sleep(0.3)
        return await super().recall(query, top_k)


class _NoCeiling(MinimalLongTermMemory):
    async def recall(self, query: str, top_k: int = 5) -> Sequence[Message]:
        return await super().recall(query, 99)


class _KeepsWithoutMetadata(MinimalLongTermMemory):
    async def remember(self, message: Message) -> None:
        try:
            await super().remember(message)
        except ConfigurationError:
            await super().remember(Message.user(message.text))


class _IgnoresEmptyText(MinimalLongTermMemory):
    async def remember(self, message: Message) -> None:
        if message.text:
            await super().remember(message)


class _ForgetAnswersAnyFilter(MinimalLongTermMemory):
    async def forget(self, metadata_filter: Mapping[str, Any]) -> int:
        try:
            return await super().forget(metadata_filter)
        except ConfigurationError:
            return 0


class _MiscountsForget(MinimalLongTermMemory):
    async def forget(self, metadata_filter: Mapping[str, Any]) -> int:
        return 1 + await super().forget(metadata_filter)


class _LosesWrites(MinimalLongTermMemory):
    """Drops a remember that starts while another is in flight."""

    def __init__(self) -> None:
        super().__init__()
        self._busy = False

    async def remember(self, message: Message) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            await asyncio.sleep(0)
            await super().remember(message)
        finally:
            self._busy = False


class _RefusesNone(MinimalLongTermMemory):
    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        if events is None:
            raise ConfigurationError("no bus")


# The rows whose forget calls go through the member a sync plant replaces.
_FORGET_ROWS = [
    "forget_removes_what_matches_and_counts_it",
    "forget_refuses_no_filter",
    "forget_refuses_a_filter_outside_the_vocabulary",
]
# The rows that read each remembered message back, whole, by its own text.
_READ_BACK_ROWS = [
    "recall_gives_each_message_back_first_by_its_text",
    "remember_refuses_non_scalar_metadata",
    "remember_refuses_a_message_with_no_text",
    *_FORGET_ROWS,
]

_PLANTS = {
    "sync-member": (_Sync, ["members_give_awaitables", *_FORGET_ROWS]),
    "blocks-the-loop": (_Blocks, ["members_cooperate"]),
    "oldest-first": (
        _recalls(lambda answer: list(reversed(answer))),
        [*_READ_BACK_ROWS, "concurrent_remembers_lose_none"],
    ),
    "drops-metadata": (
        _recalls(lambda answer: [Message.user(m.text) for m in answer]),
        _READ_BACK_ROWS,
    ),
    "assistant-role": (
        _recalls(
            lambda answer: [dataclasses.replace(m, role="assistant") for m in answer]
        ),
        ["recall_answers_user_messages"],
    ),
    "not-messages": (
        _recalls(lambda answer: [m.text for m in answer]),
        [
            *_READ_BACK_ROWS,
            "recall_answers_user_messages",
            "top_k_is_a_ceiling",
            "concurrent_remembers_lose_none",
            "runs_with_partners",
        ],
    ),
    "no-ceiling": (
        _NoCeiling,
        ["top_k_is_a_ceiling", "nothing_to_recall_answers_nothing"],
    ),
    "keeps-non-scalar-without-metadata": (
        _KeepsWithoutMetadata,
        ["remember_refuses_non_scalar_metadata"],
    ),
    "ignores-empty-text": (
        _IgnoresEmptyText,
        ["remember_refuses_a_message_with_no_text"],
    ),
    "forget-answers-any-filter": (
        _ForgetAnswersAnyFilter,
        ["forget_refuses_no_filter", "forget_refuses_a_filter_outside_the_vocabulary"],
    ),
    "miscounts-forget": (
        _MiscountsForget,
        ["forget_removes_what_matches_and_counts_it"],
    ),
    "loses-concurrent-writes": (_LosesWrites, ["concurrent_remembers_lose_none"]),
    "bind-refuses-none": (_RefusesNone, ["bind_event_bus_takes_a_bus_and_none"]),
}


@pytest.mark.parametrize("plant", sorted(_PLANTS))
def test_each_row_fails_on_its_planted_breach(plant: str) -> None:
    make, rows = _PLANTS[plant]
    assert _failed(_check(make)) == sorted(rows, key=_ROWS.index)


def test_every_row_has_a_breach_that_fails_it() -> None:
    assert {row for _, rows in _PLANTS.values() for row in rows} == set(_ROWS)


@pytest.mark.parametrize("make", [lambda: object(), lambda: _SHARED])
def test_a_make_that_gives_no_fresh_memory_fails_every_row(make: Any) -> None:
    report = _check(make)
    assert all(item.status is CheckStatus.FAILED for item in report.findings)


_SHARED = MinimalLongTermMemory()
