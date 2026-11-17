# tests/core/test_session_log_store.py
"""A SessionLog over a store: open, the store-bound append, fork and purge.

Each row runs on the partner and on both shipped stores, so a log reads a
store only through the contract.
"""

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable, List, Optional

import pytest

from fairlib.conformance.partners import MinimalSessionStore
from fairlib.core.errors import (
    ConfigurationError,
    InvalidAgentInputError,
    PositionConflict,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import MemorySummarizedEvent
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.message import Message
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import (
    Commit,
    Compaction,
    InputRequest,
    Pending,
    PendingCall,
    Range,
    RunState,
    Status,
)
from fairlib.core.sqlite_session_store import SqliteSessionStore
from fairlib.core.types import SessionStatus
from tests.core.log_view import TEXT, observation_of, step_of

Make = Callable[[Path], AbstractSessionStore]

_STORES = [
    pytest.param(lambda tmp_path: MinimalSessionStore(), id="minimal"),
    pytest.param(lambda tmp_path: FileSessionStore(tmp_path / "sessions"), id="file"),
    pytest.param(
        lambda tmp_path: SqliteSessionStore(tmp_path / "runs.db"), id="sqlite"
    ),
]


def _user(text: str) -> Commit:
    return Commit("user", Message.user(text))


def _step(text: str, *call_ids: str) -> Commit:
    return step_of(text, *call_ids)


def _observation(call_id: str) -> Commit:
    return observation_of(call_id)


def _paused(call_id: str) -> Pending:
    request = InputRequest(
        "May I?", tool_name="deploy", origin="authorizer", request_id=f"r-{call_id}"
    )
    return Pending(
        RunState(run_id="run-1"), (PendingCall(call_id, requests=(request,)),)
    )


def _texts(log: SessionLog) -> List[str]:
    return [message.text for message in TranscriptView(log, TEXT).messages]


def _positions(records: Any) -> List[int]:
    return [record.position for record in records]


async def _two_turns(log: SessionLog) -> int:
    """Two settled turns; returns the boundary between them."""
    await log.append([Status(SessionStatus.RUNNING), _user("a")])
    await log.append([_step("s", "c1"), _observation("c1")])
    await log.append([_step("one"), Status(SessionStatus.COMPLETED)])
    mark = log.position
    await log.append([Status(SessionStatus.RUNNING), _user("b")])
    await log.append([_step("two"), Status(SessionStatus.COMPLETED)])
    return mark


class TestOpen:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _STORES)
    async def test_a_fresh_id_opens_empty_at_position_zero(
        self, make: Make, tmp_path: Path
    ) -> None:
        log = await SessionLog.open(make(tmp_path), "job-7")
        assert log.session_id == "job-7"
        assert log.records == ()
        assert log.position == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _STORES)
    async def test_an_append_reaches_the_store_and_a_second_open_reads_it(
        self, make: Make, tmp_path: Path
    ) -> None:
        store = make(tmp_path)
        log = await SessionLog.open(store, "job-7")
        mark = await _two_turns(log)
        assert _positions(await store.read("job-7")) == list(range(10))

        again = await SessionLog.open(store, "job-7")
        assert again.records == log.records
        assert again.position == log.position == 10
        assert (
            TranscriptView(again, TEXT).messages == TranscriptView(log, TEXT).messages
        )
        assert again.last_request == log.last_request
        # The boundaries and the call ids are rebuilt from the records read.
        await again.rewind(mark)
        assert _texts(again) == ["a", "s", "result of c1", "one"]
        with pytest.raises(InvalidAgentInputError, match="boundary"):
            await again.rewind(1)
        with pytest.raises(InvalidAgentInputError, match="c1"):
            await again.append([_step("again", "c1")])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _STORES)
    async def test_a_stale_position_writes_nothing_in_process(
        self, make: Make, tmp_path: Path
    ) -> None:
        store = make(tmp_path)
        first = await SessionLog.open(store, "job-7")
        await first.append([_user("a")])
        second = await SessionLog.open(store, "job-7")
        await first.append([_step("one")])
        before = second.records
        with pytest.raises(PositionConflict) as caught:
            await second.append([_step("two")])
        assert (caught.value.expected, caught.value.actual) == (1, 2)
        assert second.records == before
        assert second.position == 1
        assert _texts(await SessionLog.open(store, "job-7")) == ["a", "one"]

    @pytest.mark.asyncio
    async def test_a_newer_format_version_surfaces_as_the_stores_refusal(
        self, tmp_path: Path
    ) -> None:
        store = FileSessionStore(tmp_path)
        log = await SessionLog.open(store, "job-7")
        await log.append([_user("a")])
        path = tmp_path / "job-7.json"
        documents = json.loads(path.read_text(encoding="utf-8"))
        documents[-1]["format_version"] = 2
        path.write_text(json.dumps(documents), encoding="utf-8")
        with pytest.raises(ConfigurationError, match="newer"):
            await SessionLog.open(store, "job-7")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("store", [None, object(), MinimalSessionStore])
    async def test_anything_but_a_store_is_refused(self, store: Any) -> None:
        with pytest.raises(ConfigurationError):
            await SessionLog.open(store, "job-7")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("session_id", ["", None, 7])
    async def test_an_id_that_is_not_text_is_refused(self, session_id: Any) -> None:
        with pytest.raises(ConfigurationError):
            await SessionLog.open(MinimalSessionStore(), session_id)

    @pytest.mark.asyncio
    async def test_a_read_that_answers_no_tuple_is_refused(self) -> None:
        class _ReadsNone(MinimalSessionStore):
            async def read(self, session_id: str, *, start: int = 0) -> Any:
                return None

        with pytest.raises(ConfigurationError, match="_ReadsNone.read"):
            await SessionLog.open(_ReadsNone(), "job-7")


class TestFork:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _STORES)
    async def test_a_fork_through_the_store_is_a_log_on_the_new_id(
        self, make: Make, tmp_path: Path
    ) -> None:
        store = make(tmp_path)
        log = await SessionLog.open(store, "job-7")
        mark = await _two_turns(log)
        source = log.records

        child = await log.fork("job-8", mark)

        assert isinstance(child, SessionLog)
        assert child.session_id == "job-8"
        assert child.position == mark
        assert _positions(child.records) == list(range(mark))
        assert all(record.session_id == "job-8" for record in child.records)
        assert _texts(child) == ["a", "s", "result of c1", "one"]
        assert log.records == source
        assert (await SessionLog.open(store, "job-8")).records == child.records
        await child.append([_user("c")])
        assert _positions(await store.read("job-8")) == list(range(mark + 1))
        assert _positions(await store.read("job-7")) == list(range(10))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _STORES)
    async def test_a_fork_takes_only_a_position_one_past_a_held_append_end(
        self, make: Make, tmp_path: Path
    ) -> None:
        store = make(tmp_path)
        log = await SessionLog.open(store, "job-7")
        await _two_turns(log)
        for position in (0, 1, 3, 11, 99):
            with pytest.raises(InvalidAgentInputError):
                await log.fork("job-8", position)
        with pytest.raises(ConfigurationError):
            await log.fork("job-8", "6")  # pyright: ignore[reportArgumentType]
        with pytest.raises(ConfigurationError):
            await log.fork("", 6)
        assert not await store.exists("job-8")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _STORES)
    async def test_a_fork_to_an_id_the_store_holds_is_refused(
        self, make: Make, tmp_path: Path
    ) -> None:
        store = make(tmp_path)
        log = await SessionLog.open(store, "job-7")
        await log.append([_user("a")])
        other = await SessionLog.open(store, "job-8")
        await other.append([_user("other")])
        with pytest.raises(ConfigurationError):
            await log.fork("job-8", 1)
        assert _texts(await SessionLog.open(store, "job-8")) == ["other"]

    @pytest.mark.asyncio
    async def test_a_fork_past_a_pending_copies_the_pause(self) -> None:
        store = MinimalSessionStore()
        log = await SessionLog.open(store, "job-7")
        await log.append([_user("a")])
        await log.append([_step("s", "c1"), _paused("c1")])
        child = await log.fork("job-8", log.position)
        assert child.turn.unfinished
        assert child.pending == log.pending
        assert [call.state for call in child.turn.calls] == ["paused"]

    @pytest.mark.asyncio
    async def test_a_fork_in_memory_copies_the_prefix(self) -> None:
        log = SessionLog()
        mark = await _two_turns(log)
        child = await log.fork("job-8", mark)
        assert child.session_id == "job-8"
        assert child.position == mark
        assert _texts(child) == ["a", "s", "result of c1", "one"]
        await child.append([_user("c")])
        assert len(log.records) == 10
        with pytest.raises(InvalidAgentInputError):
            await log.fork("job-9", 1)


class _RefusesDrops(MinimalSessionStore):
    """Every drop is refused, typed, with nothing dropped."""

    async def drop(self, session_id: str, positions: Any) -> None:
        raise ConfigurationError(f"{session_id!r} keeps every record.")


class TestPurge:
    @pytest.mark.asyncio
    async def test_a_drop_the_store_refuses_leaves_the_log_as_it_stood(self) -> None:
        store = _RefusesDrops()
        log = await SessionLog.open(store, "job-7")
        mark = await _two_turns(log)
        await log.append([Range(0, mark, "trim")])
        records, position, view = (
            log.records,
            log.position,
            TranscriptView(log, TEXT).messages,
        )

        with pytest.raises(ConfigurationError):
            await log.purge()

        assert log.records == records
        assert log.position == position
        assert TranscriptView(log, TEXT).messages == view
        assert _positions(await store.read("job-7")) == _positions(records)
        await log.append([_user("c")])
        assert _positions(await store.read("job-7")) == [*_positions(records), position]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _STORES)
    async def test_a_purge_drops_through_the_store(
        self, make: Make, tmp_path: Path
    ) -> None:
        store = make(tmp_path)
        log = await SessionLog.open(store, "job-7")
        mark = await _two_turns(log)
        await log.append([Range(0, mark, "trim")])
        view = TranscriptView(log, TEXT).messages

        await log.purge()

        # The Status records in scope stay, as the fold of last_request reads them.
        assert _positions(log.records) == [0, 5, 6, 7, 8, 9, 10]
        assert _positions(await store.read("job-7")) == [0, 5, 6, 7, 8, 9, 10]
        assert TranscriptView(log, TEXT).messages == view
        again = await SessionLog.open(store, "job-7")
        assert again.records == log.records
        assert again.position == log.position == 11
        await again.append([_user("c")])
        assert _positions(await store.read("job-7")) == [0, 5, 6, 7, 8, 9, 10, 11]


class _HeldStore(MinimalSessionStore):
    """A store whose writes wait for release while hold is set.

    Each held write runs in a task of its own, as a write in a thread does, so
    a cancel of the caller does not stop it. With refuse set, the write is
    refused, typed, with nothing written.
    """

    def __init__(self) -> None:
        super().__init__()
        self.hold = False
        self.refuse = False
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def _wait_then(self, write: Callable[[], Awaitable[None]]) -> None:
        if not self.hold:
            await write()
            return

        async def finish() -> None:
            self.entered.set()
            await self.release.wait()
            if self.refuse:
                raise ConfigurationError("The store refuses this write.")
            await write()

        await asyncio.shield(asyncio.ensure_future(finish()))

    async def append(
        self, session_id: str, records: Any, *, expected_position: int
    ) -> None:
        parent = super().append
        await self._wait_then(
            lambda: parent(session_id, records, expected_position=expected_position)
        )

    async def drop(self, session_id: str, positions: Any) -> None:
        parent = super().drop
        await self._wait_then(lambda: parent(session_id, positions))


class _DropFirst(Compactor):
    """Trims the oldest group."""

    @property
    def id(self) -> str:
        return "drop-first"

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        return Compaction(0, 1, cause="trim") if view.groups else None


async def _cancel_while_held(store: _HeldStore, write: Awaitable[Any]) -> None:
    """Start write, cancel it twice while the store holds it, then release the store."""
    caller = asyncio.ensure_future(write)
    await asyncio.wait_for(store.entered.wait(), 5)
    caller.cancel()
    for _ in range(3):
        await asyncio.sleep(0)
    caller.cancel()
    store.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(caller, 5)
    assert caller.cancelled()


class TestACancelDuringAStoreWrite:
    @pytest.mark.asyncio
    async def test_an_append_the_store_finishes_reaches_the_log_and_the_bus(
        self,
    ) -> None:
        store = _HeldStore()
        log = await SessionLog.open(store, "job-7")
        bus = AgentEventBus()
        seen: List[Any] = []
        bus.subscribe_all(seen.append)
        log.bind_event_bus(bus)
        await log.append([_user("a")])
        store.hold = True

        await _cancel_while_held(
            store, log.append([_step("s", "c1"), _observation("c1")])
        )

        assert log.position == 3
        assert log.records == await store.read("job-7")
        assert seen == list(log.records)
        store.hold = False
        await log.append([_user("b")])
        assert _positions(await store.read("job-7")) == [0, 1, 2, 3]

    @pytest.mark.asyncio
    async def test_an_append_the_store_refuses_leaves_the_log_as_it_stood(
        self,
    ) -> None:
        store = _HeldStore()
        log = await SessionLog.open(store, "job-7")
        bus = AgentEventBus()
        seen: List[Any] = []
        bus.subscribe_all(seen.append)
        log.bind_event_bus(bus)
        await log.append([_user("a")])
        before = log.records
        store.hold = True
        store.refuse = True

        await _cancel_while_held(
            store, log.append([_step("s", "c1"), _observation("c1")])
        )

        assert log.records == before
        assert log.position == 1
        assert seen == list(before)
        assert await store.read("job-7") == before

    @pytest.mark.asyncio
    async def test_a_compaction_the_store_finishes_is_published_with_its_event(
        self,
    ) -> None:
        store = _HeldStore()
        log = await SessionLog.open(store, "job-7")
        bus = AgentEventBus()
        seen: List[Any] = []
        bus.subscribe_all(seen.append)
        log.bind_event_bus(bus)
        await _two_turns(log)
        store.hold = True

        await _cancel_while_held(
            store, log.compact(_DropFirst(), TranscriptView(log, TEXT))
        )

        assert isinstance(log.records[-1], Range)
        assert log.records == await store.read("job-7")
        assert seen[-2] is log.records[-1]
        assert isinstance(seen[-1], MemorySummarizedEvent)
        assert seen[-1].compactor_id == "drop-first"

    @pytest.mark.asyncio
    async def test_a_compaction_the_store_refuses_records_and_publishes_nothing(
        self,
    ) -> None:
        store = _HeldStore()
        log = await SessionLog.open(store, "job-7")
        bus = AgentEventBus()
        seen: List[Any] = []
        bus.subscribe_all(seen.append)
        log.bind_event_bus(bus)
        await _two_turns(log)
        before, published = log.records, len(seen)
        store.hold = True
        store.refuse = True

        await _cancel_while_held(
            store, log.compact(_DropFirst(), TranscriptView(log, TEXT))
        )

        assert log.records == before
        assert await store.read("job-7") == before
        assert len(seen) == published

    @pytest.mark.asyncio
    async def test_a_drop_the_store_finishes_reaches_the_log(self) -> None:
        store = _HeldStore()
        log = await SessionLog.open(store, "job-7")
        mark = await _two_turns(log)
        await log.append([Range(0, mark, "trim")])
        view = TranscriptView(log, TEXT).messages
        store.hold = True

        await _cancel_while_held(store, log.purge())

        assert _positions(log.records) == [0, 5, 6, 7, 8, 9, 10]
        assert log.records == await store.read("job-7")
        assert TranscriptView(log, TEXT).messages == view

    @pytest.mark.asyncio
    async def test_a_drop_the_store_refuses_leaves_the_log_as_it_stood(
        self,
    ) -> None:
        store = _HeldStore()
        log = await SessionLog.open(store, "job-7")
        mark = await _two_turns(log)
        await log.append([Range(0, mark, "trim")])
        before = log.records
        store.hold = True
        store.refuse = True

        await _cancel_while_held(store, log.purge())

        assert log.records == before
        assert await store.read("job-7") == before
