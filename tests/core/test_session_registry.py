# tests/core/test_session_registry.py
"""SessionRegistry reads and marks the sessions a store holds."""

from pathlib import Path
from typing import Any, Sequence

import pytest

from fairlib.conformance.partners import MinimalSessionStore, ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message, observation_text
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import (
    Commit,
    InputRequest,
    Pending,
    PendingCall,
    RunState,
    Status,
)
from fairlib.core.session_registry import SessionRegistry
from fairlib.core.types import ModelNeeds, SessionStatus
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.core.log_view import observation_of, step_of


def _user(text: str) -> Commit:
    return Commit("user", Message.user(text))


def _step(text: str, *call_ids: str) -> Commit:
    return step_of(text, *call_ids)


def _observation(call_id: str) -> Commit:
    return observation_of(call_id)


def _paused(call_id: str) -> Pending:
    request = InputRequest(
        "May I?", tool_name="deploy", origin="authorizer", request_id="r1"
    )
    return Pending(
        RunState(run_id="run-1"), (PendingCall(call_id, requests=(request,)),)
    )


async def _written(store: Any, session_id: str, *appends: Sequence[Any]) -> SessionLog:
    """A log over store under session_id, with each sequence appended as one write."""
    log = await SessionLog.open(store, session_id)
    for records in appends:
        await log.append(list(records))
    return log


async def _filled(store: Any) -> SessionRegistry:
    """Four sessions: two running with no pause, one paused, one completed."""
    await _written(store, "b", [Status(SessionStatus.RUNNING), _user("a")])
    await _written(
        store,
        "a",
        [Status(SessionStatus.RUNNING), _user("a")],
        [_step("s", "c1"), _observation("c1")],
    )
    await _written(
        store,
        "d",
        [Status(SessionStatus.RUNNING), _user("a")],
        [_step("s", "c1"), _paused("c1")],
    )
    await _written(
        store,
        "c",
        [Status(SessionStatus.RUNNING), _user("a")],
        [_step("done"), Status(SessionStatus.COMPLETED)],
    )
    return SessionRegistry(store)


class TestConstruction:
    @pytest.mark.parametrize("store", [object(), SessionLog(), None])
    def test_anything_but_a_session_store_is_refused(self, store: Any) -> None:
        with pytest.raises(ConfigurationError, match="AbstractSessionStore"):
            SessionRegistry(store)


class TestStatus:
    @pytest.mark.asyncio
    async def test_a_session_the_store_does_not_hold_is_idle(self) -> None:
        registry = SessionRegistry(MinimalSessionStore())
        assert await registry.status("nowhere") is SessionStatus.IDLE
        assert await registry.metadata("nowhere") == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "last",
        [SessionStatus.RUNNING, SessionStatus.COMPLETED, SessionStatus.FAILED],
    )
    async def test_the_last_status_in_scope_is_read(self, last: SessionStatus) -> None:
        store = MinimalSessionStore()
        await _written(
            store,
            "s",
            [Status(SessionStatus.RUNNING), _user("a")],
            [_step("one"), Status(last)],
        )
        assert await SessionRegistry(store).status("s") is last

    @pytest.mark.asyncio
    async def test_a_rewound_before_the_status_puts_it_out_of_scope(self) -> None:
        store = MinimalSessionStore()
        log = await _written(store, "s", [Status(SessionStatus.RUNNING), _user("a")])
        position = log.position
        await log.append([_step("one"), Status(SessionStatus.COMPLETED)])
        await log.rewind(position)
        assert await SessionRegistry(store).status("s") is SessionStatus.RUNNING


class TestMetadata:
    @pytest.mark.asyncio
    async def test_the_last_statuss_metadata_is_read(self) -> None:
        store = MinimalSessionStore()
        await _written(
            store,
            "s",
            [Status(SessionStatus.RUNNING, {"course": "math142"}), _user("a")],
        )
        registry = SessionRegistry(store)
        assert await registry.metadata("s") == {"course": "math142"}
        await _written(store, "s", [_step("one"), Status(SessionStatus.COMPLETED)])
        assert await registry.metadata("s") == {}

    @pytest.mark.asyncio
    async def test_annotate_keeps_the_status_and_the_store_searches_it(self) -> None:
        store = MinimalSessionStore()
        await _written(
            store,
            "s",
            [Status(SessionStatus.RUNNING), _user("a")],
            [_step("one"), Status(SessionStatus.COMPLETED)],
        )
        registry = SessionRegistry(store)
        await registry.annotate("s", {"course": "math142"})
        assert await registry.status("s") is SessionStatus.COMPLETED
        assert await registry.metadata("s") == {"course": "math142"}
        assert await store.search("math142") == ("s",)
        records = await store.read("s")
        assert isinstance(records[-1], Status)
        assert records[-1].status is SessionStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_annotating_a_paused_session_leaves_it_paused(self) -> None:
        store = MinimalSessionStore()
        registry = await _filled(store)
        await registry.annotate("d", {"course": "math142"})
        assert await registry.status("d") is SessionStatus.PAUSED
        assert await registry.metadata("d") == {"course": "math142"}

    @pytest.mark.asyncio
    async def test_annotating_a_session_not_held_writes_it_idle(self) -> None:
        store = MinimalSessionStore()
        registry = SessionRegistry(store)
        await registry.annotate("new", {"owner": "cadet"})
        assert await registry.status("new") is SessionStatus.IDLE
        assert await registry.metadata("new") == {"owner": "cadet"}
        assert await store.list_sessions() == ("new",)

    @pytest.mark.asyncio
    async def test_metadata_that_is_not_a_json_object_is_refused(self) -> None:
        registry = SessionRegistry(MinimalSessionStore())
        with pytest.raises(ConfigurationError):
            await registry.annotate("s", {"when": object()})  # pyright: ignore[reportArgumentType]


class TestRecoverInterrupted:
    @pytest.mark.asyncio
    async def test_running_sessions_with_no_pause_are_marked_once_sorted(self) -> None:
        store = MinimalSessionStore()
        registry = await _filled(store)
        assert await registry.recover_interrupted() == ("a", "b")
        assert await registry.status("a") is SessionStatus.INTERRUPTED
        assert await registry.status("b") is SessionStatus.INTERRUPTED
        assert await registry.recover_interrupted() == ()

    @pytest.mark.asyncio
    async def test_a_paused_and_a_completed_session_are_left(self) -> None:
        store = MinimalSessionStore()
        registry = await _filled(store)
        await registry.recover_interrupted()
        assert await registry.status("d") is SessionStatus.PAUSED
        assert await registry.status("c") is SessionStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_the_mark_is_a_status_record_a_later_log_reads(self) -> None:
        store = MinimalSessionStore()
        registry = await _filled(store)
        await registry.recover_interrupted()
        log = await SessionLog.open(store, "a")
        assert log.status is SessionStatus.INTERRUPTED
        assert isinstance(log.records[-1], Status)


class TestListSessions:
    @pytest.mark.asyncio
    async def test_every_session_with_none_else_those_whose_status_reads_it(
        self,
    ) -> None:
        store = MinimalSessionStore()
        registry = await _filled(store)
        assert await registry.list_sessions() == ("a", "b", "c", "d")
        assert await registry.list_sessions(status=SessionStatus.COMPLETED) == ("c",)
        assert await registry.list_sessions(status=SessionStatus.FAILED) == ()
        await registry.recover_interrupted()
        assert await registry.list_sessions(status=SessionStatus.INTERRUPTED) == (
            "a",
            "b",
        )
        assert await registry.list_sessions(status=SessionStatus.RUNNING) == ()
        assert await registry.list_sessions(status=SessionStatus.PAUSED) == ("d",)

    @pytest.mark.asyncio
    async def test_a_status_filter_that_is_not_a_member_is_refused(self) -> None:
        registry = SessionRegistry(MinimalSessionStore())
        with pytest.raises(
            ConfigurationError,
            match=r"^SessionRegistry\.list_sessions takes a SessionStatus; got str\. None is",
        ):
            await registry.list_sessions(status="completed")  # pyright: ignore[reportArgumentType]


class TestOverAFileStore:
    @pytest.mark.asyncio
    async def test_a_later_process_reads_what_the_first_wrote(
        self, tmp_path: Path
    ) -> None:
        await _written(
            FileSessionStore(tmp_path),
            "job-7",
            [Status(SessionStatus.RUNNING), _user("a")],
        )
        registry = SessionRegistry(FileSessionStore(tmp_path))
        assert await registry.recover_interrupted() == ("job-7",)
        await registry.annotate("job-7", {"course": "math142"})
        later = SessionRegistry(FileSessionStore(tmp_path))
        assert await later.status("job-7") is SessionStatus.INTERRUPTED
        assert await later.metadata("job-7") == {"course": "math142"}
        assert await later.list_sessions(status=SessionStatus.INTERRUPTED) == ("job-7",)


class _Answers(AbstractPlanner):
    """Answers every request at once."""

    model_needs = ModelNeeds()

    async def aplan(
        self, messages, request, *, step, generation_options
    ) -> FinalAnswer:
        return FinalAnswer("done")

    def render_step(self, step) -> Message:
        assert isinstance(step, FinalAnswer)
        return Message.assistant(step.text)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


class TestThroughASimpleAgent:
    @pytest.mark.asyncio
    async def test_a_finished_run_reads_completed(self) -> None:
        store = MinimalSessionStore()
        registry = SessionRegistry(store)
        agent = SimpleAgent(
            ChatModel(ScriptedAdapter([])),
            _Answers(),
            session_log=await SessionLog.open(store, "job"),
        )
        assert await registry.status("job") is SessionStatus.IDLE
        assert await agent.arun("go") == "done"
        assert await registry.status("job") is SessionStatus.COMPLETED
        assert await registry.list_sessions(status=SessionStatus.COMPLETED) == ("job",)
        assert await registry.recover_interrupted() == ()
