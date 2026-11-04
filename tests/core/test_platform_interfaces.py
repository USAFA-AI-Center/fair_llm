# <NOT_REVIEWED>
"""Tests for platform Abstract* interface compliance and plug-and-play stubs."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional
from unittest.mock import MagicMock

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.session import (
    AbstractSessionRecord,
    AbstractSessionStore,
)
from fairlib.core.message import Message
from fairlib.core.session import (
    JsonSessionStore,
    SessionRecord,
    SessionRegistry,
    SessionStatus,
)
from fairlib.core.trace import (
    AgentRunTrace,
    TraceEventRecord,
    TraceStepRecord,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory


class _StubAgent(SimpleAgent):
    """A SimpleAgent that never runs: these tests read its memory and checkpoints."""

    def __init__(self) -> None:
        super().__init__(
            ChatModel(ScriptedAdapter([])),
            MagicMock(
                spec=AbstractPlanner,
                tool_registry=None,
                llm=None,
                max_actions_per_turn=None,
            ),
            WorkingMemory(),
        )


class _InMemorySessionStore(AbstractSessionStore):
    def __init__(self) -> None:
        self._records: dict[str, SessionRecord] = {}

    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AbstractCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: SessionStatus = SessionStatus.IDLE,
    ) -> AbstractSessionRecord:
        record = SessionRecord(
            session_id=session_id,
            messages=tuple(messages),
            checkpoints=tuple(checkpoints),
            metadata=dict(metadata or {}),
            status=status,
        )
        self._records[session_id] = record
        return record

    def load(self, session_id: str) -> AbstractSessionRecord:
        return self._records[session_id]

    def exists(self, session_id: str) -> bool:
        return session_id in self._records

    def delete(self, session_id: str) -> None:
        self._records.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        return sorted(self._records)

    def save_agent(
        self,
        session_id: str,
        agent: AbstractAgent,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: SessionStatus = SessionStatus.IDLE,
    ) -> AbstractSessionRecord:
        history = list(getattr(getattr(agent, "memory", None), "history", []))
        checkpoints = agent.checkpoints
        return self.save(
            session_id,
            history,
            checkpoints=checkpoints,
            metadata=metadata,
            status=status,
        )

    def restore_agent(
        self, session_id: str, agent: AbstractAgent
    ) -> AbstractSessionRecord:
        record = self.load(session_id)
        agent.memory.replace_history(list(record.messages))
        agent.replace_checkpoints(record.checkpoints)
        return record

    def search(
        self, query: str, *, limit: int | None = None
    ) -> list[AbstractSessionRecord]:
        needle = query.lower()
        matches = [
            record
            for record in self._records.values()
            if needle in " ".join(m.text for m in record.messages).lower()
        ]
        return matches[:limit] if limit is not None else matches

    def recover_interrupted_sessions(self) -> list[AbstractSessionRecord]:
        recovered: list[AbstractSessionRecord] = []
        for session_id, record in list(self._records.items()):
            if record.status != SessionStatus.RUNNING:
                continue
            updated = SessionRecord(
                session_id=record.session_id,
                messages=record.messages,
                checkpoints=record.checkpoints,
                metadata=dict(record.metadata),
                status=SessionStatus.INTERRUPTED,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
            self._records[session_id] = updated
            recovered.append(updated)
        return recovered


def test_concrete_platform_types_implement_abstract_interfaces():
    assert issubclass(AgentCheckpoint, AbstractCheckpoint)
    assert issubclass(SessionRecord, AbstractSessionRecord)
    assert issubclass(JsonSessionStore, AbstractSessionStore)

    checkpoint = AgentCheckpoint(history_length=1)
    assert isinstance(checkpoint, AbstractCheckpoint)


def test_session_registry_accepts_custom_session_store():
    store = _InMemorySessionStore()
    registry = SessionRegistry(store)
    agent = _StubAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message.user("stub session"))

    registry.register("custom-session", agent)
    record = registry.persist("custom-session", metadata={"source": "stub"})

    assert isinstance(record, AbstractSessionRecord)
    assert record.session_id == "custom-session"
    assert record.metadata["source"] == "stub"

    replacement = _StubAgent()
    replacement.memory = WorkingMemory(max_size=10)
    recovered = registry.recover("custom-session", replacement)

    assert isinstance(recovered, AbstractSessionRecord)
    assert replacement.memory.history[0].text == "stub session"


def test_agent_checkpoint_satisfies_abstract_contract(tmp_path: Path):
    checkpoint = AgentCheckpoint(history_length=2, metadata={"tag": "x"})
    path = checkpoint.save(tmp_path / "cp.json")
    loaded = AgentCheckpoint.load(path)

    assert isinstance(loaded, AbstractCheckpoint)
    assert loaded.history_length == 2
    assert loaded.metadata["tag"] == "x"


def test_stub_lifecycle_hooks_satisfies_platform_contract():
    from fairlib.core.interfaces.lifecycle_hooks import (
        AbstractLifecycleHooks,
        HookResult,
        PreToolHookContext,
    )

    class _StubHooks(AbstractLifecycleHooks):
        async def pre_tool(self, context: PreToolHookContext) -> HookResult:
            return HookResult.proceed_default()

    hooks = _StubHooks()
    assert isinstance(hooks, AbstractLifecycleHooks)


# Read members: the record ABCs declare them and a seam checks a foreign record.

_WHEN = "2026-01-01T00:00:00+00:00"


def _event(sequence: int = 0) -> TraceEventRecord:
    return TraceEventRecord(
        sequence=sequence,
        event_type="AgentStepEvent",
        timestamp=_WHEN,
        payload={},
        run_id="r1",
    )


def _run_trace(**changes: Any) -> AgentRunTrace:
    fields: dict[str, Any] = {
        "run_id": "r1",
        "status": "completed",
        "started_at": _WHEN,
        "ended_at": _WHEN,
        "input": "go",
        "output": "done",
        "events": (_event(0),),
        "steps": (TraceStepRecord(step=1, events=(_event(0),)),),
    }
    fields.update(changes)
    return AgentRunTrace(**fields)


class _ForeignCheckpointMembers(AbstractCheckpoint):
    def __init__(self, **members: Any) -> None:
        for name, value in members.items():
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        raise RuntimeError("to_dict is not the read surface")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "_ForeignCheckpointMembers":
        return cls()

    def save(self, path: str | Path) -> Path:
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> "_ForeignCheckpointMembers":
        return cls()


def _checkpoint_members(**changes: Any) -> dict[str, Any]:
    members: dict[str, Any] = {
        "history_length": 1,
        "checkpoint_id": "c1",
        "version": 1,
        "created_at": _WHEN,
        "metadata": {},
    }
    members.update(changes)
    return members


@pytest.mark.parametrize(
    ("abc_class", "make"),
    [
        (AbstractCheckpoint, lambda: AgentCheckpoint(history_length=2)),
        (
            AbstractSessionRecord,
            lambda: SessionRecord(
                session_id="s1",
                messages=(Message.user("hi"),),
                checkpoints=(AgentCheckpoint(history_length=1),),
            ),
        ),
    ],
    ids=["checkpoint", "session-record"],
)
def test_the_shipped_records_carry_their_abc_read_members(
    abc_class: Any, make: Any
) -> None:
    record = make()
    declared = list(abc_class.__dict__["__annotations__"])
    assert declared
    for name in declared:
        assert hasattr(record, name)
    assert abc_class.checked_read_members(record) is record


def test_a_foreign_checkpoint_missing_a_member_is_refused_at_both_seams(
    tmp_path: Path,
) -> None:
    members = _checkpoint_members()
    del members["metadata"]
    foreign = _ForeignCheckpointMembers(**members)
    agent = _StubAgent()
    agent.memory = WorkingMemory()
    with pytest.raises(ConfigurationError, match="metadata"):
        agent.load_state(foreign)
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match="metadata"):
        store.save("s1", [], checkpoints=[foreign])
    assert not store.exists("s1")


def test_the_evaluation_runner_reads_a_trace_through_its_members() -> None:
    from fairlib.evaluation.runner import _trace_records

    records = _trace_records(_run_trace())
    assert [(r["sequence"], r["event_type"]) for r in records] == [
        (0, "AgentStepEvent")
    ]


def test_a_member_of_the_wrong_exact_type_is_refused_naming_it() -> None:
    foreign = _ForeignCheckpointMembers(**_checkpoint_members(history_length=True))
    with pytest.raises(ConfigurationError, match="history_length"):
        AbstractCheckpoint.checked_read_members(foreign)


def test_checked_read_members_is_public_on_the_two_record_abcs() -> None:
    for abc_class in (AbstractCheckpoint, AbstractSessionRecord):
        assert "checked_read_members" in abc_class.__dict__
        with pytest.raises(ConfigurationError):
            abc_class.checked_read_members(object())
    record = AgentCheckpoint(history_length=0)
    assert AbstractCheckpoint.checked_read_members(record) is record


def test_a_dict_member_must_be_a_dict_and_a_dict_subclass_passes() -> None:
    class _MyDict(dict):
        pass

    proxied = _ForeignCheckpointMembers(
        **_checkpoint_members(metadata=MappingProxyType({}))
    )
    with pytest.raises(ConfigurationError, match="metadata"):
        AbstractCheckpoint.checked_read_members(proxied)
    subclassed = _ForeignCheckpointMembers(**_checkpoint_members(metadata=_MyDict()))
    assert AbstractCheckpoint.checked_read_members(subclassed) is subclassed


def test_a_session_record_holding_a_non_message_is_refused_naming_the_index() -> None:
    record = SessionRecord(
        session_id="s1",
        messages=(Message.user("hi"), "not a message"),  # type: ignore[arg-type]
    )
    with pytest.raises(ConfigurationError, match=r"messages\[1\]"):
        AbstractSessionRecord.checked_read_members(record)


@pytest.mark.asyncio
async def test_a_session_record_missing_a_member_is_refused_where_the_runner_resumes(
    tmp_path: Path,
) -> None:
    from fairlib.core.types import JobStatus
    from fairlib.modules.orchestration import CheckpointWorkRunner, FileWorkQueue

    class _ForeignRecordStore(JsonSessionStore):
        def exists(self, session_id: str) -> bool:
            return True

        def restore_agent(self, session_id: str, agent: AbstractAgent) -> Any:
            return _ForeignSessionRecord()

    class _ForeignSessionRecord(AbstractSessionRecord):
        def to_dict(self) -> dict[str, Any]:
            return {"messages": [{"role": "user", "content": "hi"}]}

        @classmethod
        def from_dict(cls, data: Mapping[str, Any]) -> "_ForeignSessionRecord":
            return cls()

    class _Agent(AbstractAgent):
        def __init__(self) -> None:
            self.memory = WorkingMemory()
            self.session_log = self.memory.session_log

        async def arun(self, user_input: Any, **kwargs: Any) -> str:
            return "ok"

    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"goal": "go"}, job_id="job-1")
    runner = CheckpointWorkRunner(
        queue, worker_id="w", sessions=_ForeignRecordStore(tmp_path / "s")
    )
    finished = await runner.run_one(_Agent())
    assert finished is not None and finished.status is JobStatus.FAILED
    assert "session_id" in (finished.last_error or "")


class _PipeOptionalRecord:
    """A record ABC that declares an optional member with the X | None form."""

    count: int | None


class _TwoArmRecord:
    """A record ABC that declares a member of two non-None types."""

    value: int | str


class _PipeOptional(_PipeOptionalRecord):
    def __init__(self, count: object) -> None:
        self.count = count  # type: ignore[assignment]


class _TwoArm(_TwoArmRecord):
    def __init__(self, value: object) -> None:
        self.value = value  # type: ignore[assignment]


def test_a_member_declared_with_the_pipe_form_is_checked_as_optional() -> None:
    from fairlib.core.interfaces._read_members import read_members

    assert read_members(_PipeOptionalRecord, _PipeOptional(None)) == {"count": None}
    assert read_members(_PipeOptionalRecord, _PipeOptional(3)) == {"count": 3}
    with pytest.raises(ConfigurationError, match="count"):
        read_members(_PipeOptionalRecord, _PipeOptional("3"))


def test_a_member_of_two_non_none_types_is_refused_naming_the_type() -> None:
    from fairlib.core.interfaces._read_members import read_members

    with pytest.raises(ConfigurationError, match="more than one non-None type"):
        read_members(_TwoArmRecord, _TwoArm(3))
