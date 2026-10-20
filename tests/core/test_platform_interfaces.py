# <NOT_REVIEWED>
"""Tests for platform Abstract* interface compliance and plug-and-play stubs."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.response_pool import AbstractResponsePool
from fairlib.core.interfaces.session import (
    AbstractSessionRecord,
    AbstractSessionRegistry,
    AbstractSessionStore,
)
from fairlib.core.interfaces.trace import (
    AbstractAgentRunTrace,
    AbstractTraceEventRecord,
    AbstractTraceRecorder,
    AbstractTraceStepRecord,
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
    TraceRecorder,
    TraceStepRecord,
)
from fairlib.modules.memory.base import WorkingMemory
from fairlib.utils.response_pool import ResponsePool, ResponsePoolState


class _StubAgent(BaseAgent):
    async def arun(self, user_input):
        return str(user_input)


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
        agent: BaseAgent,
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

    def restore_agent(self, session_id: str, agent: BaseAgent) -> AbstractSessionRecord:
        record = self.load(session_id)
        agent.memory.history = list(record.messages)
        agent.replace_checkpoints(record.checkpoints)
        return record

    def search(
        self, query: str, *, limit: int | None = None
    ) -> list[AbstractSessionRecord]:
        needle = query.lower()
        matches = [
            record
            for record in self._records.values()
            if needle in " ".join(m.content for m in record.messages).lower()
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


class _StubResponsePool(AbstractResponsePool):
    def __init__(self, templates: tuple[str, ...]) -> None:
        self._templates = templates
        self._index = 0

    @property
    def templates(self) -> tuple[str, ...]:
        return self._templates

    def next(self) -> str:
        value = self._templates[self._index]
        self._index = (self._index + 1) % len(self._templates)
        return value

    def peek(self) -> str:
        return self._templates[self._index]

    def render(self, **values: object) -> str:
        return self.next().format(**values)

    def state(self) -> ResponsePoolState:
        return ResponsePoolState(index=self._index)

    def load_state(self, state: ResponsePoolState | Mapping[str, int]) -> None:
        index = (
            state.index if isinstance(state, ResponsePoolState) else int(state["index"])
        )
        self._index = index % len(self._templates)


def test_concrete_platform_types_implement_abstract_interfaces():
    assert issubclass(AgentCheckpoint, AbstractCheckpoint)
    assert issubclass(SessionRecord, AbstractSessionRecord)
    assert issubclass(JsonSessionStore, AbstractSessionStore)
    assert issubclass(SessionRegistry, AbstractSessionRegistry)
    assert issubclass(ResponsePool, AbstractResponsePool)
    assert issubclass(TraceEventRecord, AbstractTraceEventRecord)
    assert issubclass(TraceStepRecord, AbstractTraceStepRecord)
    assert issubclass(AgentRunTrace, AbstractAgentRunTrace)
    assert issubclass(TraceRecorder, AbstractTraceRecorder)

    checkpoint = AgentCheckpoint(history_length=1)
    assert isinstance(checkpoint, AbstractCheckpoint)

    pool = ResponsePool(["a", "b"])
    assert isinstance(pool, AbstractResponsePool)

    trace = AgentRunTrace(
        run_id="run",
        status="ok",
        started_at="t0",
        ended_at="t1",
        input="hello",
    )
    assert isinstance(trace, AbstractAgentRunTrace)


def test_session_registry_accepts_custom_session_store():
    store = _InMemorySessionStore()
    registry = SessionRegistry(store)
    agent = _StubAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message(role="user", content="stub session"))

    registry.register("custom-session", agent)
    record = registry.persist("custom-session", metadata={"source": "stub"})

    assert isinstance(record, AbstractSessionRecord)
    assert record.session_id == "custom-session"
    assert record.metadata["source"] == "stub"

    replacement = _StubAgent()
    replacement.memory = WorkingMemory(max_size=10)
    recovered = registry.recover("custom-session", replacement)

    assert isinstance(recovered, AbstractSessionRecord)
    assert replacement.memory.history[0].content == "stub session"


def test_custom_response_pool_stub_cycles():
    pool: AbstractResponsePool = _StubResponsePool(("one", "two"))

    assert pool.render() == "one"
    assert pool.render() == "two"
    assert pool.render() == "one"
    assert pool.peek() == "two"


def test_agent_checkpoint_satisfies_abstract_contract(tmp_path: Path):
    checkpoint = AgentCheckpoint(history_length=2, metadata={"tag": "x"})
    path = checkpoint.save(tmp_path / "cp.json")
    loaded = AgentCheckpoint.load(path)

    assert isinstance(loaded, AbstractCheckpoint)
    assert loaded.history_length == 2
    assert loaded.metadata["tag"] == "x"


def test_stub_action_verifier_satisfies_platform_contract():
    from fairlib.core.interfaces.action_verifier import (
        AbstractActionVerifier,
        VerificationContext,
        VerificationResult,
    )

    class _StubVerifier(AbstractActionVerifier):
        async def averify(self, context: VerificationContext) -> VerificationResult:
            return VerificationResult.approve()

    verifier = _StubVerifier()
    assert isinstance(verifier, AbstractActionVerifier)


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
        sequence=sequence, event_type="AgentStepEvent", timestamp=_WHEN, payload={}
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


class _ForeignTrace(AbstractAgentRunTrace):
    def __init__(self, **members: Any) -> None:
        for name, value in members.items():
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        raise RuntimeError("to_dict is not the read surface")

    def save(self, path: str | Path) -> Path:
        return Path(path)


class _ForeignEvent(AbstractTraceEventRecord):
    def __init__(self, **members: Any) -> None:
        for name, value in members.items():
            object.__setattr__(self, name, value)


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


def _trace_members(**changes: Any) -> dict[str, Any]:
    members = {
        field.name: getattr(_run_trace(), field.name)
        for field in dataclasses.fields(AgentRunTrace)
    }
    members.update(changes)
    return members


@pytest.mark.parametrize(
    ("abc_class", "make"),
    [
        (AbstractCheckpoint, lambda: AgentCheckpoint(history_length=2)),
        (AbstractTraceEventRecord, _event),
        (AbstractTraceStepRecord, lambda: TraceStepRecord(step=1, events=(_event(),))),
        (AbstractAgentRunTrace, _run_trace),
        (
            AbstractSessionRecord,
            lambda: SessionRecord(
                session_id="s1",
                messages=(Message(role="user", content="hi"),),
                checkpoints=(AgentCheckpoint(history_length=1),),
            ),
        ),
    ],
    ids=["checkpoint", "trace-event", "trace-step", "run-trace", "session-record"],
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


def test_a_foreign_trace_missing_a_member_is_refused_where_the_evaluation_runner_reads_it() -> (
    None
):
    from fairlib.evaluation.runner import _trace_records

    members = _trace_members()
    del members["events"]
    with pytest.raises(ConfigurationError, match="events"):
        _trace_records(_ForeignTrace(**members))


def test_the_evaluation_runner_reads_a_trace_through_its_members() -> None:
    from fairlib.evaluation.runner import _trace_records

    records = _trace_records(_ForeignTrace(**_trace_members()))
    assert [(r["sequence"], r["event_type"]) for r in records] == [
        (0, "AgentStepEvent")
    ]


def test_a_member_of_the_wrong_exact_type_is_refused_naming_it() -> None:
    foreign = _ForeignCheckpointMembers(**_checkpoint_members(history_length=True))
    with pytest.raises(ConfigurationError, match="history_length"):
        AbstractCheckpoint.checked_read_members(foreign)


def test_a_trace_whose_step_holds_a_foreign_event_lacking_a_member_names_it() -> None:
    event = _ForeignEvent(sequence=0, event_type="X", timestamp=_WHEN)
    step = TraceStepRecord(step=1, events=(event,))  # type: ignore[arg-type]
    trace = _ForeignTrace(**_trace_members(steps=(step,)))
    with pytest.raises(ConfigurationError, match=r"steps\[0\].*events\[0\].*payload"):
        AbstractAgentRunTrace.checked_read_members(trace)


def test_checked_read_members_is_public_on_the_five_record_abcs() -> None:
    for abc_class in (
        AbstractCheckpoint,
        AbstractTraceEventRecord,
        AbstractTraceStepRecord,
        AbstractAgentRunTrace,
        AbstractSessionRecord,
    ):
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
        messages=(Message(role="user", content="hi"), "not a message"),  # type: ignore[arg-type]
    )
    with pytest.raises(ConfigurationError, match=r"messages\[1\]"):
        AbstractSessionRecord.checked_read_members(record)


def test_a_session_record_missing_a_member_is_refused_where_the_runner_resumes(
    tmp_path: Path,
) -> None:
    import asyncio

    from fairlib.core.interfaces.orchestration import JobStatus
    from fairlib.modules.orchestration import CheckpointWorkRunner, FileWorkQueue

    class _ForeignRecordStore(JsonSessionStore):
        def exists(self, session_id: str) -> bool:
            return True

        def restore_agent(self, session_id: str, agent: BaseAgent) -> Any:
            return _ForeignSessionRecord()

    class _ForeignSessionRecord(AbstractSessionRecord):
        def to_dict(self) -> dict[str, Any]:
            return {"messages": [{"role": "user", "content": "hi"}]}

        @classmethod
        def from_dict(cls, data: Mapping[str, Any]) -> "_ForeignSessionRecord":
            return cls()

    class _Agent(BaseAgent):
        def __init__(self) -> None:
            self.memory = WorkingMemory()

        async def arun(self, user_input: Any, **kwargs: Any) -> str:
            return "ok"

    queue = FileWorkQueue(tmp_path / "q")
    queue.enqueue({"goal": "go"}, job_id="job-1")
    runner = CheckpointWorkRunner(
        queue, worker_id="w", sessions=_ForeignRecordStore(tmp_path / "s")
    )
    finished = asyncio.run(runner.run_one(_Agent()))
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
