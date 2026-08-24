"""Tests for platform Abstract* interface compliance and plug-and-play stubs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from fairlib.core.base_agent import BaseAgent
from fairlib.core.checkpoint import AgentCheckpoint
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
from fairlib.utils.response_pool import ResponsePool, ResponsePoolState
from fairlib.modules.memory.base import WorkingMemory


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
        checkpoints = tuple(getattr(agent, "_checkpoints", ()))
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
        if hasattr(agent, "_checkpoints"):
            agent._checkpoints = list(record.checkpoints)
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

    from fairlib.core.interfaces.prompt_snapshot import AbstractPromptRunSnapshot
    from fairlib.core.prompt_snapshot import PromptRunSnapshot

    assert issubclass(PromptRunSnapshot, AbstractPromptRunSnapshot)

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
