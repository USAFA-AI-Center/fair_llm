from collections.abc import Callable, Iterator, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, Self

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.message import Message
from fairlib.core.session import JsonSessionStore, SessionRegistry, SessionStatus
from fairlib.modules.memory.base import WorkingMemory
from fairlib.utils.response_pool import ResponsePool


class _CheckpointAgent(BaseAgent):
    async def arun(self, user_input):
        return str(user_input)


def test_response_pool_cycles_deterministically_and_renders():
    pool = ResponsePool(["First {name}", "Second {name}"])

    assert pool.render(name="A") == "First A"
    assert pool.render(name="B") == "Second B"
    assert pool.render(name="C") == "First C"

    state = pool.state()
    other = ResponsePool(["First {name}", "Second {name}"])
    other.load_state(state)
    assert other.render(name="D") == pool.render(name="D")


def test_checkpoint_rewinds_by_truncating_history(tmp_path):
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message(role="user", content="one"))
    checkpoint = agent.save_state(
        tmp_path / "checkpoint.json", metadata={"label": "after-one"}
    )
    agent.memory.add_message(Message(role="assistant", content="two"))

    assert len(agent.memory.history) == 2
    loaded = agent.load_state(tmp_path / "checkpoint.json")

    assert loaded.history_length == checkpoint.history_length == 1
    assert [m.content for m in agent.memory.history] == ["one"]


def test_checkpoint_migrates_legacy_position_shape():
    checkpoint = AgentCheckpoint.from_dict({"position": 3, "metadata": {"old": True}})

    assert checkpoint.history_length == 3
    assert checkpoint.metadata == {"old": True}


def test_json_session_store_roundtrip_and_registry_recovery(tmp_path):
    store = JsonSessionStore(tmp_path)
    original = _CheckpointAgent()
    original.memory = WorkingMemory(max_size=10)
    original.memory.add_message(
        Message(role="user", content="persist me", metadata={"k": "v"})
    )
    cp = original.save_state(metadata={"tag": "anchor"})

    store.save_agent("session-1", original, metadata={"owner": "test"})
    assert store.list_sessions() == ["session-1"]

    recovered = _CheckpointAgent()
    recovered.memory = WorkingMemory(max_size=10)
    registry = SessionRegistry(store)
    record = registry.recover("session-1", recovered)

    assert record.metadata == {"owner": "test"}
    assert record.checkpoints[0].checkpoint_id == cp.checkpoint_id
    assert recovered.memory.history[0].content == "persist me"
    assert recovered.memory.history[0].metadata == {"k": "v"}


def test_json_session_store_search_and_interrupt_recovery(tmp_path):
    store = JsonSessionStore(tmp_path)
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message(role="user", content="algebra homework help"))
    store.save_agent(
        "math-session",
        agent,
        metadata={"topic": "algebra"},
        status=SessionStatus.RUNNING,
    )

    other = _CheckpointAgent()
    other.memory = WorkingMemory(max_size=10)
    other.memory.add_message(Message(role="user", content="biology lab report"))
    store.save_agent("bio-session", other, status=SessionStatus.COMPLETED)

    hits = store.search("algebra")
    assert len(hits) == 1
    assert hits[0].session_id == "math-session"

    recovered = store.recover_interrupted_sessions()
    assert len(recovered) == 1
    assert recovered[0].session_id == "math-session"
    assert recovered[0].status == SessionStatus.INTERRUPTED
    assert store.load("math-session").status == SessionStatus.INTERRUPTED


def test_an_enum_in_session_and_message_metadata_saves_as_its_value(tmp_path):
    from fairlib.core.events import SummarizationReason
    from fairlib.core.message import DoneReason

    store = JsonSessionStore(tmp_path)
    store.save(
        "s1",
        [Message(role="assistant", content="hi", metadata={"why": DoneReason.LENGTH})],
        metadata={"last": SummarizationReason.TOKEN_BUDGET_EXCEEDED},
    )
    record = store.load("s1")
    assert record.metadata == {"last": "token_budget_exceeded"}
    assert record.messages[0].metadata == {"why": "length"}
    assert [r.session_id for r in store.search("token_budget")] == ["s1"]


def test_an_enum_in_checkpoint_metadata_saves_as_its_value(tmp_path):
    import json

    from fairlib.core.events import SummarizationReason

    path = AgentCheckpoint(
        history_length=2,
        metadata={"reason": SummarizationReason.CAPABILITY_DENIED},
    ).save(tmp_path / "checkpoint.json")
    assert json.loads(path.read_text())["metadata"] == {"reason": "capability_denied"}


_CREATED_AT = "2026-09-15T00:00:00+00:00"
_VALID_PAYLOAD: dict[str, Any] = {
    "version": 1,
    "history_length": 3,
    "checkpoint_id": "cp-1",
    "created_at": _CREATED_AT,
}


def _payload(**changes: Any) -> dict[str, Any]:
    payload = dict(_VALID_PAYLOAD)
    payload.update(changes)
    return payload


def _without(key: str) -> dict[str, Any]:
    payload = dict(_VALID_PAYLOAD)
    del payload[key]
    return payload


class _ForeignCheckpoint(AbstractCheckpoint):
    """A checkpoint that is not an AgentCheckpoint and hands back a fixed payload."""

    def __init__(self, payload: Any = None, error: Exception | None = None) -> None:
        self._payload = payload
        self._error = error

    def to_dict(self) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        return self._payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(dict(data))

    def save(self, path: str | Path) -> Path:
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls({})


class _ReadsRefused(Mapping):
    """A mapping whose every read raises."""

    def __getitem__(self, key: str) -> Any:
        raise LookupError("mapping read refused")

    def __iter__(self) -> Iterator[str]:
        raise LookupError("mapping read refused")

    def __len__(self) -> int:
        return 1


class _ReadsRefusedDict(dict):
    """A dict whose reads raise, so JSON encoding it reaches its items."""

    def items(self) -> Any:
        raise LookupError("dict read refused")

    def keys(self) -> Any:
        raise LookupError("dict read refused")

    def __iter__(self) -> Iterator[str]:
        raise LookupError("dict read refused")

    def __getitem__(self, key: str) -> Any:
        raise LookupError("dict read refused")


class _ComparisonRefusedStr(str):
    """A str whose equality check raises."""

    def __eq__(self, other: object) -> bool:
        raise ValueError("comparison refused")

    __hash__ = str.__hash__


class _TruncatedAgentCheckpoint(AgentCheckpoint):
    """An AgentCheckpoint subclass whose to_dict drops the required fields."""

    def to_dict(self) -> dict[str, Any]:
        return {"version": 1}


class _PlainDict(dict):
    pass


class _PlainStr(str):
    pass


def _foreign(payload: Any) -> Callable[[], AbstractCheckpoint]:
    return lambda: _ForeignCheckpoint(payload)


_UNPERSISTABLE: dict[str, Callable[[], AbstractCheckpoint]] = {
    "not-a-mapping": _foreign(["version", 1]),
    "empty": _foreign({}),
    "no-version": _foreign(_without("version")),
    "version-2": _foreign(_payload(version=2)),
    "version-bool": _foreign(_payload(version=True)),
    "version-float": _foreign(_payload(version=1.0)),
    "no-history-length": _foreign(_without("history_length")),
    "history-length-str": _foreign(_payload(history_length="3")),
    "history-length-bool": _foreign(_payload(history_length=True)),
    "no-checkpoint-id": _foreign(_without("checkpoint_id")),
    "no-created-at": _foreign(_without("created_at")),
    "unknown-key": _foreign(_payload(label="x")),
    "metadata-not-a-mapping": _foreign(_payload(metadata=5)),
    "metadata-set": _foreign(_payload(metadata={"s": {1}})),
    "metadata-object": _foreign(_payload(metadata={"o": object()})),
    "metadata-tuple": _foreign(_payload(metadata={"t": (1, 2)})),
    "metadata-int-key": _foreign(_payload(metadata={1: "a"})),
    "payload-reads-refused": _foreign(_ReadsRefused()),
    "agent-checkpoint-subclass": lambda: _TruncatedAgentCheckpoint(history_length=1),
    "nested-set": _foreign(_payload(metadata={"a": [{1}]})),
    "nested-tuple": _foreign(_payload(metadata={"a": {"b": (1,)}})),
    "nested-int-key": _foreign(_payload(metadata={"a": {1: "x"}})),
    "nested-bool-key": _foreign(_payload(metadata={"a": {True: 1}})),
    "decimal": _foreign(_payload(metadata={"d": Decimal("1.5")})),
    "nan": _foreign(_payload(metadata={"n": float("nan")})),
    "infinity": _foreign(_payload(metadata={"n": float("inf")})),
    "value-comparison-refused": _foreign(
        _payload(metadata={"e": _ComparisonRefusedStr("v")})
    ),
    "history-length-too-long": _foreign(_payload(history_length=10**5000)),
    "metadata-reads-refused": _foreign(
        _payload(metadata=_ReadsRefusedDict({"k": "v"}))
    ),
}


@pytest.mark.parametrize(
    "make_checkpoint", list(_UNPERSISTABLE.values()), ids=list(_UNPERSISTABLE)
)
def test_save_refuses_a_checkpoint_it_cannot_persist(
    tmp_path: Path, make_checkpoint: Callable[[], AbstractCheckpoint]
) -> None:
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError):
        store.save("s1", [], checkpoints=[make_checkpoint()])
    assert not store.exists("s1")


def test_save_stores_a_foreign_checkpoint_in_the_checkpoint_shape(
    tmp_path: Path,
) -> None:
    metadata = _PlainDict(
        {
            _PlainStr("label"): [1, {"nested": None, "flag": True, "ratio": 1.5}],
            "big": 2**100,
        }
    )
    expected = {
        "label": [1, {"nested": None, "flag": True, "ratio": 1.5}],
        "big": 2**100,
    }
    store = JsonSessionStore(tmp_path)
    cases = (
        ("bare", _payload(), {}),
        ("with-metadata", _payload(metadata=metadata), expected),
    )
    for session_id, payload, expected_metadata in cases:
        record = store.save(session_id, [], checkpoints=[_ForeignCheckpoint(payload)])
        saved = record.checkpoints[0]
        loaded = store.load(session_id).checkpoints[0]
        for checkpoint in (saved, loaded):
            assert type(checkpoint) is AgentCheckpoint
            assert checkpoint.history_length == 3
            assert checkpoint.checkpoint_id == "cp-1"
            assert checkpoint.created_at == _CREATED_AT
            assert checkpoint.metadata == expected_metadata
        assert saved.metadata is not metadata


def test_save_refuses_a_checkpoint_whose_to_dict_raises(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    failing = _ForeignCheckpoint(error=ValueError("payload refused"))
    with pytest.raises(ConfigurationError, match="payload refused"):
        store.save("s1", [], checkpoints=[failing])
    assert not store.exists("s1")


def test_save_propagates_a_fairlib_error_from_to_dict(tmp_path: Path) -> None:
    class _PluginConfigurationError(ConfigurationError):
        pass

    store = JsonSessionStore(tmp_path)
    failing = _ForeignCheckpoint(error=_PluginConfigurationError("plugin says no"))
    with pytest.raises(_PluginConfigurationError, match="plugin says no"):
        store.save("s1", [], checkpoints=[failing])
    assert not store.exists("s1")


class _EndlessFields(Mapping):
    """A mapping that offers field names without end, counting how many were read."""

    def __init__(self, limit: int = 1000) -> None:
        self.reads = 0
        self._limit = limit

    def __getitem__(self, key: str) -> Any:
        return 1

    def __iter__(self) -> Iterator[str]:
        while True:
            self.reads += 1
            if self.reads > self._limit:
                raise LookupError("read past the limit of this test mapping")
            yield f"field_{self.reads}"

    def __len__(self) -> int:
        return self._limit


def test_save_reads_a_bounded_number_of_payload_fields(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    payload = _EndlessFields()
    with pytest.raises(ConfigurationError):
        store.save("s1", [], checkpoints=[_ForeignCheckpoint(payload)])
    assert payload.reads <= 6
    assert not store.exists("s1")
