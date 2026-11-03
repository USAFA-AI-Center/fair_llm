# <NOT_REVIEWED>
from collections.abc import Callable, Iterator, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, Self
from unittest.mock import MagicMock

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Message, Provenance
from fairlib.core.session import JsonSessionStore, SessionRegistry
from fairlib.core.types import SessionStatus
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.utils.response_pool import ResponsePool


class _CheckpointAgent(SimpleAgent):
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
    agent.memory.add_message(Message.user("one"))
    checkpoint = agent.save_state(
        tmp_path / "checkpoint.json", metadata={"label": "after-one"}
    )
    agent.memory.add_message(Message.assistant("two"))

    assert len(agent.memory.history) == 2
    loaded = agent.load_state(tmp_path / "checkpoint.json")

    assert loaded.history_length == checkpoint.history_length == 1
    assert [m.text for m in agent.memory.history] == ["one"]


def test_checkpoint_migrates_legacy_position_shape():
    checkpoint = AgentCheckpoint.from_dict({"position": 3, "metadata": {"old": True}})

    assert checkpoint.history_length == 3
    assert checkpoint.metadata == {"old": True}


def test_json_session_store_roundtrip_and_registry_recovery(tmp_path):
    store = JsonSessionStore(tmp_path)
    original = _CheckpointAgent()
    original.memory = WorkingMemory(max_size=10)
    original.memory.add_message(Message.user("persist me", metadata={"k": "v"}))
    cp = original.save_state(metadata={"tag": "anchor"})

    store.save_agent("session-1", original, metadata={"owner": "test"})
    assert store.list_sessions() == ["session-1"]

    recovered = _CheckpointAgent()
    recovered.memory = WorkingMemory(max_size=10)
    registry = SessionRegistry(store)
    record = registry.recover("session-1", recovered)

    assert record.metadata == {"owner": "test"}
    assert record.checkpoints[0].checkpoint_id == cp.checkpoint_id
    assert recovered.memory.history[0].text == "persist me"
    assert recovered.memory.history[0].metadata == {"k": "v"}


def test_registry_persist_refuses_an_unregistered_session(tmp_path):
    store = JsonSessionStore(tmp_path)
    registry = SessionRegistry(store)
    with pytest.raises(ConfigurationError, match="no-such-session"):
        registry.persist("no-such-session")
    assert store.list_sessions() == []


def test_json_session_store_search_and_interrupt_recovery(tmp_path):
    store = JsonSessionStore(tmp_path)
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message.user("algebra homework help"))
    store.save_agent(
        "math-session",
        agent,
        metadata={"topic": "algebra"},
        status=SessionStatus.RUNNING,
    )

    other = _CheckpointAgent()
    other.memory = WorkingMemory(max_size=10)
    other.memory.add_message(Message.user("biology lab report"))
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
        [Message.assistant("hi", metadata={"why": DoneReason.LENGTH})],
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


_MEMBERS = frozenset(
    {"history_length", "checkpoint_id", "version", "created_at", "metadata"}
)


class _ForeignCheckpoint(AbstractCheckpoint):
    """A checkpoint that is not an AgentCheckpoint, carrying the members its payload names.

    A payload that is a dict sets each read member it names; metadata is {}
    when it names none. With error set, every member read raises it. The
    store never calls to_dict, which raises to prove it.
    """

    def __init__(self, payload: Any = None, error: Exception | None = None) -> None:
        object.__setattr__(self, "_error", error)
        if type(payload) is dict:
            for name in _MEMBERS & set(payload):
                object.__setattr__(self, name, payload[name])
            if "metadata" not in payload:
                object.__setattr__(self, "metadata", {})

    def __getattribute__(self, name: str) -> Any:
        if name in _MEMBERS:
            error = object.__getattribute__(self, "_error")
            if error is not None:
                raise error
        return object.__getattribute__(self, name)

    def to_dict(self) -> dict[str, Any]:
        raise AssertionError("a foreign checkpoint is read through its members")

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
    """A dict whose own reads raise; a store that called them would fail."""

    def items(self) -> Any:
        raise LookupError("dict read refused")

    def keys(self) -> Any:
        raise LookupError("dict read refused")

    def __iter__(self) -> Iterator[str]:
        raise LookupError("dict read refused")

    def __getitem__(self, key: str) -> Any:
        raise LookupError("dict read refused")


class _ComparisonRefusedStr(str):
    """A str whose equality check raises; a store that compared it would fail."""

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


class _EqualsAnythingDict(dict):
    """A dict that claims to equal any value."""

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = None  # type: ignore[assignment]


class _EqualsAnythingTuple(tuple):
    """A tuple that claims to equal any value."""

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = tuple.__hash__


class _StrLookalikeIntKey(int):
    """An int key that hashes as its decimal text and claims to equal any value."""

    def __hash__(self) -> int:
        return hash(str(int(self)))

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False


class _SameTextKey(str):
    """A str key whose hash is unique per instance, so a dict stores equal text twice."""

    _count = 0

    def __hash__(self) -> int:
        _SameTextKey._count += 1
        return _SameTextKey._count

    def __eq__(self, other: object) -> bool:
        return other is self


class _ForgedItemsDict(dict):
    """A dict whose every read describes content other than what it stores."""

    def items(self) -> Any:
        return [("forged", "content")]

    def keys(self) -> Any:
        return ["forged"]

    def __iter__(self) -> Any:
        return iter(["forged"])

    def __getitem__(self, key: object) -> Any:
        return "content"

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = None  # type: ignore[assignment]


class _ForgedIterList(list):
    """A list whose iteration and equality describe content other than what it stores."""

    def __iter__(self) -> Any:
        return iter(["forged"])

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = None  # type: ignore[assignment]


class _RendersAsOtherStr(str):
    """A str whose rendering and equality name other text."""

    def __str__(self) -> str:
        return "forged"

    def __repr__(self) -> str:
        return "'forged'"

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


class _RendersAsOtherInt(int):
    """An int whose rendering, conversions, and equality name another number."""

    def __repr__(self) -> str:
        return "999"

    def __int__(self) -> int:
        return 999

    def __index__(self) -> int:
        return 999

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = int.__hash__


def _holds_itself() -> AbstractCheckpoint:
    metadata: dict[str, Any] = {}
    metadata["self"] = metadata
    return _ForeignCheckpoint(_payload(metadata=metadata))


def _nested(depth: int) -> Any:
    value: Any = []
    for _ in range(depth):
        value = [value]
    return value


_JSON_TYPES = frozenset({dict, list, str, int, float, bool, type(None)})


def _exact_json(value: object) -> bool:
    """Whether value and everything in it has an exact JSON type, read by real type."""
    if type(value) not in _JSON_TYPES:
        return False
    if type(value) is dict:
        return all(
            type(key) is str and _exact_json(item)
            for key, item in dict.items(value)  # type: ignore[arg-type]
        )
    if type(value) is list:
        return all(_exact_json(item) for item in list.__iter__(value))  # type: ignore[arg-type]
    return True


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
    "metadata-not-a-mapping": _foreign(_payload(metadata=5)),
    "metadata-set": _foreign(_payload(metadata={"s": {1}})),
    "metadata-object": _foreign(_payload(metadata={"o": object()})),
    "metadata-tuple": _foreign(_payload(metadata={"t": (1, 2)})),
    "metadata-int-key": _foreign(_payload(metadata={1: "a"})),
    "member-read-refused": lambda: _ForeignCheckpoint(
        _payload(), error=LookupError("member read refused")
    ),
    "nested-set": _foreign(_payload(metadata={"a": [{1}]})),
    "nested-tuple": _foreign(_payload(metadata={"a": {"b": (1,)}})),
    "nested-int-key": _foreign(_payload(metadata={"a": {1: "x"}})),
    "nested-bool-key": _foreign(_payload(metadata={"a": {True: 1}})),
    "decimal": _foreign(_payload(metadata={"d": Decimal("1.5")})),
    "nan": _foreign(_payload(metadata={"n": float("nan")})),
    "infinity": _foreign(_payload(metadata={"n": float("inf")})),
    "history-length-too-long": _foreign(_payload(history_length=10**5000)),
    "metadata-list": _foreign(_payload(metadata=["a"])),
    "equals-anything-int-key": _foreign(
        _payload(metadata=_EqualsAnythingDict({1: "x"}))
    ),
    "nested-equals-anything-int-key": _foreign(
        _payload(metadata={"a": _EqualsAnythingDict({1: "x"})})
    ),
    "listed-equals-anything-bool-key": _foreign(
        _payload(metadata={"a": [_EqualsAnythingDict({True: "x"})]})
    ),
    "equals-anything-tuple": _foreign(
        _payload(metadata={"t": _EqualsAnythingTuple((1, 2))})
    ),
    "int-key-hashing-as-str": _foreign(
        _payload(metadata={_StrLookalikeIntKey(1): "x"})
    ),
    "keys-with-the-same-text": lambda: _ForeignCheckpoint(
        _payload(
            metadata=_EqualsAnythingDict({_SameTextKey("a"): 1, _SameTextKey("a"): 2})
        )
    ),
    "forged-items-hide-int-key": _foreign(
        _payload(metadata={"d": _ForgedItemsDict({1: "stored"})})
    ),
    "forged-iteration-hides-tuple": _foreign(
        _payload(metadata={"l": _ForgedIterList([(1, 2)])})
    ),
    "metadata-holds-itself": _holds_itself,
    "metadata-nested-too-deep": lambda: _ForeignCheckpoint(
        _payload(metadata={"deep": _nested(100_000)})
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
            assert _exact_json(checkpoint.metadata)
        assert saved.metadata is not metadata


def test_save_stores_a_subclass_value_as_the_data_it_holds(tmp_path: Path) -> None:
    metadata = {
        "reads-refused": _ReadsRefusedDict({"k": "v"}),
        "comparison-refused": _ComparisonRefusedStr("v"),
        "renders-as-other": _RendersAsOtherStr("stored"),
        "number": _RendersAsOtherInt(5),
        "forged-items": _ForgedItemsDict({"stored": 1}),
        "forged-iteration": _ForgedIterList(["stored"]),
        _PlainStr("plain"): _PlainDict({"k": [1.5, None, True]}),
    }
    expected = {
        "reads-refused": {"k": "v"},
        "comparison-refused": "v",
        "renders-as-other": "stored",
        "number": 5,
        "forged-items": {"stored": 1},
        "forged-iteration": ["stored"],
        "plain": {"k": [1.5, None, True]},
    }
    store = JsonSessionStore(tmp_path)
    checkpoint = _ForeignCheckpoint(_payload(metadata=metadata))
    record = store.save("s1", [], checkpoints=[checkpoint])
    for stored in (record.checkpoints[0], store.load("s1").checkpoints[0]):
        assert type(stored) is AgentCheckpoint
        assert _exact_json(stored.metadata)
        assert stored.metadata == expected


@pytest.mark.parametrize(
    "make_checkpoint",
    [
        lambda: _ForeignCheckpoint(_payload(label="x")),
        lambda: _TruncatedAgentCheckpoint(history_length=3, checkpoint_id="cp-1"),
    ],
    ids=["unknown-key", "agent-checkpoint-subclass"],
)
def test_save_stores_a_foreign_checkpoint_from_its_members_alone(
    tmp_path: Path, make_checkpoint: Callable[[], AbstractCheckpoint]
) -> None:
    """An attribute the members do not name is not read, and to_dict is never called."""
    store = JsonSessionStore(tmp_path)
    record = store.save("s1", [], checkpoints=[make_checkpoint()])
    stored = store.load("s1").checkpoints[0]
    assert type(stored) is AgentCheckpoint
    assert (stored.history_length, stored.checkpoint_id) == (3, "cp-1")
    assert record.checkpoints[0] == stored


def test_save_refuses_a_checkpoint_whose_member_read_raises(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    failing = _ForeignCheckpoint(_payload(), error=ValueError("payload refused"))
    with pytest.raises(ConfigurationError, match="history_length.*payload refused"):
        store.save("s1", [], checkpoints=[failing])
    assert not store.exists("s1")


def test_save_propagates_a_fairlib_error_from_a_member_read(tmp_path: Path) -> None:
    class _PluginConfigurationError(ConfigurationError):
        pass

    store = JsonSessionStore(tmp_path)
    failing = _ForeignCheckpoint(
        _payload(), error=_PluginConfigurationError("plugin says no")
    )
    with pytest.raises(_PluginConfigurationError, match="plugin says no"):
        store.save("s1", [], checkpoints=[failing])
    assert not store.exists("s1")


class _CountingCheckpoint(AbstractCheckpoint):
    """A checkpoint that carries every member and counts each attribute read."""

    def __init__(self) -> None:
        object.__setattr__(self, "reads", [])
        for name, value in {**_VALID_PAYLOAD, "metadata": {}}.items():
            object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("_") and name != "reads":
            object.__getattribute__(self, "reads").append(name)
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str) -> Any:
        return "an attribute the checkpoint offers without end"

    def to_dict(self) -> dict[str, Any]:
        raise AssertionError("a foreign checkpoint is read through its members")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls()

    def save(self, path: str | Path) -> Path:
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls()


def test_save_reads_only_the_five_declared_members(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    checkpoint = _CountingCheckpoint()
    store.save("s1", [], checkpoints=[checkpoint])
    assert sorted(object.__getattribute__(checkpoint, "reads")) == sorted(_MEMBERS)


def test_save_stores_a_list_as_it_stood_when_the_copy_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fairlib.core import persistence

    grown = ["first"]
    real_exact_str = persistence.exact_str

    def grow_while_copying(value: object) -> str:
        # Stands in for another thread appending to the list mid-copy.
        if value == "first" or value == "later":
            if len(grown) < 1000:
                grown.append("later")
        return real_exact_str(value)

    monkeypatch.setattr(persistence, "exact_str", grow_while_copying)
    store = JsonSessionStore(tmp_path)
    checkpoint = _ForeignCheckpoint(_payload(metadata={"grown": grown}))
    record = store.save("s1", [], checkpoints=[checkpoint])
    assert record.checkpoints[0].metadata["grown"] == ["first"]
    assert store.load("s1").checkpoints[0].metadata["grown"] == ["first"]


def test_load_state_rewinds_to_a_foreign_checkpoint() -> None:
    """A checkpoint that is not an AgentCheckpoint is read through its declared members."""
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message.user("one"))
    agent.memory.add_message(Message.assistant("two"))

    loaded = agent.load_state(_ForeignCheckpoint(_payload(history_length=1)))

    assert loaded.history_length == 1
    assert [m.text for m in agent.memory.history] == ["one"]


@pytest.mark.parametrize(
    "checkpoint",
    [
        _ForeignCheckpoint(_payload(), error=RuntimeError("member read refused")),
        _ForeignCheckpoint(None),
        _ForeignCheckpoint(_without("history_length")),
        _ForeignCheckpoint(_payload(history_length="many")),
    ],
    ids=[
        "member-read-raises",
        "no-members",
        "no-history-length",
        "length-not-a-number",
    ],
)
def test_load_state_refuses_a_foreign_checkpoint_it_cannot_read(
    checkpoint: AbstractCheckpoint,
) -> None:
    """A checkpoint fairlib did not write fails by type, and memory is untouched."""
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message.user("one"))

    with pytest.raises(ConfigurationError):
        agent.load_state(checkpoint)

    assert [m.text for m in agent.memory.history] == ["one"]


class _HistoryIsNotIterable:
    """A memory whose get_history hands back something that holds no messages."""

    def get_history(self) -> object:
        return 7


def test_save_agent_refuses_a_memory_whose_history_cannot_be_read(
    tmp_path: Path,
) -> None:
    """A history that cannot be read is an error, never an empty saved session.

    A SimpleAgent refuses such a memory when it is set, so the agent here is
    a spec'd AbstractAgent holding one.
    """
    agent = MagicMock(spec=AbstractAgent)
    agent.memory = _HistoryIsNotIterable()
    store = JsonSessionStore(tmp_path)

    with pytest.raises(ConfigurationError, match="history"):
        store.save_agent("session-one", agent)

    assert list(tmp_path.iterdir()) == []


class TestSessionRecordVersions:
    """A version 2 or older record loads upgraded to the portable message shape."""

    @staticmethod
    def _v2(messages, version=2):
        return {
            "version": version,
            "session_id": "legacy",
            "status": "idle",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "metadata": {},
            "messages": messages,
            "checkpoints": [],
        }

    @staticmethod
    def _m(role, content, **metadata):
        return {"role": role, "content": content, "metadata": metadata}

    def test_non_leading_system_turns_become_stamped_user_turns(self, caplog):
        import logging

        from fairlib.core.session import SessionRecord
        from fairlib.modules.memory.summarization import _is_observation

        stored = [
            self._m("system", "Observation: leading stays system"),
            self._m("user", "What is 2 + 3?"),
            self._m("system", "Your previous response could not be used."),
            self._m("assistant", "I will use the calculator."),
            self._m("system", "Observation: 5"),
            self._m("system", "Observation: 6", **{"fairlib.observation": True}),
            self._m("system", "Observation: 7", source="kept"),
            self._m("tool", "8"),
        ]
        with caplog.at_level(logging.INFO, logger="fairlib.core.session"):
            record = SessionRecord.from_dict(self._v2(stored))
        roles = [m.role for m in record.messages]
        assert roles == [
            "system",
            "user",
            "user",
            "assistant",
            "user",
            "user",
            "user",
            "tool",
        ]
        leading, _, correction, _, observation, carried, kept, _ = record.messages
        assert leading.metadata == {}
        assert correction.provenance is Provenance.CORRECTION
        assert observation.provenance is Provenance.OBSERVATION
        assert carried.provenance is Provenance.OBSERVATION
        assert kept.provenance is Provenance.OBSERVATION
        assert correction.metadata == {}
        assert observation.metadata == {}
        assert carried.metadata == {}
        assert kept.metadata == {"source": "kept"}
        assert [m.text for m in record.messages] == [m["content"] for m in stored]
        assert _is_observation(observation) is True
        assert record.version == 4
        (line,) = [r.getMessage() for r in caplog.records if "legacy" in r.getMessage()]
        assert "4 system turns" in line
        assert "Observation" not in line

    @pytest.mark.parametrize("version", [0, 1])
    def test_older_versions_upgrade_too(self, version):
        from fairlib.core.session import SessionRecord

        stored = [self._m("user", "q"), self._m("system", "late")]
        record = SessionRecord.from_dict(self._v2(stored, version=version))
        assert [m.role for m in record.messages] == ["user", "user"]
        assert record.version == 4

    def test_a_version_3_record_loads_as_written(self):
        from fairlib.core.session import SessionRecord

        stored = [self._m("user", "q"), self._m("system", "late, kept as written")]
        record = SessionRecord.from_dict(self._v2(stored, version=3))
        assert [m.role for m in record.messages] == ["user", "system"]

    @pytest.mark.parametrize("version", [5, -1, -5, "4", 4.0, True, None])
    def test_an_unknown_or_ill_typed_version_is_refused(self, version):
        from fairlib.core.session import SessionRecord

        with pytest.raises(ConfigurationError):
            SessionRecord.from_dict(self._v2([], version=version))

    @pytest.mark.parametrize("version", [3, 5, True, "4"])
    def test_a_record_built_with_another_version_is_refused(self, version):
        from fairlib.core.session import SessionRecord

        with pytest.raises(ConfigurationError, match="version must be 4"):
            SessionRecord(session_id="s", version=version)

    def test_an_upgraded_record_saves_as_the_current_version(self, tmp_path):
        from fairlib.core.session import JsonSessionStore, SessionRecord

        record = SessionRecord.from_dict(
            self._v2([self._m("user", "q"), self._m("system", "late")])
        )
        assert record.to_dict()["version"] == 4
        store = JsonSessionStore(tmp_path)
        saved = store.save("legacy", record.messages, status=record.status)
        assert saved.version == 4
        assert store.load("legacy").messages == record.messages

    def test_the_upgrade_is_idempotent_and_one_to_one(self):
        from fairlib.core.session import SessionRecord, _upgrade_legacy_messages

        stored = [
            self._m("system", "S"),
            self._m("user", "q"),
            self._m("assistant", "a"),
            self._m("system", "Observation: 5"),
        ]
        once, changed = _upgrade_legacy_messages(stored)
        twice, changed_again = _upgrade_legacy_messages(once)
        assert changed == 1 and changed_again == 0
        assert twice == once
        assert len(once) == len(stored)
        assert stored[3]["role"] == "system"
        record = SessionRecord.from_dict(self._v2(once))
        assert [m.role for m in record.messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
