# <NOT_REVIEWED>
"""The session store's id alphabet, document shape, legacy files and history access."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, List, Sequence
from unittest.mock import MagicMock

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.session import AbstractSessionStore
from fairlib.core.message import Message
from fairlib.core.session import JsonSessionStore, SessionRecord
from fairlib.core.types import SessionStatus
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.summarization import SummarizingMemory

_WHEN = "2026-01-01T00:00:00+00:00"


class _Agent(BaseAgent):
    def __init__(self, memory: Any) -> None:
        self.memory = memory

    async def arun(self, user_input, **kwargs):  # type: ignore[override]
        return str(user_input)


def _turns(count: int) -> list[Message]:
    return [
        Message(role="user" if i % 2 == 0 else "assistant", content=f"turn {i}")
        for i in range(count)
    ]


def _document(session_id: str, *, status: str = "running", **fields: Any) -> dict:
    document = {
        "version": 3,
        "session_id": session_id,
        "status": status,
        "created_at": _WHEN,
        "updated_at": _WHEN,
        "metadata": {},
        "messages": [{"role": "user", "content": f"hello from {session_id}"}],
        "checkpoints": [],
    }
    document.update(fields)
    return document


def _write(directory: Path, stem: str, document: Any) -> Path:
    path = directory / f"{stem}.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# The id alphabet.


def test_save_refuses_an_id_with_a_slash(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match="a/b"):
        store.save("a/b", [])
    assert list(tmp_path.iterdir()) == []


def test_a_129_character_id_is_refused_before_any_file_exists(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("x" * 128, [])
    with pytest.raises(ConfigurationError, match="128"):
        store.save("x" * 129, [])
    assert [p.name for p in tmp_path.iterdir()] == ["x" * 128 + ".json"]


def test_a_b_and_a_slash_b_never_share_a_record(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("a_b", [Message(role="user", content="mine")])
    with pytest.raises(ConfigurationError):
        store.save("a/b", [Message(role="user", content="theirs")])
    assert [m.content for m in store.load("a_b").messages] == ["mine"]


def test_load_exists_and_delete_refuse_the_same_ids(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    for refused in ("a/b", "x" * 129, "", "caf\u00e9"):
        with pytest.raises(ConfigurationError):
            store.load(refused)
        with pytest.raises(ConfigurationError):
            store.exists(refused)
        with pytest.raises(ConfigurationError):
            store.delete(refused)


def test_a_leading_dot_is_refused(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    for refused in (".x", ".", ".."):
        with pytest.raises(ConfigurationError):
            store.save(refused, [])
    store.save("x.y", [])
    assert store.exists("x.y")


# History access through the memory contract.


class _ListOnlyMemory(AbstractMemory):
    """A custom memory that exposes only a history list."""

    def __init__(self) -> None:
        self.history: list[Message] = []

    def add_message(self, message: Message) -> None:
        self.history.append(message)

    def get_history(self) -> List[Message]:
        return self.history

    def clear(self) -> None:
        self.history = []


class _RecordingMemory(_ListOnlyMemory):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def stored_history(self) -> list[Message]:
        self.calls.append("stored_history")
        return list(self.history)

    def replace_history(self, messages: Sequence[Message]) -> None:
        self.calls.append("replace_history")
        self.history = list(messages)


def test_the_memory_defaults_refuse_stored_history_and_replace_history() -> None:
    memory = _ListOnlyMemory()
    with pytest.raises(ConfigurationError, match="stored_history"):
        memory.stored_history()
    with pytest.raises(ConfigurationError, match="replace_history"):
        memory.replace_history([])


def test_working_memory_stores_and_replaces_its_history() -> None:
    memory = WorkingMemory(max_size=10)
    for message in _turns(3):
        memory.add_message(message)
    stored = memory.stored_history()
    stored.append(Message(role="user", content="not stored"))
    assert [m.content for m in memory.stored_history()] == [
        "turn 0",
        "turn 1",
        "turn 2",
    ]

    memory.replace_history(_turns(1))
    assert [m.content for m in memory.get_history()] == ["turn 0"]
    with pytest.raises(ConfigurationError):
        memory.replace_history(["not a message"])  # type: ignore[list-item]


def test_summarizing_memory_stores_and_replaces_its_history() -> None:
    memory = SummarizingMemory(MagicMock(spec=AbstractChatModel), max_history_length=20)
    pinned = Message(role="user", content="keep", importance="pinned")
    memory.replace_history([pinned, *_turns(2)])
    assert memory.stored_history() == [pinned, *_turns(2)]
    assert memory._pinned_count == 1
    memory.stored_history().clear()
    assert len(memory.stored_history()) == 3


def test_session_restore_and_checkpoint_rewind_go_through_the_memory_contract(
    tmp_path: Path,
) -> None:
    memory = _RecordingMemory()
    for message in _turns(4):
        memory.add_message(message)
    agent = _Agent(memory)
    checkpoint = agent.save_state()
    memory.add_message(Message(role="user", content="later"))
    agent.load_state(checkpoint)
    assert [m.content for m in memory.history] == [f"turn {i}" for i in range(4)]

    store = JsonSessionStore(tmp_path)
    store.save_agent("s1", agent)
    restored = _Agent(_RecordingMemory())
    store.restore_agent("s1", restored)
    assert [m.content for m in restored.memory.history] == [
        f"turn {i}" for i in range(4)
    ]
    assert restored.checkpoints == (checkpoint,)
    assert memory.calls == [
        "stored_history",
        "stored_history",
        "replace_history",
        "stored_history",
    ]
    assert restored.memory.calls == ["replace_history"]


def test_a_custom_memory_with_only_a_history_list_is_refused_naming_replace_history(
    tmp_path: Path,
) -> None:
    memory = _ListOnlyMemory()
    memory.add_message(Message(role="user", content="hi"))
    agent = _Agent(memory)
    with pytest.raises(ConfigurationError, match="stored_history"):
        agent.save_state()
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="hi")])
    with pytest.raises(ConfigurationError, match="replace_history"):
        store.restore_agent("s1", agent)


def test_a_summarizing_memory_over_its_limit_saves_and_restores_every_stored_turn(
    tmp_path: Path,
) -> None:
    llm = MagicMock(spec=AbstractChatModel)
    memory = SummarizingMemory(llm, max_history_length=6, messages_to_keep_at_end=2)
    for message in _turns(8):
        memory.add_message(message)
    agent = _Agent(memory)
    assert agent.save_state().history_length == 8

    store = JsonSessionStore(tmp_path)
    store.save_agent("s1", agent)
    restored = _Agent(
        SummarizingMemory(llm, max_history_length=6, messages_to_keep_at_end=2)
    )
    store.restore_agent("s1", restored)
    assert restored.memory.stored_history() == _turns(8)


# Status.


def test_status_none_keeps_running_and_idle_is_written_over_running(
    tmp_path: Path,
) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [], status=SessionStatus.RUNNING)
    store.save("s1", [])
    assert store.load("s1").status is SessionStatus.RUNNING
    store.save("s1", [], status=SessionStatus.IDLE)
    assert store.load("s1").status is SessionStatus.IDLE
    store.save("s2", [])
    assert store.load("s2").status is SessionStatus.IDLE


# Files a 0.6.4 store holds.


def test_legacy_names_are_skipped_by_list_search_and_recover_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = JsonSessionStore(tmp_path)
    _write(tmp_path, "caf\u00e9", _document("caf\u00e9"))
    _write(tmp_path, ".x", _document(".x"))
    _write(tmp_path, "good", _document("good"))
    caplog.set_level(logging.WARNING)

    assert store.list_sessions() == ["good"]
    warned = " ".join(_warnings(caplog))
    assert "caf\u00e9.json" in warned and ".x.json" in warned
    assert [r.session_id for r in store.search("hello")] == ["good"]
    assert [r.session_id for r in store.recover_interrupted_sessions()] == ["good"]
    assert json.loads((tmp_path / ".x.json").read_text())["status"] == "running"


def test_a_file_that_fails_to_load_is_skipped_by_search_and_recover(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = JsonSessionStore(tmp_path)
    _write(tmp_path, "a-good", _document("a-good"))
    (tmp_path / "b-invalid.json").write_text("{not json", encoding="utf-8")
    _write(tmp_path, "c-empty", {})
    _write(tmp_path, "d-bogus", _document("d-bogus", status="bogus"))
    (tmp_path / "e-bytes.json").write_bytes(b'{"session_id": "\xff"}')
    _write(
        tmp_path,
        "f-null",
        _document("f-null", messages=[{"role": "user", "content": None}]),
    )
    _write(tmp_path, "z-good", _document("z-good"))
    bad = ["b-invalid", "c-empty", "d-bogus", "e-bytes", "f-null"]
    before = {stem: (tmp_path / f"{stem}.json").read_bytes() for stem in bad}
    caplog.set_level(logging.WARNING)

    assert store.list_sessions() == ["a-good", *bad, "z-good"]
    assert [r.session_id for r in store.search("hello")] == ["a-good", "z-good"]
    recovered = store.recover_interrupted_sessions()
    assert [r.session_id for r in recovered] == ["a-good", "z-good"]
    warned = " ".join(_warnings(caplog))
    for stem in bad:
        assert f"{stem}.json" in warned
        assert (tmp_path / f"{stem}.json").read_bytes() == before[stem]


def test_loading_a_legacy_id_is_refused_naming_it_and_the_rename(
    tmp_path: Path,
) -> None:
    _write(tmp_path, ".x", _document(".x"))
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match=r"\.x.*rename"):
        store.load(".x")


def test_a_064_file_named_a_b_holding_a_slash_b_loads_as_a_b(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(tmp_path, "a_b", _document("a/b"))
    store = JsonSessionStore(tmp_path)
    caplog.set_level(logging.WARNING)

    assert store.load("a_b").session_id == "a_b"
    assert len([w for w in _warnings(caplog) if "a/b" in w]) == 1
    assert [r.session_id for r in store.search("hello")] == ["a_b"]
    assert [r.session_id for r in store.recover_interrupted_sessions()] == ["a_b"]
    agent = _Agent(WorkingMemory())
    assert store.restore_agent("a_b", agent).session_id == "a_b"
    assert [m.content for m in agent.memory.history] == ["hello from a/b"]


def test_the_next_save_of_a_legacy_session_writes_its_stem(tmp_path: Path) -> None:
    path = _write(tmp_path, "a_b", _document("a/b"))
    store = JsonSessionStore(tmp_path)
    record = store.load("a_b")
    store.save("a_b", record.messages)
    assert json.loads(path.read_text(encoding="utf-8"))["session_id"] == "a_b"


def test_recover_returns_the_valid_sessions_around_one_holding_nan(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = JsonSessionStore(tmp_path)
    _write(tmp_path, "a", _document("a"))
    nan_path = tmp_path / "m.json"
    nan_path.write_text(
        json.dumps(_document("m", metadata={"score": float("nan")})), encoding="utf-8"
    )
    _write(tmp_path, "z", _document("z"))
    caplog.set_level(logging.WARNING)

    recovered = store.recover_interrupted_sessions()

    assert [r.session_id for r in recovered] == ["a", "z"]
    assert any("m.json" in w for w in _warnings(caplog))
    assert json.loads(nan_path.read_text(encoding="utf-8"))["status"] == "running"
    assert store.load("a").status is SessionStatus.INTERRUPTED


def test_a_rewrite_failing_with_oserror_leaves_that_session_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fairlib.core import session as session_module

    store = JsonSessionStore(tmp_path)
    for stem in ("a", "b", "c"):
        _write(tmp_path, stem, _document(stem))
    real_write = session_module.write_text_atomic

    def failing_for_b(path: Any, text: str, **kwargs: Any) -> Path:
        if Path(path).name == "b.json":
            raise OSError(28, "No space left on device")
        return real_write(path, text, **kwargs)

    monkeypatch.setattr(session_module, "write_text_atomic", failing_for_b)
    recovered = store.recover_interrupted_sessions()

    assert [r.session_id for r in recovered] == ["a", "c"]
    assert store.load("b").status is SessionStatus.RUNNING
    assert store.load("c").status is SessionStatus.INTERRUPTED


# Documents a record cannot be built from.

_BAD_DOCUMENTS: dict[str, Any] = {
    "empty-object": {},
    "list": [],
    "bogus-status": _document("s1", status="bogus"),
    "messages-not-a-list": _document("s1", messages=5),
    "message-without-role": _document("s1", messages=[{"x": 1}]),
    "metadata-not-a-dict": _document("s1", metadata=[1]),
    "checkpoint-without-history-length": _document(
        "s1", checkpoints=[{"version": 1, "checkpoint_id": "c", "created_at": _WHEN}]
    ),
    "not-utf8": b'{"session_id": "s1\xff"}',
    "message-content-null": _document(
        "s1", messages=[{"role": "user", "content": None}]
    ),
}


def _write_bad(directory: Path, document: Any) -> Path:
    path = directory / "s1.json"
    if isinstance(document, bytes):
        path.write_bytes(document)
    else:
        path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "document", list(_BAD_DOCUMENTS.values()), ids=list(_BAD_DOCUMENTS)
)
def test_loading_a_document_the_record_cannot_be_built_from_names_the_file(
    tmp_path: Path, document: Any
) -> None:
    _write_bad(tmp_path, document)
    with pytest.raises(ConfigurationError, match="s1.json"):
        JsonSessionStore(tmp_path).load("s1")


@pytest.mark.parametrize(
    "document",
    [
        _BAD_DOCUMENTS["empty-object"],
        _BAD_DOCUMENTS["bogus-status"],
        _BAD_DOCUMENTS["not-utf8"],
    ],
    ids=["empty-object", "bogus-status", "not-utf8"],
)
def test_saving_over_a_file_that_fails_to_load_replaces_it(
    tmp_path: Path, document: Any
) -> None:
    _write_bad(tmp_path, document)
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="fresh")])
    record = store.load("s1")
    assert [m.content for m in record.messages] == ["fresh"]
    assert record.status is SessionStatus.IDLE


_BAD_CHECKPOINTS: dict[str, Any] = {
    "version-only": {"version": 1},
    "history-length-str": {"version": 1, "history_length": "a"},
    "list": [],
    "metadata-not-a-dict": {"version": 1, "history_length": 1, "metadata": [1]},
    "not-utf8": b'{"version": 1, "history_length": 1, "checkpoint_id": "\xff"}',
}


@pytest.mark.parametrize(
    "document", list(_BAD_CHECKPOINTS.values()), ids=list(_BAD_CHECKPOINTS)
)
def test_a_malformed_checkpoint_is_refused_naming_the_file(
    tmp_path: Path, document: Any
) -> None:
    path = tmp_path / "checkpoint.json"
    if isinstance(document, bytes):
        path.write_bytes(document)
    else:
        path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="checkpoint.json"):
        AgentCheckpoint.load(path)
    agent = _Agent(WorkingMemory())
    with pytest.raises(ConfigurationError):
        agent.load_state(path)
    if not isinstance(document, bytes):
        with pytest.raises(ConfigurationError):
            agent.load_state(document)


def test_saving_a_message_whose_content_is_not_a_str_is_refused(
    tmp_path: Path,
) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="before")])
    before = (tmp_path / "s1.json").read_bytes()
    turns = [
        Message(role="user", content="fine"),
        Message(role="assistant", content=None),  # type: ignore[arg-type]
    ]
    with pytest.raises(ConfigurationError, match="message 1"):
        store.save("s1", turns)
    assert (tmp_path / "s1.json").read_bytes() == before


def test_a_read_only_mapping_document_loads_like_a_dict() -> None:
    document = _document(
        "s1",
        checkpoints=[
            {
                "version": 1,
                "history_length": 1,
                "checkpoint_id": "c",
                "created_at": _WHEN,
            }
        ],
    )
    assert SessionRecord.from_dict(
        MappingProxyType(document)
    ) == SessionRecord.from_dict(document)
    checkpoint = {
        "version": 1,
        "history_length": 2,
        "checkpoint_id": "c",
        "created_at": _WHEN,
    }
    assert AgentCheckpoint.from_dict(
        MappingProxyType(checkpoint)
    ) == AgentCheckpoint.from_dict(checkpoint)
    agent = _Agent(WorkingMemory())
    for message in _turns(3):
        agent.memory.add_message(message)
    agent.load_state(MappingProxyType(checkpoint))
    assert len(agent.memory.history) == 2


@dataclass(frozen=True)
class _MemberCheckpoint(AbstractCheckpoint):
    history_length: int
    checkpoint_id: str = "c"
    version: int = 1
    created_at: str = _WHEN
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {}

    @classmethod
    def from_dict(cls, data: Any) -> "_MemberCheckpoint":
        return cls(**data)

    def save(self, path: Any) -> Path:
        return Path(path)

    @classmethod
    def load(cls, path: Any) -> "_MemberCheckpoint":
        raise NotImplementedError


_UNREADABLE_CHECKPOINTS: dict[str, tuple[AbstractCheckpoint, str]] = {
    "negative-length": (AgentCheckpoint(history_length=-1), "negative"),
    "other-version": (AgentCheckpoint(history_length=1, version=7), "version"),
    "version-zero": (AgentCheckpoint(history_length=1, version=0), "version"),
    "id-not-a-str": (
        AgentCheckpoint(history_length=1, checkpoint_id=5),  # type: ignore[arg-type]
        "checkpoint_id",
    ),
    "foreign-negative-length": (_MemberCheckpoint(history_length=-5), "negative"),
}


@pytest.mark.parametrize(
    ("checkpoint", "named"),
    list(_UNREADABLE_CHECKPOINTS.values()),
    ids=list(_UNREADABLE_CHECKPOINTS),
)
def test_a_session_save_refuses_a_checkpoint_its_load_would_refuse(
    tmp_path: Path, checkpoint: AbstractCheckpoint, named: str
) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="before")])
    before = (tmp_path / "s1.json").read_bytes()
    with pytest.raises(ConfigurationError, match=named):
        store.save("s1", [], checkpoints=[checkpoint])
    assert (tmp_path / "s1.json").read_bytes() == before
    assert [m.content for m in store.load("s1").messages] == ["before"]


@pytest.mark.parametrize(
    ("checkpoint", "named"),
    [
        value
        for key, value in _UNREADABLE_CHECKPOINTS.items()
        if not key.startswith("foreign")
    ],
)
def test_a_checkpoint_save_refuses_what_its_load_would_refuse(
    tmp_path: Path, checkpoint: AgentCheckpoint, named: str
) -> None:
    path = tmp_path / "checkpoint.json"
    with pytest.raises(ConfigurationError, match=named):
        checkpoint.save(path)
    assert not path.exists()


def test_a_stored_negative_history_length_is_refused_as_negative() -> None:
    with pytest.raises(ConfigurationError, match="negative"):
        AgentCheckpoint.from_dict({"version": 1, "history_length": -3})
    with pytest.raises(ConfigurationError, match="negative"):
        AgentCheckpoint.from_dict({"position": -3})


class _DictSessionStore(AbstractSessionStore):
    """A minimal third-party store that keeps records in a dict."""

    def __init__(self) -> None:
        self.records: dict[str, SessionRecord] = {}

    def save(
        self,
        session_id: str,
        messages: Any,
        *,
        checkpoints: Any = (),
        metadata: Any = None,
        status: Any = None,
    ) -> SessionRecord:
        record = SessionRecord(
            session_id=session_id,
            messages=tuple(messages),
            checkpoints=tuple(
                AgentCheckpoint.from_dict(c.to_dict()) for c in checkpoints
            ),
            metadata=dict(metadata or {}),
        )
        self.records[session_id] = record
        return record

    def load(self, session_id: str) -> SessionRecord:
        return self.records[session_id]

    def exists(self, session_id: str) -> bool:
        return session_id in self.records

    def delete(self, session_id: str) -> None:
        self.records.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        return sorted(self.records)

    def save_agent(
        self,
        session_id: str,
        agent: BaseAgent,
        *,
        metadata: Any = None,
        status: Any = None,
    ) -> SessionRecord:
        return self.save(
            session_id,
            agent.memory.stored_history(),  # type: ignore[attr-defined]
            checkpoints=agent.checkpoints,
            metadata=metadata,
        )

    def restore_agent(self, session_id: str, agent: BaseAgent) -> SessionRecord:
        record = self.load(session_id)
        agent.memory.replace_history(list(record.messages))  # type: ignore[attr-defined]
        agent.replace_checkpoints(record.checkpoints)
        return record

    def search(self, query: str, *, limit: int | None = None) -> list:
        return []

    def recover_interrupted_sessions(self) -> list:
        return []


def test_a_third_party_session_store_restores_checkpoints_through_the_public_method() -> (
    None
):
    store = _DictSessionStore()
    source = _Agent(WorkingMemory())
    for message in _turns(4):
        source.memory.add_message(message)
    first = source.save_state()
    source.memory.add_message(Message(role="user", content="later"))
    second = source.save_state()
    store.save_agent("s1", source)

    target = _Agent(WorkingMemory())
    store.restore_agent("s1", target)

    assert [c.history_length for c in target.checkpoints] == [
        first.history_length,
        second.history_length,
    ]
    assert [m.content for m in target.memory.history][-1] == "later"


def test_replace_checkpoints_refuses_an_entry_that_is_not_a_checkpoint() -> None:
    agent = _Agent(WorkingMemory())
    agent.replace_checkpoints([AgentCheckpoint(history_length=0)])
    with pytest.raises(ConfigurationError, match="dict"):
        agent.replace_checkpoints([{"history_length": 1}])  # type: ignore[list-item]
    assert [c.history_length for c in agent.checkpoints] == [0]


def test_saving_over_a_file_that_fails_to_load_logs_a_warning_naming_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_bad(tmp_path, _BAD_DOCUMENTS["bogus-status"])
    store = JsonSessionStore(tmp_path)
    with caplog.at_level(logging.WARNING, logger="fairlib.core.session"):
        store.save("s1", [Message(role="user", content="fresh")])
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("s1.json" in text and "replaced" in text for text in warnings)


def test_saving_over_a_file_that_cannot_be_read_propagates_and_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="kept")])
    before = (tmp_path / "s1.json").read_bytes()

    def unreadable(fd: int, where: str) -> bytes:
        raise PermissionError(13, "Permission denied", where)

    import fairlib.core.persistence as persistence_module

    monkeypatch.setattr(persistence_module, "_read_capped", unreadable)
    with pytest.raises(PermissionError):
        store.save("s1", [Message(role="user", content="fresh")])
    monkeypatch.undo()
    assert (tmp_path / "s1.json").read_bytes() == before


def test_list_sessions_names_skipped_files_on_one_line_and_counts_past_twenty(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(tmp_path, "-bad name\nINJECT", _document("x"))
    for index in range(25):
        _write(tmp_path, f".hidden{index:02d}", _document("x"))
    caplog.set_level(logging.WARNING)

    assert JsonSessionStore(tmp_path).list_sessions() == []

    (text,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "\n" not in text
    assert "-bad name INJECT.json" in text
    assert "and 6 more" in text
