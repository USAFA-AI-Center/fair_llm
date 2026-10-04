"""Session registry and JSON session store.

The store persists the actual messages for a named session so a fresh agent
can be rehydrated after a restart; checkpoints only record history positions.
"""

from __future__ import annotations

import itertools
import json
import math
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Optional, Self

from fairlib.core.base_agent import BaseAgent
from fairlib.core.checkpoint import CHECKPOINT_VERSION, AgentCheckpoint
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.session import (
    AbstractSessionRecord,
    AbstractSessionRegistry,
    AbstractSessionStore,
)
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance, exact_str, exception_text, type_name
from fairlib.core.log import get_logger
from fairlib.core.message import (
    CORRECTION_MARKER_KEY,
    FRAMEWORK_MARKER_KEYS,
    OBSERVATION_MARKER_KEY,
    Message,
)
from fairlib.core.persistence import write_text_atomic

logger = get_logger(__name__)

SESSION_RECORD_VERSION = 3
_CHECKPOINT_FIELDS = frozenset(
    {"version", "history_length", "checkpoint_id", "created_at", "metadata"}
)
_REQUIRED_CHECKPOINT_FIELDS = _CHECKPOINT_FIELDS - {"metadata"}


class SessionStatus(Enum):
    """Lifecycle status for a persisted session."""

    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class SessionRecord(AbstractSessionRecord):
    """Versioned on-disk session payload."""

    session_id: str
    messages: tuple[Message, ...] = ()
    checkpoints: tuple[AgentCheckpoint, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    status: SessionStatus = SessionStatus.IDLE
    version: int = SESSION_RECORD_VERSION
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        # A record in memory is always the current version: an older one is
        # upgraded by from_dict, never built directly.
        if type(self.version) is not int or self.version != SESSION_RECORD_VERSION:
            shown = (
                self.version if type(self.version) is int else type_name(self.version)
            )
            raise ConfigurationError(
                f"SessionRecord version must be {SESSION_RECORD_VERSION}; got {shown}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "session_id": self.session_id,
            "status": self.status.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": plain_data(self.metadata),
            "messages": [m.to_dict() for m in self.messages],
            "checkpoints": [c.to_dict() for c in self.checkpoints],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Load a stored record, upgrading one of an older version.

        Versions 0, 1 and 2 load upgraded to the current version: every
        system message after the first non-system message becomes a user
        message (see _upgrade_legacy_messages), and the record is written as
        the current version at the next save. A custom session store loads
        through this method, so it inherits the upgrade.

        Raises:
            ConfigurationError: When the version is not an int (a bool
                included), is negative, or is above the current version.
        """
        raw = dict(data)
        version = raw.get("version", 0)
        if type(version) is not int:
            raise ConfigurationError(
                f"Session record version must be an int; got {type_name(version)}."
            )
        if version < 0:
            raise ConfigurationError(
                f"Session record version {version} is negative; a stored "
                f"record carries a version from 0 to {SESSION_RECORD_VERSION}."
            )
        if version == 0:
            # Version 0 records may omit messages and checkpoints.
            raw["version"] = 1
            raw.setdefault("messages", [])
            raw.setdefault("checkpoints", [])
            raw.setdefault("metadata", {})
            raw.setdefault("created_at", _utc_now())
            raw.setdefault("updated_at", raw["created_at"])
            raw.setdefault("status", SessionStatus.IDLE.value)
        if version < SESSION_RECORD_VERSION:
            messages, upgraded = _upgrade_legacy_messages(raw.get("messages", []))
            raw["messages"] = messages
            raw["version"] = SESSION_RECORD_VERSION
            raw.setdefault("status", SessionStatus.IDLE.value)
            if upgraded:
                logger.info(
                    "session %r loaded from version %d: %d system turns after the "
                    "conversation began are user turns",
                    str(raw.get("session_id", "")),
                    version,
                    upgraded,
                )
        elif version != SESSION_RECORD_VERSION:
            raise ConfigurationError(f"Unsupported session record version: {version}.")
        status = SessionStatus(str(raw.get("status", SessionStatus.IDLE.value)))
        return cls(
            session_id=str(raw["session_id"]),
            messages=tuple(Message.from_dict(m) for m in raw.get("messages", [])),
            checkpoints=tuple(
                AgentCheckpoint.from_dict(c) for c in raw.get("checkpoints", [])
            ),
            metadata=dict(raw.get("metadata", {})),
            status=status,
            version=int(raw.get("version", SESSION_RECORD_VERSION)),
            created_at=str(raw.get("created_at", _utc_now())),
            updated_at=str(raw.get("updated_at", _utc_now())),
        )


def _upgrade_legacy_messages(messages: Any) -> tuple[Any, int]:
    """Return a version 2 or older message list in the current shape, and how many turns changed.

    Every system message after the first non-system message becomes a user
    message with its metadata kept. One that carries no framework marker is
    stamped by position, the rule memory sanitation pairs observations by: it
    is an observation (OBSERVATION_MARKER_KEY) when it follows an assistant
    turn or an observation, and a correction (CORRECTION_MARKER_KEY)
    otherwise. The upgrade is one message for one message, inspects no
    content, and changes nothing on a list already in the current shape. An
    entry that is not a dict with dict metadata is left as stored, for
    Message.from_dict to judge.
    """
    if not exact_isinstance(messages, list):
        return messages, 0
    upgraded: list[Any] = []
    changed = 0
    began = False
    for entry in messages:
        if not exact_isinstance(entry, dict):
            upgraded.append(entry)
            continue
        role = entry.get("role")
        is_system = type(role) is str and role == "system"
        if not is_system:
            began = True
            upgraded.append(entry)
            continue
        metadata = entry.get("metadata")
        if metadata is None:
            metadata = {}
        if not began or not exact_isinstance(metadata, dict):
            upgraded.append(entry)
            continue
        metadata = dict(metadata)
        if not any(metadata.get(key) is True for key in FRAMEWORK_MARKER_KEYS):
            previous = upgraded[-1] if upgraded else None
            previous_role = (
                previous.get("role") if exact_isinstance(previous, dict) else None
            )
            follows_a_turn = exact_isinstance(previous, dict) and (
                (type(previous_role) is str and previous_role == "assistant")
                or (
                    exact_isinstance(previous.get("metadata"), dict)
                    and previous["metadata"].get(OBSERVATION_MARKER_KEY) is True
                )
            )
            key = OBSERVATION_MARKER_KEY if follows_a_turn else CORRECTION_MARKER_KEY
            metadata[key] = True
        upgraded.append({**entry, "role": "user", "metadata": metadata})
        changed += 1
    return upgraded, changed


def _json_copy(value: object) -> Any:
    """Return value rebuilt from its real storage as plain JSON data.

    A checkpoint payload comes from a plugin, and a subclass of a JSON type
    can override the methods that would read it - items, iteration,
    rendering, equality, hashing - to describe content other than what it
    stores. The copy classifies each value by its real type and reads it
    through the base type's own methods (dict.items, list.copy,
    str.__str__, int.__int__, float.__float__), so none of the value's own
    methods runs and the result holds only exact dict, list, str, int,
    float, bool, and None. A subclass of one of those types is copied as
    the base value it stores. A list is copied as it stands at one moment,
    so the work stays bounded while another thread appends to it. Anything
    else, a dict key that is not a str, a float that is not finite, and two
    keys that store the same text are refused with ConfigurationError.
    """
    if value is None or exact_isinstance(value, bool):
        return value
    if exact_isinstance(value, str):
        return exact_str(value)
    if exact_isinstance(value, int):
        return int.__int__(value)
    if exact_isinstance(value, float):
        number = float.__float__(value)
        if not math.isfinite(number):
            raise ConfigurationError("A checkpoint payload's floats must be finite.")
        return number
    if exact_isinstance(value, list):
        return [_json_copy(item) for item in list.copy(value)]
    if exact_isinstance(value, dict):
        copied: dict[str, Any] = {}
        for key, item in dict.items(value):
            if not exact_isinstance(key, str):
                raise ConfigurationError(
                    f"A checkpoint payload's keys must be str, not {type_name(key)}."
                )
            copied[exact_str(key)] = _json_copy(item)
        if len(copied) != dict.__len__(value):
            raise ConfigurationError(
                "A checkpoint payload holds two keys that store the same text."
            )
        return copied
    raise ConfigurationError(
        f"A checkpoint payload holds {type_name(value)}, which is not plain JSON data."
    )


def _storable_checkpoint(checkpoint: AbstractCheckpoint) -> AgentCheckpoint:
    """Return checkpoint as an AgentCheckpoint for the store to write.

    An AgentCheckpoint passes through as it is. Any other checkpoint, an
    AgentCheckpoint subclass included, is rebuilt from its to_dict payload:
    the payload must carry the AgentCheckpoint fields with their exact types
    and the current version, metadata when present must be a dict, and the
    fields are copied with _json_copy, so the stored copy is exact JSON data
    that reads back equal, nothing in it is defaulted or coerced, and it
    shares nothing with the caller's objects. A fairlib error raised while
    the payload is read propagates; any other failure is a
    ConfigurationError, raised before the store writes anything.
    """
    if type(checkpoint) is AgentCheckpoint:
        return checkpoint
    try:
        payload = checkpoint.to_dict()
        if not exact_isinstance(payload, Mapping):
            raise ConfigurationError("A checkpoint's to_dict must return a mapping.")
        keys = list(itertools.islice(iter(payload), len(_CHECKPOINT_FIELDS) + 1))
        if len(keys) > len(_CHECKPOINT_FIELDS):
            raise ConfigurationError(
                "A checkpoint payload carries more fields than an AgentCheckpoint has."
            )
        copied = {key: payload[key] for key in keys}
        if not all(type(key) is str for key in copied):
            raise ConfigurationError("A checkpoint payload's field names must be str.")
        fields = set(copied)
        missing = sorted(_REQUIRED_CHECKPOINT_FIELDS - fields)
        unknown = sorted(fields - _CHECKPOINT_FIELDS)
        if missing or unknown:
            raise ConfigurationError(
                "A checkpoint payload must carry the AgentCheckpoint fields; "
                f"missing {missing}, unknown {unknown}."
            )
        version = copied["version"]
        if type(version) is not int or version != CHECKPOINT_VERSION:
            raise ConfigurationError(
                f"A checkpoint payload's version must be the int {CHECKPOINT_VERSION}."
            )
        if type(copied["history_length"]) is not int:
            raise ConfigurationError(
                "A checkpoint payload's history_length must be an int."
            )
        if type(copied["checkpoint_id"]) is not str:
            raise ConfigurationError(
                "A checkpoint payload's checkpoint_id must be a str."
            )
        if type(copied["created_at"]) is not str:
            raise ConfigurationError("A checkpoint payload's created_at must be a str.")
        metadata = copied.get("metadata", {})
        if not exact_isinstance(metadata, dict):
            raise ConfigurationError("A checkpoint payload's metadata must be a dict.")
        stored = _json_copy({**copied, "metadata": metadata})
        # The copy holds exact JSON types only, so it reads back equal; the
        # encoder still refuses an int too long to write as decimal text.
        json.dumps(stored, allow_nan=False)
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"A checkpoint payload could not be stored: {exception_text(exc)}"
        ) from exc
    return AgentCheckpoint(
        history_length=stored["history_length"],
        checkpoint_id=stored["checkpoint_id"],
        version=stored["version"],
        created_at=stored["created_at"],
        metadata=stored["metadata"],
    )


class JsonSessionStore(AbstractSessionStore):
    """Small file-backed session store using one JSON file per session."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe = "".join(
            ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in session_id
        )
        if not safe:
            raise ConfigurationError(
                "session_id must contain at least one safe character."
            )
        return self.directory / f"{safe}.json"

    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AbstractCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: SessionStatus = SessionStatus.IDLE,
    ) -> AbstractSessionRecord:
        """Write the session and return its record.

        Checkpoints are stored as AgentCheckpoint instances. A checkpoint that
        is not exactly an AgentCheckpoint is checked first: one the store cannot
        write and read back unchanged raises ConfigurationError before anything
        is written.
        """
        stored_checkpoints = tuple(_storable_checkpoint(c) for c in checkpoints)
        existing_created_at = _utc_now()
        existing_status = status
        if self.exists(session_id):
            try:
                existing = self._load_record(session_id)
                existing_created_at = existing.created_at
                if status == SessionStatus.IDLE:
                    existing_status = existing.status
            except Exception:
                # A corrupt existing file does not block writing a clean replacement.
                existing_created_at = _utc_now()
        record = SessionRecord(
            session_id=session_id,
            messages=tuple(messages),
            checkpoints=stored_checkpoints,
            metadata=dict(metadata or {}),
            status=existing_status,
            created_at=existing_created_at,
            updated_at=_utc_now(),
        )
        write_text_atomic(
            self._path(session_id),
            json.dumps(record.to_dict(), indent=2, sort_keys=True),
        )
        return record

    def load(self, session_id: str) -> AbstractSessionRecord:
        return self._load_record(session_id)

    def _load_record(self, session_id: str) -> SessionRecord:
        """Load with the concrete SessionRecord type for internal field access."""

        return SessionRecord.from_dict(
            json.loads(self._path(session_id).read_text(encoding="utf-8"))
        )

    def exists(self, session_id: str) -> bool:
        return self._path(session_id).exists()

    def delete(self, session_id: str) -> None:
        try:
            self._path(session_id).unlink()
        except FileNotFoundError:
            pass

    def list_sessions(self) -> list[str]:
        return sorted(path.stem for path in self.directory.glob("*.json"))

    def save_agent(
        self,
        session_id: str,
        agent: BaseAgent,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: SessionStatus = SessionStatus.IDLE,
    ) -> AbstractSessionRecord:
        history = _read_agent_history(agent)
        checkpoints = tuple(getattr(agent, "_checkpoints", ()))
        return self.save(
            session_id,
            history,
            checkpoints=checkpoints,
            metadata=metadata,
            status=status,
        )

    def restore_agent(self, session_id: str, agent: BaseAgent) -> AbstractSessionRecord:
        record = self._load_record(session_id)
        _replace_agent_history(agent, list(record.messages))
        if hasattr(agent, "_checkpoints"):
            setattr(agent, "_checkpoints", list(record.checkpoints))
        return record

    def search(
        self, query: str, *, limit: int | None = None
    ) -> list[AbstractSessionRecord]:
        """Return sessions whose message content contains the query (case-insensitive)."""

        needle = query.strip().lower()
        if not needle:
            return []
        matches: list[AbstractSessionRecord] = []
        for session_id in self.list_sessions():
            record = self._load_record(session_id)
            haystack = " ".join(m.content for m in record.messages).lower()
            if (
                needle in haystack
                or needle
                in json.dumps(plain_data(record.metadata), sort_keys=True).lower()
            ):
                matches.append(record)
        if limit is not None:
            return matches[:limit]
        return matches

    def recover_interrupted_sessions(self) -> list[AbstractSessionRecord]:
        """Mark every session still in RUNNING as INTERRUPTED and return the updated records."""

        recovered: list[AbstractSessionRecord] = []
        for session_id in self.list_sessions():
            record = self._load_record(session_id)
            if record.status != SessionStatus.RUNNING:
                continue
            updated = SessionRecord(
                session_id=record.session_id,
                messages=record.messages,
                checkpoints=record.checkpoints,
                metadata=dict(record.metadata),
                status=SessionStatus.INTERRUPTED,
                created_at=record.created_at,
                updated_at=_utc_now(),
            )
            write_text_atomic(
                self._path(session_id),
                json.dumps(updated.to_dict(), indent=2, sort_keys=True),
            )
            recovered.append(updated)
        return recovered


class SessionRegistry(AbstractSessionRegistry):
    """Instance-scoped registry of active agents by session id."""

    def __init__(self, store: Optional[AbstractSessionStore] = None) -> None:
        self.store = store
        self._agents: MutableMapping[str, BaseAgent] = {}
        self._lock = threading.Lock()

    def register(
        self, session_id: str, agent: BaseAgent, *, recover: bool = False
    ) -> BaseAgent:
        with self._lock:
            self._agents[session_id] = agent
            if recover and self.store is not None and self.store.exists(session_id):
                self.store.restore_agent(session_id, agent)
            if self.store is not None:
                self.store.save_agent(session_id, agent, status=SessionStatus.RUNNING)
        return agent

    def get(self, session_id: str) -> Optional[BaseAgent]:
        with self._lock:
            return self._agents.get(session_id)

    def unregister(self, session_id: str, *, persist: bool = True) -> None:
        with self._lock:
            agent = self._agents.pop(session_id, None)
            if persist and agent is not None and self.store is not None:
                self.store.save_agent(session_id, agent, status=SessionStatus.COMPLETED)

    def persist(
        self,
        session_id: str,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: SessionStatus = SessionStatus.RUNNING,
    ) -> AbstractSessionRecord:
        if self.store is None:
            raise ConfigurationError(
                "SessionRegistry.persist requires a session store."
            )
        with self._lock:
            agent = self._agents[session_id]
            return self.store.save_agent(
                session_id, agent, metadata=metadata, status=status
            )

    def recover(self, session_id: str, agent: BaseAgent) -> AbstractSessionRecord:
        if self.store is None:
            raise ConfigurationError(
                "SessionRegistry.recover requires a session store."
            )
        with self._lock:
            self._agents[session_id] = agent
            return self.store.restore_agent(session_id, agent)

    def list_active(self) -> list[str]:
        with self._lock:
            return sorted(self._agents)


def _read_agent_history(agent: BaseAgent) -> list[Message]:
    memory = getattr(agent, "memory", None)
    if memory is None:
        return []
    history = getattr(memory, "history", None)
    if isinstance(history, list):
        return list(history)
    get_history = getattr(memory, "get_history", None)
    if callable(get_history):
        messages = get_history()
        if not isinstance(messages, Iterable):
            raise ConfigurationError(
                "agent.memory.get_history() returned a "
                f"{type_name(messages)}, which holds no messages to save."
            )
        return list(messages)
    return []


def _replace_agent_history(agent: BaseAgent, messages: list[Message]) -> None:
    memory = getattr(agent, "memory", None)
    if memory is None:
        raise ConfigurationError("agent has no memory attribute to restore.")
    if hasattr(memory, "history"):
        memory.history = list(messages)
        return
    raise ConfigurationError("agent.memory does not expose a mutable history list.")


__all__ = [
    "JsonSessionStore",
    "SESSION_RECORD_VERSION",
    "SessionRecord",
    "SessionRegistry",
    "SessionStatus",
]
