# <NOT_REVIEWED>
"""The session record contract, its JSON store and the session registry.

The store persists the actual messages for a named session so a fresh agent
can be rehydrated after a restart; checkpoints only record history positions.
"""

from __future__ import annotations

import abc
import json
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Generic,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Optional,
    Self,
)

from typing_extensions import TypeVar

from fairlib.core.checkpoint import AgentCheckpoint, _agent_checkpoint_from_members
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces._read_members import checked_members
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance, exception_text, type_name
from fairlib.core.log import get_logger
from fairlib.core.message import _RETIRED_MESSAGE_KEYS, Message, Provenance
from fairlib.core.persistence import (
    checked_storage_id,
    is_storage_id,
    json_document_text,
    read_json_document,
    shown_file_names,
    strict_json_data,
    write_text_atomic,
)
from fairlib.core.types import SessionStatus

logger = get_logger(__name__)

SESSION_RECORD_VERSION = 4

# The version from which every system message opens the conversation.
_USER_ROLE_VERSION = 3

# Keys of a message's metadata at version 3 and older that fairlib wrote; a
# record at the current version holds them as ordinary caller keys.
_RETIRED_METADATA_KEYS = (
    "fairlib.observation",
    "fairlib.correction",
    "fairlib.re_grounded",
    "fairlib.summary",
    "fairlib.summary_body",
    "fairlib.worker_summary",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


CheckpointT = TypeVar(
    "CheckpointT",
    bound=AbstractCheckpoint,
    default=AbstractCheckpoint,
    covariant=True,
)


class AbstractSessionRecord(abc.ABC, Generic[CheckpointT]):
    """Versioned persisted session payload.

    The type argument is the checkpoint type the record holds; a bare
    AbstractSessionRecord holds AbstractCheckpoint. An implementation
    declares the read members below (a frozen dataclass with these fields
    does) and names its checkpoint type as the type argument. fairlib checks
    a record it receives with checked_read_members.
    """

    session_id: str
    """The id the record is stored under."""
    messages: tuple[Message, ...]
    """The stored history, oldest first."""
    checkpoints: tuple[CheckpointT, ...]
    """The agent's checkpoints, oldest first."""
    metadata: dict[str, Any]
    """The caller's data stored with the session, strict JSON data."""
    status: SessionStatus
    """The session's lifecycle status."""
    version: int
    """The record shape's version."""
    created_at: str
    """When the record was first saved, as ISO 8601 text."""
    updated_at: str
    """When the record was last saved, as ISO 8601 text."""

    @classmethod
    def checked_read_members(cls, value: object) -> "AbstractSessionRecord":
        """Return value, typed as AbstractSessionRecord, when it carries every read member.

        value must be an instance of AbstractSessionRecord with each declared
        member present and of its declared type, read by real type: an int
        member is exactly an int (a bool is refused), a str member exactly a
        str, a dict member a dict, a tuple member exactly a tuple, each message
        a Message and each checkpoint passing
        AbstractCheckpoint.checked_read_members. Each member is read once. Every
        fairlib seam that receives a session record it did not build calls this,
        and so does a store author receiving one.

        Raises:
            ConfigurationError: Naming the class and the member, when a
                member is missing, has another type, or its read raises (a
                FairlibError the read raises propagates).
        """
        return checked_members(AbstractSessionRecord, value)

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return the record as strict JSON data.

        The result holds only dict, list, str, int, float (finite), bool and
        None, with str keys and valid UTF-8 text, so a store writes it and
        reads it back equal; an enum member is written as its value. A store
        checks what it writes with fairlib.core.persistence.strict_json_data,
        which refuses anything else with ConfigurationError naming the key
        path.
        """

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Build a record from a stored document (any Mapping).

        A document the record cannot be built from - a missing field, an
        unknown status, a field of the wrong type - is refused with
        ConfigurationError.
        """


class AbstractSessionRecordStore(abc.ABC):
    """Persistence layer for named agent sessions.

    A store persists record.to_dict(), checked as strict JSON data (a value
    JSON does not have is refused with ConfigurationError before anything is
    written), and returns SessionRecord.from_dict of what it stored from
    load. from_dict upgrades a record written by an older fairlib to the
    current version, so a store with its own backend inherits the upgrade
    and never calls it itself.

    Session ids: every method that takes a session_id refuses one outside
    the id alphabet (fairlib.core.persistence.checked_storage_id: 1 to 128
    characters of A-Z a-z 0-9 _ . - not starting with a dot) with
    ConfigurationError before it touches storage, and a store never maps two
    ids to one stored record. A record a store returns carries the id it was
    stored under as its session_id.

    Stored records a store cannot use: a whole-store scan (list_sessions,
    search, recover_interrupted_sessions) skips a stored record whose id is
    outside the alphabet, and search and recover_interrupted_sessions skip
    one that fails to load, each with a warning naming it; one bad record
    never fails the scan. load of a record that cannot be built raises
    ConfigurationError naming it, and save over it replaces it.
    """

    @abc.abstractmethod
    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AbstractCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: Optional[SessionStatus] = None,
    ) -> AbstractSessionRecord:
        """Write the session and return its record.

        status None keeps the stored status (IDLE for a new record); every
        SessionStatus member, IDLE included, is written as given. A message
        whose role or content is not a str, a checkpoint the store cannot
        write and read back unchanged, and data that is not strict JSON are
        refused with ConfigurationError before anything is written.
        """

    @abc.abstractmethod
    def load(self, session_id: str) -> AbstractSessionRecord:
        """Return the stored record; ConfigurationError names one that cannot be built."""

    @abc.abstractmethod
    def exists(self, session_id: str) -> bool:
        """Whether a record is stored under session_id."""

    @abc.abstractmethod
    def delete(self, session_id: str) -> None:
        """Remove the stored record; a missing one is not an error."""

    @abc.abstractmethod
    def list_sessions(self) -> list[str]:
        """Return the stored session ids inside the id alphabet, sorted."""

    @abc.abstractmethod
    def save_agent(
        self,
        session_id: str,
        agent: "AbstractAgent",
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: Optional[SessionStatus] = None,
    ) -> AbstractSessionRecord:
        """Save the agent's stored history and checkpoints (status as in save).

        The history is read through the agent memory's stored_history, so a
        memory that does not implement it is refused with ConfigurationError.
        """

    @abc.abstractmethod
    def restore_agent(
        self, session_id: str, agent: "AbstractAgent"
    ) -> AbstractSessionRecord:
        """Replace the agent's history and checkpoints with the stored ones.

        The history is written through the agent memory's replace_history
        and the checkpoints through the agent's replace_checkpoints, so a
        store of any backend restores an agent through public methods alone.
        """

    @abc.abstractmethod
    def search(
        self, query: str, *, limit: int | None = None
    ) -> list[AbstractSessionRecord]:
        """Return the loadable records whose messages or metadata contain query."""

    @abc.abstractmethod
    def recover_interrupted_sessions(self) -> list[AbstractSessionRecord]:
        """Mark every RUNNING record INTERRUPTED and return each one rewritten.

        A record that cannot be rewritten (its data is refused, or the write
        fails) stays RUNNING, is named in a warning, and is not returned.
        """


@dataclass(frozen=True)
class SessionRecord(AbstractSessionRecord[AgentCheckpoint]):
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
            "metadata": plain_data(self.metadata, expand_dataclasses=False),
            "messages": [m.to_dict() for m in self.messages],
            "checkpoints": [c.to_dict() for c in self.checkpoints],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Load a stored record, upgrading one of an older version.

        Versions 0 to 3 load upgraded to the current version: at versions 0, 1
        and 2 every system message after the first non-system message becomes a
        user message (see _upgrade_legacy_messages), and at every older version
        a string content becomes one text block and the retired message and
        metadata keys are dropped (see _retired_message_keys_dropped). The
        record is written as the current version at the next save. A record at
        the current version holds blocks only: a string content and the retired
        keys tool_calls, name, tool_call_id and images are refused. A custom session
        store loads through this method, so it inherits the upgrade.

        Raises:
            ConfigurationError: When the record cannot be built from data:
                data is not a Mapping or cannot be read; session_id is
                missing; session_id, created_at or updated_at is not a str;
                status is not a str naming a SessionStatus member; messages
                or checkpoints is not a list of objects; metadata is not an
                object; a message or a checkpoint cannot be built; or the
                version is not an int (a bool included), is negative, or is
                above the current version.
        """
        raw = _document(data, "Session record")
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
            upgraded = 0
            messages = raw.get("messages", [])
            if version < _USER_ROLE_VERSION:
                messages, upgraded = _upgrade_legacy_messages(messages)
            if exact_isinstance(messages, list):
                messages = [_retired_message_keys_dropped(entry) for entry in messages]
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
        if "session_id" not in raw:
            raise ConfigurationError("A session record has no session_id.")
        now = _utc_now()
        session_id = _field_str(raw["session_id"], "session_id")
        created_at = _field_str(raw.get("created_at", now), "created_at")
        updated_at = _field_str(raw.get("updated_at", now), "updated_at")
        status_text = _field_str(raw.get("status", SessionStatus.IDLE.value), "status")
        try:
            status = SessionStatus(status_text)
        except ValueError as exc:
            raise ConfigurationError(
                f"A session record's status {status_text[:40]!r} names no "
                f"SessionStatus member ({', '.join(s.value for s in SessionStatus)})."
            ) from exc
        metadata = raw.get("metadata", {})
        if not exact_isinstance(metadata, dict):
            raise ConfigurationError(
                f"A session record's metadata is {type_name(metadata)}, not an object."
            )
        return cls(
            session_id=session_id,
            messages=tuple(
                Message.from_dict(m)
                for m in _entries(raw.get("messages", []), "messages")
            ),
            checkpoints=tuple(
                AgentCheckpoint.from_dict(c)
                for c in _entries(raw.get("checkpoints", []), "checkpoints")
            ),
            metadata=dict(metadata),
            status=status,
            version=SESSION_RECORD_VERSION,
            created_at=created_at,
            updated_at=updated_at,
        )


def _document(data: object, what: str) -> dict[str, Any]:
    """Read a stored document (any Mapping) once into a dict, refusing anything else."""
    if not exact_isinstance(data, Mapping):
        raise ConfigurationError(f"A {what} is {type_name(data)}, not an object.")
    try:
        return dict(data)
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"A {what} could not be read: {exception_text(exc)}"
        ) from exc


def _field_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise ConfigurationError(
            f"A session record's {name} is {type_name(value)}, not a str."
        )
    return value


def _entries(value: object, name: str) -> list[dict[str, Any]]:
    """Return a stored list whose entries are all objects, refusing anything else."""
    if not exact_isinstance(value, list):
        raise ConfigurationError(
            f"A session record's {name} is {type_name(value)}, not a list."
        )
    for index, entry in enumerate(value):
        if not exact_isinstance(entry, dict):
            raise ConfigurationError(
                f"A session record's {name}[{index}] is {type_name(entry)}, "
                "not an object."
            )
    return value


def _retired_message_keys_dropped(entry: Any) -> Any:
    """Return a version 3 or older message document in the current shape.

    A string content becomes one text block, and the retired keys tool_calls,
    images, name and tool_call_id are dropped unread, so an older turn's images
    and tool calls do not survive the load. name belongs to a tool result, and
    a name on another role no longer reaches a provider. An older tool turn is
    left without its call id, so tool_turn_violation refuses it, typed, when a
    request uses it. The retired metadata keys are dropped unread too, so an
    older turn's framework facts do not survive the load either. An entry that
    is not a dict, or whose content or metadata has another shape, keeps what
    it holds for Message.from_dict to judge.
    """
    if not exact_isinstance(entry, dict):
        return entry
    kept = {
        key: value for key, value in entry.items() if key not in _RETIRED_MESSAGE_KEYS
    }
    if type(kept.get("content")) is str:
        kept["content"] = [{"type": "text", "text": kept["content"]}]
    if exact_isinstance(kept.get("metadata"), dict):
        kept["metadata"] = {
            key: value
            for key, value in kept["metadata"].items()
            if key not in _RETIRED_METADATA_KEYS
        }
    return kept


def _upgrade_legacy_messages(messages: Any) -> tuple[Any, int]:
    """Return a version 2 or older message list with system turns placed, and how many turns changed.

    Every system message after the first non-system message becomes a user
    message with its metadata kept, and its provenance is written by position,
    the rule memory sanitation pairs observations by: it is an observation when
    it follows an assistant turn or an observation, and a correction otherwise.
    The upgrade is one message for one message, inspects no content, and
    changes nothing on a list already in the current shape. An entry that is
    not a dict with dict metadata is left as stored, for Message.from_dict to
    judge.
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
        previous = upgraded[-1] if upgraded else None
        before = previous if exact_isinstance(previous, dict) else {}
        role_before = before.get("role")
        origin_before = before.get("provenance")
        follows_a_turn = (type(role_before) is str and role_before == "assistant") or (
            type(origin_before) is str and origin_before == Provenance.OBSERVATION.value
        )
        provenance = Provenance.OBSERVATION if follows_a_turn else Provenance.CORRECTION
        upgraded.append(
            {
                **entry,
                "role": "user",
                "metadata": dict(metadata),
                "provenance": provenance.value,
            }
        )
        changed += 1
    return upgraded, changed


def _agent_memory(agent: AbstractAgent) -> AbstractMemory:
    """Return the agent's memory, refusing one that is not an AbstractMemory.

    Raises:
        ConfigurationError: When agent.memory is missing or is not an
            AbstractMemory, so its history cannot be read or replaced.
    """
    memory = getattr(agent, "memory", None)
    if not exact_isinstance(memory, AbstractMemory):
        raise ConfigurationError(
            f"agent.memory is {type_name(memory)}, not an AbstractMemory, so its "
            "history cannot be checkpointed, saved or restored."
        )
    return memory


def _stored_agent_history(agent: AbstractAgent) -> list[Message]:
    """Return the agent memory's stored_history, refusing a result that is not a list.

    Raises:
        ConfigurationError: When the memory is not an AbstractMemory, does
            not implement stored_history, or returns something else.
    """
    memory = _agent_memory(agent)
    history = memory.stored_history()
    if not exact_isinstance(history, list):
        raise ConfigurationError(
            f"{type_name(memory)}.stored_history returned {type_name(history)}; "
            "it returns a list of messages."
        )
    return history


class JsonSessionStore(AbstractSessionRecordStore):
    """Small file-backed session store using one JSON file per session.

    The file for a session is named by its id (see checked_storage_id), so a
    loaded record's session_id is always its file's stem. A file fairlib
    0.6.4 wrote may store an id other than its stem (that release named the
    file after a sanitized id): it loads under the stem, with a warning
    naming both, and its next save writes the stem. A *.json file whose stem
    is outside the id alphabet is left in place and skipped by
    list_sessions, search and recover_interrupted_sessions with a warning;
    rename it into the alphabet to load it. On a filesystem that ignores
    case, ids that differ only in case share a file.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        stem = checked_storage_id(session_id, what="session_id")
        return self.directory / f"{stem}.json"

    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AbstractCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: Optional[SessionStatus] = None,
    ) -> AbstractSessionRecord:
        """Write the session and return its record.

        Checkpoints are stored as AgentCheckpoint instances. A checkpoint that
        is not exactly an AgentCheckpoint is checked first: one the store cannot
        write and read back unchanged raises ConfigurationError before anything
        is written. status None keeps the stored status (IDLE for a new
        record, or when the stored file holds no loadable record and is
        replaced, with a warning naming it).

        Raises:
            ConfigurationError: For a refused id, status, checkpoint, message
                or data, before anything is written.
            OSError: When the stored file cannot be read or the new one
                cannot be written; the stored file is left as it was.
        """
        path = self._path(session_id)
        if status is not None and type(status) is not SessionStatus:
            raise ConfigurationError(
                f"status must be a SessionStatus or None, not {type_name(status)}."
            )
        stored_checkpoints = tuple(
            _agent_checkpoint_from_members(c) for c in checkpoints
        )
        created_at = _utc_now()
        stored_status = SessionStatus.IDLE
        if path.exists():
            try:
                existing = self._load_record(path)
                created_at = existing.created_at
                stored_status = existing.status
            except ConfigurationError as exc:
                # A file that holds no loadable record is replaced by a clean
                # record; one that cannot be read (OSError) is not evidence
                # of that, so the error propagates and the file stays.
                logger.warning(
                    "Session file %s holds no loadable record and is replaced: %s",
                    path,
                    exception_text(exc),
                )
                created_at = _utc_now()
        record = SessionRecord(
            session_id=path.stem,
            messages=tuple(messages),
            checkpoints=stored_checkpoints,
            metadata=dict(metadata or {}),
            status=stored_status if status is None else status,
            created_at=created_at,
            updated_at=_utc_now(),
        )
        write_text_atomic(path, _record_text(record))
        return record

    def load(self, session_id: str) -> AbstractSessionRecord:
        return self._load_record(self._path(session_id))

    def _load_record(self, path: Path) -> SessionRecord:
        """Load the record a file holds, under the file's stem.

        Raises:
            ConfigurationError: Naming the file, when it is not valid UTF-8
                or JSON, or the record cannot be built from it.
            OSError: When the file cannot be read.
        """
        document = read_json_document(path, what="Session file")
        try:
            record = SessionRecord.from_dict(document)
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Session file {path} holds no loadable record: {exception_text(exc)}"
            ) from exc
        if record.session_id != path.stem:
            logger.warning(
                "Session file %s stores the id %r; it loads as %r, and its next "
                "save writes that id.",
                path,
                record.session_id[:200],
                path.stem,
            )
            record = replace(record, session_id=path.stem)
        return record

    def exists(self, session_id: str) -> bool:
        return self._path(session_id).exists()

    def delete(self, session_id: str) -> None:
        try:
            self._path(session_id).unlink()
        except FileNotFoundError:
            pass

    def list_sessions(self) -> list[str]:
        """Return the ids of the stored sessions; a file outside the id alphabet is skipped."""
        stems: list[str] = []
        skipped: list[str] = []
        for path in sorted(self.directory.glob("*.json")):
            if is_storage_id(path.stem):
                stems.append(path.stem)
            else:
                skipped.append(path.name)
        if skipped:
            logger.warning(
                "Session store %s skips %d file(s) whose name is outside the "
                "session id alphabet (rename each into A-Z a-z 0-9 _ . -, not "
                "starting with a dot, to load it): %s",
                self.directory,
                len(skipped),
                shown_file_names(skipped),
            )
        return stems

    def _loadable_records(self) -> Iterator[tuple[Path, SessionRecord]]:
        """Yield every listed session that loads; one that fails is skipped with a warning."""
        for session_id in self.list_sessions():
            path = self.directory / f"{session_id}.json"
            try:
                record = self._load_record(path)
            except (ConfigurationError, OSError) as exc:
                logger.warning(
                    "Session file %s is skipped: %s", path, exception_text(exc)
                )
                continue
            yield path, record

    def save_agent(
        self,
        session_id: str,
        agent: AbstractAgent,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: Optional[SessionStatus] = None,
    ) -> AbstractSessionRecord:
        history = _read_agent_history(agent)
        return self.save(
            session_id,
            history,
            checkpoints=getattr(agent, "checkpoints", ()),
            metadata=metadata,
            status=status,
        )

    def restore_agent(
        self, session_id: str, agent: AbstractAgent
    ) -> AbstractSessionRecord:
        record = self._load_record(self._path(session_id))
        memory = _agent_memory(agent)
        replace_checkpoints = getattr(agent, "replace_checkpoints", None)
        if replace_checkpoints is None and record.checkpoints:
            raise ConfigurationError(
                f"Session {session_id!r} holds checkpoints, and {type_name(agent)} "
                "has no replace_checkpoints to restore them onto."
            )
        memory.replace_history(list(record.messages))
        if replace_checkpoints is not None:
            replace_checkpoints(record.checkpoints)
        return record

    def search(
        self, query: str, *, limit: int | None = None
    ) -> list[AbstractSessionRecord]:
        """Return sessions whose message content contains the query (case-insensitive)."""

        needle = query.strip().lower()
        if not needle:
            return []
        matches: list[AbstractSessionRecord] = []
        for _path, record in self._loadable_records():
            haystack = " ".join(m.text for m in record.messages).lower()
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
        """Mark every session still in RUNNING as INTERRUPTED and return the updated records.

        Each record is rewritten on its own: one whose data the writer
        refuses (NaN a 0.6.4 file held, for example) or whose write fails is
        left RUNNING, named in a warning and not returned, and the scan goes
        on.
        """

        recovered: list[AbstractSessionRecord] = []
        for path, record in self._loadable_records():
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
            try:
                write_text_atomic(path, _record_text(updated))
            except (ConfigurationError, OSError) as exc:
                logger.warning(
                    "Session file %s stays RUNNING: it could not be rewritten as "
                    "INTERRUPTED: %s",
                    path,
                    exception_text(exc),
                )
                continue
            recovered.append(updated)
        return recovered


def _record_text(record: SessionRecord) -> str:
    """Return the text a session file holds, refusing a record load would not read back.

    Raises:
        ConfigurationError: When a message is not a Message, its role is not
            a str, or the record's data is not strict JSON.
    """
    for index, message in enumerate(record.messages):
        if not exact_isinstance(message, Message):
            raise ConfigurationError(
                f"Session record message {index} is {type_name(message)}, not a Message."
            )
        if type(message.role) is not str:
            raise ConfigurationError(
                f"Session record message {index} has a role of type "
                f"{type_name(message.role)}; a stored message's role is a str."
            )
    return json_document_text(strict_json_data(record.to_dict(), what="Session record"))


class SessionRegistry:
    """Instance-scoped registry of active agents by session id."""

    def __init__(self, store: Optional[AbstractSessionRecordStore] = None) -> None:
        self.store = store
        self._agents: MutableMapping[str, AbstractAgent] = {}
        self._lock = threading.Lock()

    def register(
        self, session_id: str, agent: AbstractAgent, *, recover: bool = False
    ) -> AbstractAgent:
        with self._lock:
            self._agents[session_id] = agent
            if recover and self.store is not None and self.store.exists(session_id):
                self.store.restore_agent(session_id, agent)
            if self.store is not None:
                self.store.save_agent(session_id, agent, status=SessionStatus.RUNNING)
        return agent

    def get(self, session_id: str) -> Optional[AbstractAgent]:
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
        """Save the agent registered under session_id to the store.

        Raises:
            ConfigurationError: When the registry has no store, or no agent
                is registered under session_id.
        """
        if self.store is None:
            raise ConfigurationError(
                "SessionRegistry.persist requires a session store."
            )
        with self._lock:
            agent = self._agents.get(session_id)
            if agent is None:
                raise ConfigurationError(
                    "SessionRegistry.persist: no agent is registered under the "
                    f"session id {session_id!r}."
                )
            return self.store.save_agent(
                session_id, agent, metadata=metadata, status=status
            )

    def recover(self, session_id: str, agent: AbstractAgent) -> AbstractSessionRecord:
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


def _read_agent_history(agent: AbstractAgent) -> list[Message]:
    """Return the agent memory's stored history; an agent with no memory saves none."""
    if getattr(agent, "memory", None) is None:
        return []
    return list(_stored_agent_history(agent))


__all__ = [
    "JsonSessionStore",
    "SESSION_RECORD_VERSION",
    "SessionRecord",
    "SessionRegistry",
]
