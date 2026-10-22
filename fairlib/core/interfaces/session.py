# <NOT_REVIEWED>
"""Abstract session persistence and registry contracts."""

from __future__ import annotations

import abc
from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, Iterable, Mapping, Optional, Self

from typing_extensions import TypeVar

from fairlib.core.interfaces._read_members import checked_members
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.message import Message

if TYPE_CHECKING:
    from fairlib.core.base_agent import BaseAgent


class SessionStatus(Enum):
    """Lifecycle status for a persisted session."""

    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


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


class AbstractSessionStore(abc.ABC):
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
        agent: "BaseAgent",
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
        self, session_id: str, agent: "BaseAgent"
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


class AbstractSessionRegistry(abc.ABC):
    """Instance-scoped registry of active agents by session id."""

    @abc.abstractmethod
    def register(
        self, session_id: str, agent: "BaseAgent", *, recover: bool = False
    ) -> "BaseAgent": ...

    @abc.abstractmethod
    def get(self, session_id: str) -> Optional["BaseAgent"]: ...

    @abc.abstractmethod
    def unregister(self, session_id: str, *, persist: bool = True) -> None: ...

    @abc.abstractmethod
    def persist(
        self,
        session_id: str,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: "SessionStatus",
    ) -> AbstractSessionRecord: ...

    @abc.abstractmethod
    def recover(self, session_id: str, agent: "BaseAgent") -> AbstractSessionRecord: ...

    @abc.abstractmethod
    def list_active(self) -> list[str]: ...


__all__ = [
    "AbstractSessionRecord",
    "AbstractSessionRegistry",
    "AbstractSessionStore",
    "SessionStatus",
]
