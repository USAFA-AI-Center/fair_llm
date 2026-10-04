"""Abstract session persistence and registry contracts."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional, Self

from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.message import Message

if TYPE_CHECKING:
    from fairlib.core.base_agent import BaseAgent
    from fairlib.core.session import SessionStatus


class AbstractSessionRecord(abc.ABC):
    """Versioned persisted session payload."""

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
    def from_dict(cls, data: Mapping[str, Any]) -> Self: ...


class AbstractSessionStore(abc.ABC):
    """Persistence layer for named agent sessions.

    A store persists record.to_dict(), checked as strict JSON data (a value
    JSON does not have is refused with ConfigurationError before anything is
    written), and returns SessionRecord.from_dict of what it stored from
    load. from_dict upgrades a record written by an older
    fairlib to the current version, so a store with its own backend inherits
    the upgrade and never calls it itself.
    """

    @abc.abstractmethod
    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AbstractCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: "SessionStatus",
    ) -> AbstractSessionRecord: ...

    @abc.abstractmethod
    def load(self, session_id: str) -> AbstractSessionRecord: ...

    @abc.abstractmethod
    def exists(self, session_id: str) -> bool: ...

    @abc.abstractmethod
    def delete(self, session_id: str) -> None: ...

    @abc.abstractmethod
    def list_sessions(self) -> list[str]: ...

    @abc.abstractmethod
    def save_agent(
        self,
        session_id: str,
        agent: "BaseAgent",
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: "SessionStatus",
    ) -> AbstractSessionRecord: ...

    @abc.abstractmethod
    def restore_agent(
        self, session_id: str, agent: "BaseAgent"
    ) -> AbstractSessionRecord: ...

    @abc.abstractmethod
    def search(
        self, query: str, *, limit: int | None = None
    ) -> list[AbstractSessionRecord]: ...

    @abc.abstractmethod
    def recover_interrupted_sessions(self) -> list[AbstractSessionRecord]: ...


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
]
