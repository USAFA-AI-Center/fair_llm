"""Abstract session persistence and registry contracts."""

from __future__ import annotations

import abc
from typing import Any, Iterable, Mapping, Optional, TYPE_CHECKING

from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.message import Message

if TYPE_CHECKING:
    from fairlib.core.base_agent import BaseAgent
    from fairlib.core.session import SessionStatus


class AbstractSessionRecord(abc.ABC):
    """Versioned persisted session payload."""

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        ...

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AbstractSessionRecord":
        ...


class AbstractSessionStore(abc.ABC):
    """Persistence layer for named agent sessions."""

    @abc.abstractmethod
    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AbstractCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: "SessionStatus",
    ) -> AbstractSessionRecord:
        ...

    @abc.abstractmethod
    def load(self, session_id: str) -> AbstractSessionRecord:
        ...

    @abc.abstractmethod
    def exists(self, session_id: str) -> bool:
        ...

    @abc.abstractmethod
    def delete(self, session_id: str) -> None:
        ...

    @abc.abstractmethod
    def list_sessions(self) -> list[str]:
        ...

    @abc.abstractmethod
    def save_agent(
        self,
        session_id: str,
        agent: "BaseAgent",
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: "SessionStatus",
    ) -> AbstractSessionRecord:
        ...

    @abc.abstractmethod
    def restore_agent(self, session_id: str, agent: "BaseAgent") -> AbstractSessionRecord:
        ...

    @abc.abstractmethod
    def search(self, query: str, *, limit: int | None = None) -> list[AbstractSessionRecord]:
        ...

    @abc.abstractmethod
    def recover_interrupted_sessions(self) -> list[AbstractSessionRecord]:
        ...


class AbstractSessionRegistry(abc.ABC):
    """Instance-scoped registry of active agents by session id."""

    @abc.abstractmethod
    def register(self, session_id: str, agent: "BaseAgent", *, recover: bool = False) -> "BaseAgent":
        ...

    @abc.abstractmethod
    def get(self, session_id: str) -> Optional["BaseAgent"]:
        ...

    @abc.abstractmethod
    def unregister(self, session_id: str, *, persist: bool = True) -> None:
        ...

    @abc.abstractmethod
    def persist(
        self,
        session_id: str,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        status: "SessionStatus",
    ) -> AbstractSessionRecord:
        ...

    @abc.abstractmethod
    def recover(self, session_id: str, agent: "BaseAgent") -> AbstractSessionRecord:
        ...

    @abc.abstractmethod
    def list_active(self) -> list[str]:
        ...


__all__ = [
    "AbstractSessionRecord",
    "AbstractSessionRegistry",
    "AbstractSessionStore",
]
