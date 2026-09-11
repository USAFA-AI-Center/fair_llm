"""Session registry and JSON session store.

The store persists the actual messages for a named session so a fresh agent
can be rehydrated after a restart; checkpoints only record history positions.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Optional, Self
from urllib.parse import quote, unquote

from fairlib.core.base_agent import BaseAgent
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.session import (
    AbstractSessionRecord,
    AbstractSessionRegistry,
    AbstractSessionStore,
)
from fairlib.core.message import Message

SESSION_RECORD_VERSION = 2


class SessionStatus(str, Enum):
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "session_id": self.session_id,
            "status": self.status.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
            "messages": [m.to_dict() for m in self.messages],
            "checkpoints": [c.to_dict() for c in self.checkpoints],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        raw = dict(data)
        version = int(raw.get("version", 0))
        if version == 0:
            # Version 0 records may omit messages and checkpoints.
            raw["version"] = 1
            raw.setdefault("messages", [])
            raw.setdefault("checkpoints", [])
            raw.setdefault("metadata", {})
            raw.setdefault("created_at", _utc_now())
            raw.setdefault("updated_at", raw["created_at"])
            raw.setdefault("status", SessionStatus.IDLE.value)
        if version <= 1:
            raw["version"] = SESSION_RECORD_VERSION
            raw.setdefault("status", SessionStatus.IDLE.value)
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


class JsonSessionStore(AbstractSessionStore):
    """Small file-backed session store using one JSON file per session."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        # Percent-encode so distinct ids (e.g. userA/secret vs userA_secret)
        # never collapse onto one filename.
        if not session_id or not str(session_id).strip():
            raise ConfigurationError(
                "session_id must contain at least one safe character."
            )
        safe = quote(str(session_id), safe="")
        if not safe or safe in {".", ".."} or "/" in safe or "\\" in safe:
            raise ConfigurationError(
                "session_id must encode to a safe single path segment."
            )
        return self.directory / f"{safe}.json"

    def _atomic_write(self, path: Path, text: str) -> None:
        """Replace path via temp file + os.replace (crash-safe)."""
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=self.directory,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def save(
        self,
        session_id: str,
        messages: Iterable[Message],
        *,
        checkpoints: Iterable[AgentCheckpoint] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        status: SessionStatus = SessionStatus.IDLE,
    ) -> AbstractSessionRecord:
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
            checkpoints=tuple(checkpoints),
            metadata=dict(metadata or {}),
            status=existing_status,
            created_at=existing_created_at,
            updated_at=_utc_now(),
        )
        path = self._path(session_id)
        self._atomic_write(
            path,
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
        return sorted(unquote(path.stem) for path in self.directory.glob("*.json"))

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
                or needle in json.dumps(record.metadata, sort_keys=True).lower()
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
            self._atomic_write(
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
        return list(get_history())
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
