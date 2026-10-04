"""Lightweight agent checkpoints anchored to message-history positions.

A checkpoint records where in the agent's history to resume from, not the
messages themselves, so rewinding is a list truncation. Crash recovery that
needs message copies lives in the session store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Self
from uuid import uuid4

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.json_utils import plain_data
from fairlib.core.persistence import (
    json_document_text,
    read_json_document,
    strict_json_data,
    write_text_atomic,
)

CHECKPOINT_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class AgentCheckpoint(AbstractCheckpoint):
    """Versioned, JSON-serializable checkpoint for an agent instance."""

    history_length: int
    checkpoint_id: str = field(default_factory=lambda: uuid4().hex)
    version: int = CHECKPOINT_VERSION
    created_at: str = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the five fields as plain data; an enum member is written as its value.

        The metadata is converted with plain_data without expanding a
        dataclass, so save refuses a dataclass in it rather than writing its
        fields.
        """

        return {
            "history_length": self.history_length,
            "checkpoint_id": self.checkpoint_id,
            "version": self.version,
            "created_at": self.created_at,
            "metadata": plain_data(self.metadata, expand_dataclasses=False),
        }

    def save(self, path: str | Path) -> Path:
        """Write this checkpoint as strict, stable JSON, atomically, and return the path.

        Raises:
            ConfigurationError: When the metadata is not JSON data, naming
                the key path (see strict_json_data); nothing is written.
        """

        target = Path(path)
        text = json_document_text(strict_json_data(self.to_dict(), what="Checkpoint"))
        target.parent.mkdir(parents=True, exist_ok=True)
        return write_text_atomic(target, text)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Load the current checkpoint shape or migrate the version-0 shape.

        Version 0 is a bare {"position": N} mapping; its position becomes
        history_length and the record is stamped with the current version.
        """

        raw = dict(data)
        version = int(raw.get("version", 0))
        if version == 0:
            raw = {
                "version": CHECKPOINT_VERSION,
                "history_length": int(
                    raw.get("history_length", raw.get("position", 0))
                ),
                "checkpoint_id": str(raw.get("checkpoint_id", uuid4().hex)),
                "created_at": str(raw.get("created_at", _utc_now())),
                "metadata": dict(raw.get("metadata", {})),
            }
        elif version != CHECKPOINT_VERSION:
            raise ConfigurationError(f"Unsupported checkpoint version: {version}.")
        return cls(
            history_length=int(raw["history_length"]),
            checkpoint_id=str(raw.get("checkpoint_id", uuid4().hex)),
            version=int(raw.get("version", CHECKPOINT_VERSION)),
            created_at=str(raw.get("created_at", _utc_now())),
            metadata=dict(raw.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a checkpoint from disk (see read_json_document for what it refuses)."""

        return cls.from_dict(read_json_document(path, what="Checkpoint file"))


__all__ = ["AgentCheckpoint", "CHECKPOINT_VERSION"]
