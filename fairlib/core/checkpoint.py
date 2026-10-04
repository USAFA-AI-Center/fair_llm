"""Lightweight agent checkpoints anchored to message-history positions.

A checkpoint records where in the agent's history to resume from, not the
messages themselves, so rewinding is a list truncation. Crash recovery that
needs message copies lives in the session store.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Self
from uuid import uuid4

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.json_utils import plain_data
from fairlib.core.persistence import write_text_atomic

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
        """Return a JSON-serializable representation; an enum member is written as its value."""

        return plain_data(self)

    def save(self, path: str | Path) -> Path:
        """Write this checkpoint as stable JSON, atomically, and return the path."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return write_text_atomic(
            target, json.dumps(self.to_dict(), indent=2, sort_keys=True)
        )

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
        """Read a checkpoint from disk."""

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = ["AgentCheckpoint", "CHECKPOINT_VERSION"]
