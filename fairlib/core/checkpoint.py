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

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces._read_members import read_members
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance, exception_text, type_name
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

        Raises:
            ConfigurationError: When the checkpoint cannot be built from
                data: data is not a Mapping or cannot be read; the version is
                not an int (a bool included) or not 0 or the current one;
                history_length (position at version 0) is missing on a
                current-version checkpoint, not an int, or negative;
                checkpoint_id or created_at is not a str; or metadata is not
                an object.
        """

        if not exact_isinstance(data, Mapping):
            raise ConfigurationError(
                f"A checkpoint is {type_name(data)}, not an object."
            )
        try:
            raw = dict(data)
        except FairlibError:
            raise
        except Exception as exc:
            raise ConfigurationError(
                f"A checkpoint could not be read: {exception_text(exc)}"
            ) from exc
        version = raw.get("version", 0)
        if type(version) is not int:
            raise ConfigurationError(
                f"A checkpoint's version is {type_name(version)}, not an int."
            )
        if version == 0:
            length = raw.get("history_length", raw.get("position", 0))
        elif version == CHECKPOINT_VERSION:
            if "history_length" not in raw:
                raise ConfigurationError("A checkpoint has no history_length.")
            length = raw["history_length"]
        else:
            raise ConfigurationError(f"Unsupported checkpoint version: {version}.")
        if type(length) is not int or length < 0:
            raise ConfigurationError(
                "A checkpoint's history_length must be an int of at least 0; "
                f"got {type_name(length)}."
            )
        checkpoint_id = raw.get("checkpoint_id", uuid4().hex)
        created_at = raw.get("created_at", _utc_now())
        for name, value in (
            ("checkpoint_id", checkpoint_id),
            ("created_at", created_at),
        ):
            if type(value) is not str:
                raise ConfigurationError(
                    f"A checkpoint's {name} is {type_name(value)}, not a str."
                )
        metadata = raw.get("metadata", {})
        if not exact_isinstance(metadata, dict):
            raise ConfigurationError(
                f"A checkpoint's metadata is {type_name(metadata)}, not an object."
            )
        return cls(
            history_length=length,
            checkpoint_id=checkpoint_id,
            version=CHECKPOINT_VERSION,
            created_at=created_at,
            metadata=dict(metadata),
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a checkpoint from disk.

        Raises:
            ConfigurationError: Naming the file, when it is not valid UTF-8
                or JSON (see read_json_document) or the checkpoint cannot be
                built from it.
        """

        document = read_json_document(path, what="Checkpoint file")
        try:
            return cls.from_dict(document)
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Checkpoint file {path} holds no loadable checkpoint: "
                f"{exception_text(exc)}"
            ) from exc


def _agent_checkpoint_from_members(checkpoint: AbstractCheckpoint) -> AgentCheckpoint:
    """Rebuild a checkpoint fairlib did not build as an AgentCheckpoint, from its read members.

    The checkpoint's members are read once and checked as
    AbstractCheckpoint.checked_read_members checks them, its version must be
    the current one, and its metadata is copied as strict
    JSON data, so the result shares nothing with the caller's objects. Its
    to_dict is never called: the declared members are what it says.

    Raises:
        ConfigurationError: When a member is missing or mistyped, the
            version is another one, or the metadata is not JSON data.
    """
    members = read_members(AbstractCheckpoint, checkpoint)
    version = members["version"]
    if version != CHECKPOINT_VERSION:
        raise ConfigurationError(
            f"A {type_name(checkpoint)} checkpoint's version is {version}; "
            f"fairlib reads version {CHECKPOINT_VERSION}."
        )
    return AgentCheckpoint(
        history_length=members["history_length"],
        checkpoint_id=members["checkpoint_id"],
        version=version,
        created_at=members["created_at"],
        metadata=strict_json_data(members["metadata"], what="A checkpoint's metadata"),
    )


__all__ = ["AgentCheckpoint", "CHECKPOINT_VERSION"]
