# <NOT_REVIEWED>
"""Abstract checkpoint contracts for agent history-position bookmarks."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Mapping, Self

from fairlib.core.interfaces._read_members import checked_members


class AbstractCheckpoint(abc.ABC):
    """Versioned bookmark anchored to an agent memory history position.

    An implementation declares the read members below (a frozen dataclass
    with these fields does), and to_dict returns their values. fairlib reads
    a checkpoint it did not build through these members, checked by
    checked_read_members, never through its to_dict. A member written as a
    property, or narrowed to another type, is a type error in the
    implementation.
    """

    history_length: int
    """How many history messages the checkpoint keeps; rewinding truncates to it."""
    checkpoint_id: str
    """The checkpoint's id."""
    version: int
    """The checkpoint shape's version."""
    created_at: str
    """When the checkpoint was taken, as ISO 8601 text."""
    metadata: dict[str, Any]
    """The caller's data stored with the checkpoint, strict JSON data."""

    @classmethod
    def checked_read_members(cls, value: object) -> "AbstractCheckpoint":
        """Return value, typed as AbstractCheckpoint, when it carries every read member.

        value must be an instance of AbstractCheckpoint with each declared
        member present and of its declared type, read by real type: an int
        member is exactly an int (a bool is refused), a str member exactly a
        str, a dict member a dict, a tuple member exactly a tuple. Each member
        is read once. Every fairlib seam that receives a checkpoint it did not
        build calls this, and so does a store author receiving one.

        Raises:
            ConfigurationError: Naming the class and the member, when a
                member is missing, has another type, or its read raises (a
                FairlibError the read raises propagates).
        """
        return checked_members(AbstractCheckpoint, value)

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return the checkpoint as strict JSON data.

        The result holds only dict, list, str, int, float (finite), bool and
        None, with str keys and valid UTF-8 text, so it writes and reads
        back equal; an enum member is written as its value. fairlib checks
        what it writes with fairlib.core.persistence.strict_json_data, which
        refuses anything else with ConfigurationError naming the key path.
        """

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Load a checkpoint from a mapping."""

    @abc.abstractmethod
    def save(self, path: str | Path) -> Path:
        """Persist this checkpoint and return the path written.

        The written data follows the to_dict rule; a value that breaks it is
        refused with ConfigurationError before anything is written.
        """

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str | Path) -> Self:
        """Load a checkpoint from disk."""


__all__ = ["AbstractCheckpoint"]
