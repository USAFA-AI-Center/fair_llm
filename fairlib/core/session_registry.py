# <NOT_REVIEWED>
"""SessionRegistry: what each session a store holds reads as, and the marks a host writes."""

from typing import List, Mapping, Optional, Tuple

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.sandbox import JsonValue
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import Status
from fairlib.core.types import SessionStatus

__all__ = ["SessionRegistry"]


class SessionRegistry:
    """The sessions one store holds, each read and marked through its log.

    A registry holds one AbstractSessionStore and no agent. Each member opens a
    SessionLog over the store for the session it names and reads the log's
    status or metadata, or appends a Status through that log, so every write
    the registry makes goes in under the store's position rule, as an agent's
    does. The registry is the one writer of a session's metadata (annotate),
    and it stands in for an agent that died (recover_interrupted); the agent
    itself writes the Status of its own run's start and end.

    Raises:
        ConfigurationError: When store is not an AbstractSessionStore.
    """

    def __init__(self, store: AbstractSessionStore) -> None:
        if not exact_isinstance(store, AbstractSessionStore):
            raise ConfigurationError(
                f"SessionRegistry takes an AbstractSessionStore; got {type_name(store)}."
            )
        self._store = store

    async def status(self, session_id: str) -> SessionStatus:
        """The status the session's log reads: its last Status in scope, IDLE with none.

        A session the store does not hold reads IDLE.
        """
        log = await SessionLog.open(self._store, session_id)
        return log.status

    async def metadata(self, session_id: str) -> Mapping[str, JsonValue]:
        """The metadata of the session's last Status in scope, empty with none."""
        log = await SessionLog.open(self._store, session_id)
        last = log.last_status
        return last.metadata if last is not None else {}

    async def annotate(
        self, session_id: str, metadata: Mapping[str, JsonValue]
    ) -> None:
        """Append a Status carrying metadata and the status the last Status holds.

        The session's status stands, a paused one's included; what changes is
        the metadata its last Status holds, which the store's search reads. A
        session with no Status is written with IDLE and the metadata.

        Raises:
            ConfigurationError: When metadata is not a JSON object, or the store
                refuses the write.
            PositionConflict: When another log wrote the session meanwhile.
        """
        log = await SessionLog.open(self._store, session_id)
        last = log.last_status
        held = last.status if last is not None else SessionStatus.IDLE
        await log.append([Status(held, metadata)])

    async def recover_interrupted(self) -> Tuple[str, ...]:
        """Mark each session left running as interrupted, and return its id.

        A session whose status reads RUNNING was left by a run that ended
        without writing its end: a host that died. Each gets a Status of
        INTERRUPTED appended, so its status reads interrupted and a second call
        returns none of them. A paused session reads PAUSED and is left as it
        stands. The ids come back
        sorted. A host calls this before any agent opens the store; a writer
        still alive elsewhere is refused typed at its next append.

        Raises:
            ConfigurationError: When the store refuses a record it holds or a
                write.
            PositionConflict: When another log wrote a session meanwhile.
        """
        marked: List[str] = []
        for session_id in await self._store.list_sessions():
            log = await SessionLog.open(self._store, session_id)
            if log.status is SessionStatus.RUNNING:
                await log.append([Status(SessionStatus.INTERRUPTED)])
                marked.append(session_id)
        return tuple(marked)

    async def list_sessions(
        self, *, status: Optional[SessionStatus] = None
    ) -> Tuple[str, ...]:
        """The ids the store holds, sorted; with status, those whose status reads it.

        Raises:
            ConfigurationError: When status is neither None nor a SessionStatus
                member.
        """
        if status is not None and not exact_isinstance(status, SessionStatus):
            raise ConfigurationError(
                "SessionRegistry.list_sessions takes a SessionStatus member or "
                f"None; got {type_name(status)}."
            )
        held = await self._store.list_sessions()
        if status is None:
            return tuple(held)
        matching: List[str] = []
        for session_id in held:
            log = await SessionLog.open(self._store, session_id)
            if log.status is status:
                matching.append(session_id)
        return tuple(matching)
