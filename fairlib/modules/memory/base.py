# <NOT_REVIEWED>
# memory/base.py

import uuid
from typing import List, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Message, Provenance
from fairlib.core.session_log import (
    SessionLog,
    TranscriptView,
    _fold_messages,
)
from fairlib.core.session_records import Commit, Reset
from fairlib.core.types import Taint
from fairlib.modules.memory.compactors import WindowCompactor, _window


def _commit_of(message: Message, taint: Taint = Taint.UNKNOWN) -> Commit:
    """The Commit that adds message as an outside caller hands it in.

    An observation, a correction and a user turn commit as themselves, and any
    other message as a step naming no call. A step that names no call reads at
    once, and an observation given a fresh id reads by the one orphan rule, after
    the assistant turn before it. Nothing says where the message came from, so
    its taint reads UNKNOWN unless the caller knows a stronger one.
    """
    if exact_isinstance(message, Message):
        if message.provenance is Provenance.OBSERVATION:
            return Commit(
                "observation", message, call_ids=(uuid.uuid4().hex,), taint=taint
            )
        if message.role == "user":
            if message.provenance is Provenance.CORRECTION:
                return Commit("correction", message, taint=taint)
            return Commit("user", message, taint=taint)
    return Commit("step", message, taint=taint)


class _LogView(AbstractMemory):
    """A memory that holds no list: a read folds the log, a write appends to it.

    session_log is the log the memory views. A SimpleAgent given the memory
    takes this log as its own, and points the memory at a log a runner sets on
    the agent. add_message, clear and replace_history write in process, since
    they are sync, so on a log opened on a store they are refused, typed, and
    the caller writes await session_log.append; an agent's loop appends to the
    log itself.
    """

    def __init__(self) -> None:
        self.session_log = SessionLog()
        # The last fold, keyed by the log and its position, so reads between
        # appends do not fold again.
        self._last_read: Tuple[Optional[SessionLog], int, Tuple[Message, ...]] = (
            None,
            -1,
            (),
        )

    @property
    def history(self) -> List[Message]:
        """The view now, a new list on every read."""
        log = self.session_log
        read_log, position, view = self._last_read
        if read_log is not log or position != log.position:
            view = _fold_messages(log.records)
            self._last_read = (log, log.position, view)
        return list(view)

    def add_message(self, message: Message) -> None:
        """Commit message to the log."""
        self.session_log._append_in_process([_commit_of(message)])

    def get_history(self) -> List[Message]:
        """Return the view now."""
        return self.history

    def stored_history(self) -> List[Message]:
        """Return the view now, which replace_history restores."""
        return self.history

    def replace_history(self, messages: Sequence[Message]) -> None:
        """Replace the view with messages: a Reset and their commits, in one append.

        It rewrites the same log, so each commit carries the stronger of
        UNKNOWN and the taint of the view it replaces, and the view is never
        less tainted than before; into an empty log the commits read UNKNOWN.
        clear is the fresh start.

        Raises:
            ConfigurationError: When an entry is not a Message; nothing is appended.
        """
        history = list(messages)
        for index, item in enumerate(history):
            if not exact_isinstance(item, Message):
                raise ConfigurationError(
                    f"replace_history entry {index} is {type_name(item)}, not a Message."
                )
        taint = max(Taint.UNKNOWN, TranscriptView(self.session_log).taint)
        self.session_log._append_in_process(
            [Reset(), *(_commit_of(message, taint) for message in history)]
        )

    def clear(self) -> None:
        """Empty the view: append a Reset."""
        self.session_log._append_in_process([Reset()])


class WorkingMemory(_LogView):
    """
    Manages the short-term, in-context memory for an agent's reasoning loop.
    This is essentially the conversation history.
    """

    def __init__(self, max_size: int = 20):
        """Hold a window of about max_size messages through a WindowCompactor.

        max_size is a target: a trim removes whole groups, a step with its
        observations among them, oldest first, and never the request of the
        turn in progress, a pinned group or the newest group, so a window too
        small for those reads over its size.

        Raises:
            ConfigurationError: max_size is not a whole number of at least 2.
        """
        super().__init__()
        self._window = WindowCompactor(max_size)

    @property
    def max_size(self) -> int:
        """The window's target size."""
        return self._window.max_size

    def add_message(self, message: Message):
        """Commit message to the log, then trim the view to the window."""
        super().add_message(message)
        trim = _window(TranscriptView(self.session_log).groups, self.max_size)
        if trim is not None:
            self.session_log._compact_in_process(trim, self._window.id)

    async def trim(self) -> None:
        """Ask the window for the trim the view is due, through SessionLog.compact."""
        await self.session_log.compact(self._window, TranscriptView(self.session_log))


async def _hold_window(memory: AbstractMemory) -> None:
    """Hold a WorkingMemory's window after an agent's loop appends to its log."""
    if exact_isinstance(memory, WorkingMemory):
        await memory.trim()
