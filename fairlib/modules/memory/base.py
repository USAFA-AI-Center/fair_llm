# <NOT_REVIEWED>
# memory/base.py

from typing import List, Sequence

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.limits import exact_int, exact_isinstance, type_name
from fairlib.core.message import Message, current_request_index


class WorkingMemory(AbstractMemory):
    """
    Manages the short-term, in-context memory for an agent's reasoning loop.
    This is essentially the conversation history.
    """

    def __init__(self, max_size: int = 20):
        """Hold at most max_size messages.

        Raises:
            ConfigurationError: max_size is not a whole number of at least 2,
                the smallest window that holds the request of the turn in
                progress and the newest message after it.
        """
        self.history: List[Message] = []
        self.max_size: int = exact_int(max_size, "WorkingMemory max_size", minimum=2)

    def add_message(self, message: Message):
        """Adds a message to the history and trims if it exceeds max_size.

        Trimming drops the oldest messages but never the request of the turn
        in progress: it stays at the head of the kept window, followed by the
        newest messages.
        """
        self.history.append(message)
        if len(self.history) <= self.max_size:
            return
        request_at = current_request_index(self.history)
        newest_start = len(self.history) - self.max_size
        if request_at is None or request_at >= newest_start:
            self.history = self.history[newest_start:]
            return
        self.history = [self.history[request_at]] + self.history[newest_start + 1 :]

    def get_history(self) -> List[Message]:
        """Returns the current conversation history."""
        return self.history

    def stored_history(self) -> List[Message]:
        """Return a copy of the stored history."""
        return list(self.history)

    def replace_history(self, messages: Sequence[Message]) -> None:
        """Replace the stored history with messages, as given (no trimming)."""
        history = list(messages)
        for index, item in enumerate(history):
            if not exact_isinstance(item, Message):
                raise ConfigurationError(
                    f"replace_history entry {index} is {type_name(item)}, not a Message."
                )
        self.history = history

    def clear(self):
        """Clears the memory."""
        self.history = []
