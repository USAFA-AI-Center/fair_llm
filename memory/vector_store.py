from core.message import Message


class SimpleMemory:
    def __init__(self):
        self.history = []

    def append(self, message: Message):
        self.history.append(message)

    def get_context(self) -> list[Message]:
        # Return the full conversation history so far
        return self.history.copy()

    def clear(self):
        self.history = []
