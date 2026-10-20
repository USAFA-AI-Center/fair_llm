# <NOT_REVIEWED>
import abc
from typing import Optional

from fairlib.core.message import Message


class AbstractCommunicator(abc.ABC):
    """
    An abstract interface for message passing between agents.

    Agents interact through this contract so a communication backbone
    (in-memory, networked, pub/sub) can be swapped without changing agent
    logic.
    """

    @abc.abstractmethod
    def send_message(self, recipient_agent_id: str, message: Message) -> None:
        """Sends a message to a specific agent."""
        ...

    @abc.abstractmethod
    async def asend_message(self, recipient_agent_id: str, message: Message) -> None:
        """Asynchronously sends a message to a specific agent."""
        ...

    @abc.abstractmethod
    def receive_message(self, agent_id: str) -> Optional[Message]:
        """Receives the next available message for a specific agent."""
        ...

    @abc.abstractmethod
    async def areceive_message(self, agent_id: str) -> Optional[Message]:
        """Asynchronously receives the next available message for a specific agent."""
        ...

    @abc.abstractmethod
    def broadcast(self, message: Message) -> None:
        """Sends a message to all agents in the system."""
        ...
