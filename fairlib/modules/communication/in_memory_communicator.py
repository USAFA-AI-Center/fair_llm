# <NOT_REVIEWED>
# fairlib.modules.communication/in_memory_communicator.py

from collections import deque
from typing import Deque, Dict, Optional

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.communicator import AbstractCommunicator
from fairlib.core.log import get_logger
from fairlib.core.message import Message

logger = get_logger(__name__)


class InMemoryCommunicator(AbstractCommunicator):
    """
    An in-memory AbstractCommunicator for agents in one Python process.

    Each registered agent has a message queue keyed by its id; sending
    appends to the recipient's queue and receiving takes the oldest entry.
    """

    def __init__(self) -> None:
        self._message_queues: Dict[str, Deque[Message]] = {}

    async def aregister_agent(self, agent_id: str) -> None:
        """Give the agent a queue, keeping the one it already has."""
        self._message_queues.setdefault(agent_id, deque())

    async def asend_message(self, recipient_agent_id: str, message: Message) -> None:
        """Append a message to the recipient's queue.

        Raises:
            ConfigurationError: When the recipient is not registered.
        """
        queue = self._message_queues.get(recipient_agent_id)
        if queue is None:
            raise ConfigurationError(
                f"InMemoryCommunicator: no agent {recipient_agent_id!r} is registered "
                "to receive this message."
            )
        logger.info("COMMUNICATOR: Queuing message to %s", recipient_agent_id)
        queue.append(message)

    async def areceive_message(self, agent_id: str) -> Optional[Message]:
        """Take the oldest message in the agent's queue, or None when it holds none."""
        queue = self._message_queues.get(agent_id)
        if not queue:
            return None
        logger.info("COMMUNICATOR: Agent %s received a message", agent_id)
        return queue.popleft()

    async def abroadcast(self, message: Message, *, sender_id: str) -> None:
        """Append a message to the queue of every registered agent except the sender."""
        logger.info("COMMUNICATOR: Broadcasting message from %s", sender_id)
        for agent_id, queue in self._message_queues.items():
            if agent_id != sender_id:
                queue.append(message)
