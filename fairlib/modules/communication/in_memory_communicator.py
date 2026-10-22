# <NOT_REVIEWED>
# fairlib.modules.communication/in_memory_communicator.py

from collections import defaultdict
from typing import Dict, List, Optional

from fairlib.core.interfaces.communicator import AbstractCommunicator
from fairlib.core.log import get_logger
from fairlib.core.message import Message

logger = get_logger(__name__)


class InMemoryCommunicator(AbstractCommunicator):
    """
    An in-memory AbstractCommunicator for agents in one Python process.

    Each agent has a message queue (a list) keyed by its id; sending
    appends to the recipient's queue and receiving pops the oldest entry.
    """

    def __init__(self) -> None:
        self._message_queues: Dict[str, List[Message]] = defaultdict(list)
        self._registered_agents: List[str] = []

    def register_agent(self, agent_id: str) -> None:
        """Register an agent so broadcasts reach it."""
        if agent_id not in self._registered_agents:
            self._registered_agents.append(agent_id)

    def send_message(self, recipient_agent_id: str, message: Message) -> None:
        """Append a message to the recipient's queue."""
        sender_id = message.metadata.get("sender_id", "unknown")
        logger.info(
            f"COMMUNICATOR: Queuing message from {sender_id} to {recipient_agent_id}"
        )
        self._message_queues[recipient_agent_id].append(message)

    async def asend_message(self, recipient_agent_id: str, message: Message) -> None:
        """Async form of send_message."""
        self.send_message(recipient_agent_id, message)

    def receive_message(self, agent_id: str) -> Optional[Message]:
        """Pop and return the oldest message in the agent's queue, or None."""
        if self._message_queues[agent_id]:
            message = self._message_queues[agent_id].pop(0)
            sender_id = message.metadata.get("sender_id", "unknown")
            logger.info(
                f"COMMUNICATOR: Agent {agent_id} received message from {sender_id}"
            )
            return message
        return None

    async def areceive_message(self, agent_id: str) -> Optional[Message]:
        """Async form of receive_message."""
        return self.receive_message(agent_id)

    def broadcast(self, message: Message) -> None:
        """Send a message to every registered agent except the sender."""
        sender_id = message.metadata.get("sender_id", "unknown")
        logger.info(
            f"COMMUNICATOR: Broadcasting message from {sender_id} to all agents."
        )
        for agent_id in self._registered_agents:
            if agent_id != sender_id:
                self.send_message(agent_id, message)
