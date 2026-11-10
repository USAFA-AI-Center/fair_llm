# <NOT_REVIEWED>
# fairlib/core/interfaces/communicator.py
import abc
from typing import Optional

from fairlib.core.message import Message


class AbstractCommunicator(abc.ABC):
    """
    An abstract interface for message passing between agents.

    Agents interact through this contract so a communication backbone
    (in-memory, networked, pub/sub) can be swapped without changing agent
    logic. Every member is async, and an implementation hands blocking work
    off the event loop. A delivered message holds the fields of the message
    sent; it need not be the same object. The recipient is an argument. A sender
    that wants to be known states itself in Message.metadata["sender_id"], which
    a communicator delivers and never routes on. fairlib.conformance.CommunicatorCase
    proves all of it.
    """

    @abc.abstractmethod
    async def aregister_agent(self, agent_id: str) -> None:
        """Make agent_id a recipient; registering it again changes nothing."""
        ...

    @abc.abstractmethod
    async def asend_message(self, recipient_agent_id: str, message: Message) -> None:
        """Queue message for a registered recipient; refuse any other with a FairlibError."""
        ...

    @abc.abstractmethod
    async def areceive_message(self, agent_id: str) -> Optional[Message]:
        """Return agent_id's oldest undelivered message, at most once, without waiting.

        With none to deliver, return None, whether or not agent_id is registered.
        """
        ...

    @abc.abstractmethod
    async def abroadcast(self, message: Message, *, sender_id: str) -> None:
        """Send message to every registered agent except sender_id, which need not be registered."""
        ...
