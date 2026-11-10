# <NOT_REVIEWED>
# tests/modules/communication/test_in_memory_communicator.py
import pytest

from fairlib import CommunicatorCase, check_conformance
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import Message
from fairlib.modules.communication.in_memory_communicator import InMemoryCommunicator


@pytest.mark.asyncio
async def test_it_passes_the_communicator_suite():
    report = await check_conformance(CommunicatorCase(make=InMemoryCommunicator))
    assert report.ok, report.render()
    assert not report.not_observed


class TestInMemoryCommunicator:
    """What InMemoryCommunicator itself says beyond the rows of the suite."""

    def setup_method(self):
        self.communicator = InMemoryCommunicator()
        self.agent1_id = "agent_1"
        self.agent2_id = "agent_2"
        self.agent3_id = "agent_3"

    async def _register_all(self):
        for agent_id in (self.agent1_id, self.agent2_id, self.agent3_id):
            await self.communicator.aregister_agent(agent_id)

    @pytest.mark.asyncio
    async def test_a_new_communicator_holds_no_mail(self):
        assert await self.communicator.areceive_message(self.agent1_id) is None

    @pytest.mark.asyncio
    async def test_an_unregistered_recipient_is_refused_by_name(self):
        message = Message.user("to nobody")
        with pytest.raises(ConfigurationError, match=self.agent2_id):
            await self.communicator.asend_message(self.agent2_id, message)
        await self.communicator.aregister_agent(self.agent2_id)
        assert await self.communicator.areceive_message(self.agent2_id) is None

    @pytest.mark.asyncio
    async def test_a_receive_from_an_unregistered_agent_makes_no_recipient(self):
        assert await self.communicator.areceive_message(self.agent1_id) is None
        with pytest.raises(ConfigurationError):
            await self.communicator.asend_message(self.agent1_id, Message.user("x"))

    @pytest.mark.asyncio
    async def test_a_second_registration_keeps_waiting_mail(self):
        message = Message.user("waiting")
        await self.communicator.aregister_agent(self.agent1_id)
        await self.communicator.asend_message(self.agent1_id, message)
        await self.communicator.aregister_agent(self.agent1_id)
        assert await self.communicator.areceive_message(self.agent1_id) == message

    @pytest.mark.asyncio
    async def test_messages_come_back_oldest_first(self):
        await self.communicator.aregister_agent(self.agent1_id)
        sent = [Message.user(text) for text in ("first", "second", "third")]
        for message in sent:
            await self.communicator.asend_message(self.agent1_id, message)
        for message in sent:
            assert await self.communicator.areceive_message(self.agent1_id) == message
        assert await self.communicator.areceive_message(self.agent1_id) is None

    @pytest.mark.asyncio
    async def test_a_broadcast_skips_the_named_sender_and_reads_no_metadata(self):
        await self._register_all()
        message = Message.user("hello", metadata={"sender_id": self.agent2_id})
        await self.communicator.abroadcast(message, sender_id=self.agent1_id)
        assert await self.communicator.areceive_message(self.agent1_id) is None
        assert await self.communicator.areceive_message(self.agent2_id) == message
        assert await self.communicator.areceive_message(self.agent3_id) == message

    @pytest.mark.asyncio
    async def test_a_broadcast_from_an_unregistered_sender_reaches_every_agent(self):
        await self._register_all()
        message = Message.user("hello")
        await self.communicator.abroadcast(message, sender_id="outsider")
        for agent_id in (self.agent1_id, self.agent2_id, self.agent3_id):
            assert await self.communicator.areceive_message(agent_id) == message

    @pytest.mark.asyncio
    async def test_a_broadcast_with_nobody_registered_does_nothing(self):
        message = Message.user("to none")
        await self.communicator.abroadcast(message, sender_id=self.agent1_id)
        assert await self.communicator.areceive_message(self.agent2_id) is None

    @pytest.mark.asyncio
    async def test_direct_mail_and_a_broadcast_keep_each_recipients_order(self):
        await self._register_all()
        direct = Message.user("from 1 to 2")
        broadcast = Message.user("from 3 to all")
        await self.communicator.asend_message(self.agent2_id, direct)
        await self.communicator.abroadcast(broadcast, sender_id=self.agent3_id)
        assert await self.communicator.areceive_message(self.agent1_id) == broadcast
        assert await self.communicator.areceive_message(self.agent2_id) == direct
        assert await self.communicator.areceive_message(self.agent2_id) == broadcast
        assert await self.communicator.areceive_message(self.agent3_id) is None

    @pytest.mark.asyncio
    async def test_it_logs_no_sender_read_from_metadata(self, caplog):
        await self.communicator.aregister_agent(self.agent1_id)
        message = Message.user("x", metadata={"sender_id": "from_the_metadata"})
        with caplog.at_level("INFO"):
            await self.communicator.asend_message(self.agent1_id, message)
            await self.communicator.areceive_message(self.agent1_id)
            await self.communicator.abroadcast(message, sender_id="named_sender")
        assert "from_the_metadata" not in caplog.text
        assert "named_sender" in caplog.text
