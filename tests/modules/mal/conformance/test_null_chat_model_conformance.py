# test_null_chat_model_conformance.py

"""The NullChatModel through the shared chat-model conformance suite."""

import asyncio

from fairlib.conformance import (
    ChatModelConformanceCase,
    acheck_chat_model_conformance,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Message
from fairlib.modules.mal.null_chat_model import NullChatModel


def test_null_chat_model_conforms():
    case = ChatModelConformanceCase(
        model=NullChatModel(),
        timeout_seconds=10,
    )
    report = asyncio.run(asyncio.wait_for(acheck_chat_model_conformance(case), 60))
    assert report.ok, report.render()


def test_null_chat_model_forwards_bus_and_token_estimate():
    """Wrapper must not drop the inner bus binding or token estimator."""

    class _Inner(AbstractChatModel):
        def __init__(self) -> None:
            self.bound = None

        def invoke(self, messages, **kwargs):
            return Message(role="assistant", content="x")

        async def ainvoke(self, messages, **kwargs):
            return Message(role="assistant", content="x")

        def stream(self, messages, **kwargs):
            yield Message(role="assistant", content="x")

        async def astream(self, messages, **kwargs):
            yield Message(role="assistant", content="x")

        def get_model_capabilities(self):
            return {}

        def describe_config(self) -> ModelDescription:
            return ModelDescription(
                adapter="Inner",
                model_name="inner",
                provider="test",
                adapter_kwargs={},
            )

        def estimate_token_count(self, text: str) -> int:
            del text
            return 999

        def bind_event_bus(self, bus) -> None:
            self.bound = bus

    inner = _Inner()
    wrapper = NullChatModel(inner)
    bus = AgentEventBus()
    wrapper.bind_event_bus(bus)
    assert inner.bound is bus
    assert wrapper.estimate_token_count("abcd") == 999
