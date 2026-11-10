# <NOT_REVIEWED>
# tests/modules/mal/conformance/test_openai_conformance.py

"""The OpenAIAdapter through the model adapter suite, on a fake SDK client."""

import asyncio
from typing import Any, Callable, List

import pytest

openai = pytest.importorskip("openai", reason="openai SDK not installed")

from fairlib.conformance import check_conformance
from fairlib.conformance.model_adapters import ModelAdapterCase, ModelScenario
from fairlib.core.chat_model import ChatModel
from fairlib.core.message import DoneReason, Message
from fairlib.modules.mal.openai_adapter import OpenAIAdapter
from tests.modules.mal.openai_fake import (
    KEY,
    REQUEST,
    chunk,
    completion,
    openai_adapter,
    played,
    status_error,
    streamed,
    usage,
)


def _reply_text(arguments: dict) -> str:
    """A reply that names the last turn, so a reply crossing to another call shows."""
    return f"ready: {arguments['messages'][-1]['content']}"


def _create(scenario: ModelScenario) -> Callable[..., Any]:
    hung: List[bool] = []

    async def create(**arguments: Any) -> Any:
        await asyncio.sleep(0)
        if scenario is ModelScenario.HANGS and not hung:
            hung.append(True)
            await asyncio.Event().wait()
        if scenario is ModelScenario.TRANSIENT_FAILURE:
            raise openai.APIConnectionError(request=REQUEST)
        if scenario is ModelScenario.AUTH_FAILURE:
            raise status_error(openai.AuthenticationError, 401, "invalid api key")
        if scenario is ModelScenario.CONTEXT_OVERFLOW:
            raise status_error(
                openai.BadRequestError,
                400,
                "This model's maximum context length is 128000 tokens.",
            )
        if scenario is ModelScenario.BILLED_REFUSAL:
            return completion(None, refusal="I cannot help with that.")
        if scenario is ModelScenario.CUT_OFF:
            return completion("cut", finish="length")
        if arguments.get("stream"):
            text = _reply_text(arguments)
            if scenario is ModelScenario.BILLED_STREAM_FAILURE:
                return played(
                    [
                        chunk(text, usage=usage(9, 1)),
                        openai.APIConnectionError(request=REQUEST),
                    ]
                )
            return streamed(text)
        return completion(_reply_text(arguments))

    return create


def _make(scenario: ModelScenario) -> OpenAIAdapter:
    return openai_adapter(_create(scenario))


def test_openai_adapter_conforms() -> None:
    report = asyncio.run(
        asyncio.wait_for(
            check_conformance(ModelAdapterCase(make=_make, credential=KEY)), 60
        )
    )
    assert report.ok, report.render()
    assert report.subject == "OpenAIAdapter", report.render()


def test_a_finish_with_no_reason_from_the_provider_states_other() -> None:
    async def create(**arguments: Any) -> Any:
        return completion("text", finish=None)

    reply = asyncio.run(
        asyncio.wait_for(
            ChatModel(openai_adapter(create)).ainvoke([Message.user("hi")]), 5
        )
    )
    assert reply.usage is not None
    assert reply.usage.done_reason is DoneReason.OTHER
    assert reply.usage.raw_done_reason is None
