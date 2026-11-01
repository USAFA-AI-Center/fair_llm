# <NOT_REVIEWED>
# test_openai_conformance.py

"""The OpenAIAdapter through the model adapter suite, on a fake SDK client."""

import asyncio
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, List, Optional

import pytest

openai = pytest.importorskip("openai", reason="openai SDK not installed")
import httpx

from fairlib.conformance import check_conformance
from fairlib.conformance.model_adapters import ModelAdapterCase, ModelScenario
from fairlib.core.chat_model import ChatModel
from fairlib.core.message import DoneReason, Message
from fairlib.modules.mal.openai_adapter import OpenAIAdapter
from tests.modules.mal.adapter_access import use_client

_KEY = "conformance-key"
_REQUEST = httpx.Request("POST", "https://api.openai.invalid/v1/chat/completions")


def _status_error(kind: Any, status: int, text: str) -> Exception:
    return kind(text, response=httpx.Response(status, request=_REQUEST), body=None)


def _usage(prompt: int, completion: int) -> SimpleNamespace:
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def _completion(
    text: Optional[str], finish: Optional[str] = "stop", refusal: Optional[str] = None
) -> SimpleNamespace:
    message = SimpleNamespace(content=text, refusal=refusal)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=_usage(9, 2),
        model="gpt-conformance",
    )


def _chunk(
    text: Optional[str] = None,
    finish: Optional[str] = None,
    usage: Optional[SimpleNamespace] = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(content=text, refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        usage=usage,
        model="gpt-conformance",
    )


async def _played(chunks: List[Any]) -> AsyncIterator[Any]:
    """The chunks in order, with an exception raised where it stands."""
    for chunk in chunks:
        await asyncio.sleep(0)
        if isinstance(chunk, Exception):
            raise chunk
        yield chunk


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
            raise openai.APIConnectionError(request=_REQUEST)
        if scenario is ModelScenario.AUTH_FAILURE:
            raise _status_error(openai.AuthenticationError, 401, "invalid api key")
        if scenario is ModelScenario.CONTEXT_OVERFLOW:
            raise _status_error(
                openai.BadRequestError,
                400,
                "This model's maximum context length is 128000 tokens.",
            )
        if scenario is ModelScenario.BILLED_REFUSAL:
            return _completion(None, refusal="I cannot help with that.")
        if scenario is ModelScenario.CUT_OFF:
            return _completion("cut", finish="length")
        if arguments.get("stream"):
            text = _reply_text(arguments)
            if scenario is ModelScenario.BILLED_STREAM_FAILURE:
                return _played(
                    [
                        _chunk(text, usage=_usage(9, 1)),
                        openai.APIConnectionError(request=_REQUEST),
                    ]
                )
            return _played(
                [
                    _chunk(text[:3]),
                    _chunk(text[3:], finish="stop"),
                    SimpleNamespace(
                        choices=[], usage=_usage(9, 2), model="gpt-conformance"
                    ),
                ]
            )
        return _completion(_reply_text(arguments))

    return create


def _adapter(create: Callable[..., Any]) -> OpenAIAdapter:
    adapter = OpenAIAdapter(api_key=_KEY, model_name="gpt-4o")
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    use_client(adapter, client)
    return adapter


def _make(scenario: ModelScenario) -> OpenAIAdapter:
    return _adapter(_create(scenario))


def test_openai_adapter_conforms() -> None:
    report = asyncio.run(
        asyncio.wait_for(
            check_conformance(ModelAdapterCase(make=_make, credential=_KEY)), 60
        )
    )
    assert report.ok, report.render()
    assert report.subject == "OpenAIAdapter", report.render()


def test_a_finish_with_no_reason_from_the_provider_states_other() -> None:
    async def create(**arguments: Any) -> Any:
        return _completion("text", finish=None)

    reply = asyncio.run(
        asyncio.wait_for(ChatModel(_adapter(create)).ainvoke([Message.user("hi")]), 5)
    )
    assert reply.usage is not None
    assert reply.usage.done_reason is DoneReason.OTHER
    assert reply.usage.raw_done_reason is None
