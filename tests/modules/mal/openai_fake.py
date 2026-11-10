# <NOT_REVIEWED>
# tests/modules/mal/openai_fake.py
"""The replies, stream chunks and status errors of a fake openai SDK client, and an OpenAIAdapter that calls through one."""

import asyncio
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, List, Optional

import httpx

from fairlib.modules.mal.openai_adapter import OpenAIAdapter
from tests.modules.mal.adapter_access import use_client

KEY = "conformance-key"
REQUEST = httpx.Request("POST", "https://api.openai.invalid/v1/chat/completions")


def status_error(kind: Any, status: int, text: str) -> Exception:
    return kind(text, response=httpx.Response(status, request=REQUEST), body=None)


def usage(prompt: int, completion: int) -> SimpleNamespace:
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def completion(
    text: Optional[str], finish: Optional[str] = "stop", refusal: Optional[str] = None
) -> SimpleNamespace:
    message = SimpleNamespace(content=text, refusal=refusal)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=usage(9, 2),
        model="gpt-conformance",
    )


def chunk(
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


async def played(chunks: List[Any]) -> AsyncIterator[Any]:
    """The chunks in order, with an exception raised where it stands."""
    for item in chunks:
        await asyncio.sleep(0)
        if isinstance(item, Exception):
            raise item
        yield item


def streamed(text: str, finish: str = "stop") -> AsyncIterator[Any]:
    """The stream of text in two chunks, the second ending with finish, then the usage chunk."""
    end = SimpleNamespace(choices=[], usage=usage(9, 2), model="gpt-conformance")
    return played([chunk(text[:3]), chunk(text[3:], finish=finish), end])


def openai_adapter(create: Callable[..., Any]) -> OpenAIAdapter:
    """An OpenAIAdapter whose client answers every completion call with create."""
    adapter = OpenAIAdapter(api_key=KEY, model_name="gpt-4o")
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    use_client(adapter, client)
    return adapter
