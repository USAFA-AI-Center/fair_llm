# tests/fake_adapter.py
"""A model adapter for a test whose fake has logic: it answers by rule and records."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import aclosing
from typing import (
    Any,
    AsyncIterator,
    Callable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.message import MediaBlock, Message, ToolCallBlock, ToolResultBlock
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    TextDelta,
)
from fairlib.core.types import ModelCapabilities, ModelDescription

Reply = Union[str, Message, Exception, Tuple[Any, ...]]


def collected(
    stream: AsyncIterator[Message], into: Optional[List[Message]] = None
) -> List[Message]:
    """The chunks of an astream call, drained from sync code.

    into, when given, receives each chunk as it comes, so a test reads what arrived
    before the stream failed.
    """
    chunks: List[Message] = [] if into is None else into

    async def drain() -> None:
        async for chunk in stream:
            chunks.append(chunk)

    asyncio.run(asyncio.wait_for(drain(), 60))
    return chunks


def media_bytes(message: Message) -> Tuple[bytes, ...]:
    """The bytes of a message's media blocks, in order."""
    return tuple(b.data for b in message.content if isinstance(b, MediaBlock))


def call_blocks(message: Message) -> Tuple[ToolCallBlock, ...]:
    """A message's tool call blocks, in order."""
    return tuple(b for b in message.content if isinstance(b, ToolCallBlock))


def result_block(message: Message) -> Optional[ToolResultBlock]:
    """A message's tool result block, or None when it holds none."""
    for block in message.content:
        if isinstance(block, ToolResultBlock):
            return block
    return None


def fake_capabilities(**changes: Any) -> ModelCapabilities:
    """The ModelCapabilities a fake declares: it streams and takes every run option."""
    declared: dict[str, Any] = {
        "streaming": True,
        "tool_calling": False,
        "max_context_window": None,
        "generation_options": frozenset(GENERATION_OPTION_NAMES),
        "tool_results": False,
        "max_stop_sequences": None,
        "guaranteed_concurrent_calls": None,
    }
    declared.update(changes)
    return ModelCapabilities(**declared)


class FakeAdapter(AbstractModelAdapter):
    """Answers each request from a script or a callable, and records what it was sent.

    replies is one reply, a list of replies given in order with the last repeating,
    or a callable from the ModelRequest to a reply, sync or async. A reply is text,
    an assistant Message, an exception, which is raised, or a tuple of events played
    in order, in which an exception is raised where it stands. A callable may also
    be an async generator of events.

    A reply's text arrives as one TextDelta, or as pieces of chunk_size characters.
    Its usage is the Message's own, so a reply with none has none.

    requests holds each ModelRequest that reached the transport, and streamed says
    for each whether the caller read it as a stream. replies may be set again between
    calls. A list is indexed by the number of requests so far, whenever it was set, so
    a list set after two requests answers the third from its third entry. capabilities
    defaults to fake_capabilities(). refusal is what response_schema_refusal answers.
    """

    def __init__(
        self,
        replies: Union[Reply, List[Reply], Callable[[ModelRequest], Any]] = "",
        *,
        capabilities: Optional[ModelCapabilities] = None,
        description: Optional[ModelDescription] = None,
        refusal: Optional[str] = None,
        chunk_size: Optional[int] = None,
    ) -> None:
        self.replies = replies
        self._capabilities = capabilities or fake_capabilities()
        self._description = description or ModelDescription("fake", "fake", "fake", {})
        self._refusal = refusal
        self._chunk_size = chunk_size
        self.requests: List[ModelRequest] = []
        self.streamed: List[bool] = []

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        return PreparedRequest(
            (request, stream), tuple(message.role for message in request.messages)
        )

    def _reply(self, request: ModelRequest) -> Any:
        replies = self.replies
        if callable(replies):
            return replies(request)
        if isinstance(replies, list):
            return replies[min(len(self.requests), len(replies)) - 1]
        return replies

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        request, stream = payload  # pyright: ignore[reportGeneralTypeIssues]
        self.requests.append(request)
        self.streamed.append(stream)
        reply = self._reply(request)
        if inspect.isawaitable(reply):
            reply = await reply
        if inspect.isasyncgen(reply):
            async with aclosing(reply):
                async for event in reply:
                    yield event  # pyright: ignore[reportReturnType]
            return
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, tuple):
            for item in reply:
                if isinstance(item, Exception):
                    raise item
                yield item
            return
        message = Message.assistant(reply) if isinstance(reply, str) else reply
        text = message.text
        size = self._chunk_size or len(text) or 1
        for start in range(0, len(text), size):
            yield TextDelta(text[start : start + size])
        yield ModelFinished(message)

    def get_model_capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def describe_config(self) -> ModelDescription:
        return self._description

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return ()

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    def control_token_texts(self) -> frozenset[str]:
        return frozenset()

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        return self._refusal
