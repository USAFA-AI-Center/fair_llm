# <NOT_REVIEWED>
"""Scripted chat models the evaluation tests share: no provider, no network."""

from __future__ import annotations

import contextlib
import json
import signal
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterator,
    List,
    Optional,
)

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.model_events import ModelFinished, ModelRequest, RenderedPrompt
from fairlib.core.types import ModelDescription
from tests.fake_adapter import FakeAdapter, fake_capabilities


def _final(text: str) -> str:
    return (
        "Thought: done\nAction:\ntool_name: final_answer\n"
        f"tool_input: {json.dumps({'text': text})}"
    )


def _call(expression: str) -> str:
    return (
        "Thought: compute it\nAction:\ntool_name: safe_calculator\n"
        f'tool_input: {{"expression": "{expression}"}}'
    )


@contextlib.contextmanager
def _deadline(seconds: int) -> Iterator[None]:
    """Raise TimeoutError in the block once seconds pass, so a blocked open fails."""

    def expired(signum: int, frame: object) -> None:
        raise TimeoutError(f"the block did not finish in {seconds} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def scripted_adapter(
    replies: List[object],
    *,
    before: Optional[Callable[[int], Awaitable[None]]] = None,
    done_reason: DoneReason = DoneReason.STOP,
) -> FakeAdapter:
    """An adapter that replies from a script, its last reply repeating.

    Under capture it renders the prompt as PROMPT and the call's index. An exception
    in the script is raised. before, given the call's index, runs ahead of the reply.
    """

    async def reply(request: ModelRequest) -> Any:
        index = len(adapter.requests) - 1
        if before is not None:
            await before(index)
        step = replies[min(index, len(replies) - 1)]
        if isinstance(step, BaseException):
            raise step
        usage = Usage(prompt_tokens=10, completion_tokens=3, done_reason=done_reason)
        finish = ModelFinished(Message.assistant(str(step), usage=usage))
        if request.capture:
            return (RenderedPrompt(f"PROMPT {index}"), finish)
        return (finish,)

    adapter = FakeAdapter(
        reply,
        capabilities=fake_capabilities(streaming=False),
        description=ModelDescription("scripted", "scripted", "fake", {}),
    )
    return adapter


def scripted_chat_model(replies: List[object], **script: Any) -> ChatModel:
    """A ChatModel over scripted_adapter, publishing what it was asked to render."""
    return ChatModel(scripted_adapter(replies, **script), capture_rendered_prompt=True)


def _declaring_scripted_model(
    replies: List[object], *, refusal: Optional[str] = None
) -> ChatModel:
    """A scripted route that declares response_schema and carries any schema."""
    return ChatModel(
        FakeAdapter(
            [str(reply) for reply in replies],
            capabilities=fake_capabilities(
                streaming=False,
                generation_options=frozenset(GENERATION_OPTION_NAMES)
                | {"response_schema"},
            ),
            description=ModelDescription("scripted", "scripted", "fake", {}),
            refusal=refusal,
        )
    )


class ScriptedProvider:
    """The provider "scripted-fake": each route it builds replies from script."""

    def __init__(self) -> None:
        self.script: List[object] = [_final("49")]
        self.model_class: Callable[[List[object]], ChatModel] = scripted_chat_model
        self.built: List[ChatModel] = []

    def __call__(
        self, model_name: str, options: Any = None, timeout: Any = None
    ) -> ChatModel:
        model = self.model_class(list(self.script))
        self.built.append(model)
        return model


@pytest.fixture
def fake_provider(monkeypatch: pytest.MonkeyPatch) -> ScriptedProvider:
    """Registers the provider "scripted-fake" with ModelManager for one test."""
    from fairlib.modules.mal import model_manager

    provider = ScriptedProvider()
    monkeypatch.setitem(model_manager._PROVIDERS, "scripted-fake", provider)
    return provider
