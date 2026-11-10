# <NOT_REVIEWED>
# tests/evaluation/conftest.py
"""Scripted chat models the evaluation tests share: no provider, no network."""

from __future__ import annotations

import contextlib
import functools
import json
import signal
from typing import (
    Any,
    Awaitable,
    Callable,
    Generator,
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
        "Thought: compute it\nAction:\ntool_name: simple_calculator\n"
        f'tool_input: {{"expression": "{expression}"}}'
    )


@contextlib.contextmanager
def _deadline(seconds: int) -> Generator[None, None, None]:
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


def _declaring_scripted_adapter(
    replies: List[object], *, refusal: Optional[str] = None
) -> FakeAdapter:
    """A scripted route that declares response_schema and carries any schema."""
    return FakeAdapter(
        [str(reply) for reply in replies],
        capabilities=fake_capabilities(
            streaming=False,
            generation_options=frozenset(GENERATION_OPTION_NAMES) | {"response_schema"},
        ),
        description=ModelDescription("scripted", "scripted", "fake", {}),
        refusal=refusal,
    )


def _declaring_scripted_model(
    replies: List[object], *, refusal: Optional[str] = None
) -> ChatModel:
    """A ChatModel over _declaring_scripted_adapter."""
    return ChatModel(_declaring_scripted_adapter(replies, refusal=refusal))


class ScriptedProvider:
    """The provider "scripted-fake": each route it builds replies from script."""

    def __init__(self) -> None:
        self.script: List[object] = [_final("49")]
        self.adapter_class: Callable[[List[object]], FakeAdapter] = scripted_adapter
        self.built: List[FakeAdapter] = []

    def __call__(self, model_name: str) -> FakeAdapter:
        adapter = self.adapter_class(list(self.script))
        self.built.append(adapter)
        return adapter


@pytest.fixture
def fake_provider() -> ScriptedProvider:
    """The provider "scripted-fake", to hand to GridRoutes as providers."""
    return ScriptedProvider()


def give_the_command_line(
    monkeypatch: pytest.MonkeyPatch, name: str, factory: Callable[..., Any]
) -> None:
    """Hands a provider to the GridRoutes the command line builds.

    A command line cannot name a class, so a test of one puts it there.
    """
    from fairlib.evaluation import __main__ as cli
    from fairlib.evaluation.composition import GridRoutes

    monkeypatch.setattr(
        cli, "GridRoutes", functools.partial(GridRoutes, providers={name: factory})
    )


@pytest.fixture
def cli_provider(
    monkeypatch: pytest.MonkeyPatch, fake_provider: ScriptedProvider
) -> ScriptedProvider:
    """The scripted provider, in the GridRoutes the command line builds."""
    give_the_command_line(monkeypatch, "scripted-fake", fake_provider)
    return fake_provider
