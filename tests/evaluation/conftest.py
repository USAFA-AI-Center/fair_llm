# <NOT_REVIEWED>
"""Scripted chat models the evaluation tests share: no provider, no network."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import signal
from typing import Any, AsyncIterator, Iterator, List, Type

import pytest

from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.types import ModelCapabilities, ModelDescription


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


class ScriptedChatModel(AbstractChatModel):
    """Replies from a script, publishing the request and accounting events."""

    capture_rendered_prompt = True

    def __init__(self, replies: List[object]) -> None:
        self.replies = list(replies)
        self.calls = 0

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            self._emit_request(
                messages,
                tuple(m.role for m in messages),
                rendered=f"PROMPT {self.calls}",
            )
            reply = self.replies[min(self.calls, len(self.replies) - 1)]
            self.calls += 1
            if isinstance(reply, BaseException):
                raise reply
            return call.completed(
                Message(
                    role="assistant",
                    content=str(reply),
                    usage=Usage(
                        prompt_tokens=10,
                        completion_tokens=3,
                        done_reason=DoneReason.STOP,
                    ),
                )
            )

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return asyncio.run(self.ainvoke(messages, **kwargs))

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages, **kwargs)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield await self.ainvoke(messages, **kwargs)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="scripted",
            model_name="scripted",
            provider="fake",
            adapter_kwargs={},
        )


class _DeclaringScriptedModel(ScriptedChatModel):
    """A scripted route that declares response_schema and carries any schema."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        schema = kwargs.get("response_schema")
        with self._invocation(messages) as call:
            self._emit_request(
                messages, tuple(m.role for m in messages), response_schema=schema
            )
            reply = self.replies[min(self.calls, len(self.replies) - 1)]
            self.calls += 1
            return call.completed(Message(role="assistant", content=str(reply)))

    def get_model_capabilities(self) -> ModelCapabilities:
        return dataclasses.replace(
            super().get_model_capabilities(),
            generation_options=frozenset(GENERATION_OPTION_NAMES) | {"response_schema"},
        )

    def response_schema_refusal(self, schema: Any) -> Any:
        return None


class ScriptedProvider:
    """The provider "scripted-fake": each route it builds replies from script."""

    def __init__(self) -> None:
        self.script: List[object] = [_final("49")]
        self.model_class: Type[ScriptedChatModel] = ScriptedChatModel
        self.built: List[ScriptedChatModel] = []

    def __call__(
        self, model_name: str, options: Any = None, timeout: Any = None
    ) -> ScriptedChatModel:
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
