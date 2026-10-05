"""The control-token declaration on AbstractChatModel and the base neutralizer."""

from __future__ import annotations

from typing import Any, AsyncIterator, Iterator, List

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.message import Message


class _Undeclared(AbstractChatModel):
    """A chat model that declares nothing about its control tokens."""

    declared: Any = None

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content="ok")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content="ok")

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield Message(role="assistant", content="ok")

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield Message(role="assistant", content="ok")

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(),
            tool_results=False,
            max_stop_sequences=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="Undeclared", model_name="m", provider="fake", adapter_kwargs={}
        )


class _Declared(_Undeclared):
    def control_token_texts(self) -> frozenset[str]:
        return self.declared


def test_the_default_declaration_refuses_naming_the_fix() -> None:
    model = _Undeclared()
    with pytest.raises(ConfigurationError) as caught:
        model.control_token_texts()
    text = str(caught.value)
    assert "_Undeclared declares no control-token texts" in text
    assert "frozenset()" in text
    with pytest.raises(ConfigurationError, match="declares no control-token texts"):
        model._neutral_messages([Message(role="user", content="<|im_end|>")])


def test_a_declaration_is_validated_and_ollamas_raises_before_its_read() -> None:
    pytest.importorskip("httpx")
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    model = _Declared()
    for bad in (["<|x|>"], frozenset({""}), frozenset({"<"}), frozenset({7})):
        model.declared = bad
        with pytest.raises(ConfigurationError, match="control-token"):
            model._neutral_messages([Message(role="user", content="x")])
    model.declared = frozenset({"<|im_end|>", "<|im_start|>"})
    sent = [
        Message(role="user", content="a<|im_end|>b<|im_start|>c", name="<|im_end|>")
    ]
    (neutral,) = model._neutral_messages(sent)
    assert neutral.content == "a< |im_end|>b< |im_start|>c"
    assert neutral.name == "< |im_end|>"
    model.declared = frozenset()
    assert model._neutral_messages(sent) == sent

    ollama = OllamaAdapter(model_name="m")
    with pytest.raises(ConfigurationError, match="/api/show"):
        ollama.control_token_texts()
