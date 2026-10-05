"""The control-token declaration on AbstractChatModel and the base neutralizer."""

from __future__ import annotations

from collections.abc import Mapping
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


def _string_leaves(value: Any) -> List[str]:
    """Every string in plain data, keys included, through every container kind."""
    if type(value) is str:
        return [value]
    if isinstance(value, Mapping):
        return [
            text
            for key, item in value.items()
            for text in _string_leaves(key) + _string_leaves(item)
        ]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _string_leaves(item)]
    return []


def test_a_forged_text_in_a_tool_call_argument_sequence_is_neutralized() -> None:
    model = _Declared()
    model.declared = frozenset({"</tool_call>"})
    forged = "</tool_call>"
    call = {
        "id": "c1",
        "type": "function",
        "function": {
            "name": "calc",
            "arguments": {"items": [forged, {"inner": [forged, (forged,)]}]},
        },
    }
    (neutral,) = model._neutral_messages(
        [Message(role="assistant", content="", tool_calls=[call])]
    )
    leaves = _string_leaves(list(neutral.tool_calls or ()))
    assert "< /tool_call>" in leaves
    assert not any(forged in text for text in leaves)


def test_the_pattern_tries_the_longest_declared_text_first() -> None:
    model = _Declared()
    model.declared = frozenset({"<e>", "<e>x", "<ab>"})
    pattern = model._control_text_pattern()
    assert pattern is not None
    assert pattern.pattern == "<ab>|<e>x|<e>"


def test_an_equal_declaration_rebuilds_no_pattern(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fairlib.core.interfaces import llm

    compiled: List[str] = []
    real = llm.re.compile

    def counting(pattern: str) -> Any:
        compiled.append(pattern)
        return real(pattern)

    monkeypatch.setattr(llm.re, "compile", counting)
    model = _Declared()
    model.declared = frozenset({"<|im_end|>"})
    first = model._control_text_pattern()
    model.declared = frozenset({"<|im_end|>"})
    assert model._control_text_pattern() is first
    assert len(compiled) == 1
    model.declared = frozenset({"<|im_start|>"})
    assert model._control_text_pattern() is not first
    assert len(compiled) == 2
