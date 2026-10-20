# <NOT_REVIEWED>
"""The tool and chat-model interfaces declare signatures their implementations honor."""

import importlib
import inspect
import typing

import pytest

from fairlib.core.interfaces.llm import AbstractChatModel, AbstractLanguageModel
from fairlib.core.interfaces.tools import AbstractTool

_SHIPPED_ADAPTERS = [
    ("fairlib.modules.mal.openai_adapter", "OpenAIAdapter"),
    ("fairlib.modules.mal.anthropic_adapter", "AnthropicAdapter"),
    ("fairlib.modules.mal.gemini_adapter", "GeminiAdapter"),
    ("fairlib.modules.mal.huggingface_adapter", "HuggingFaceAdapter"),
    ("fairlib.modules.mal.local_llama_adapter", "OllamaAdapter"),
    ("fairlib.modules.mal.load_balancer_adapter", "LoadBalancerAdapter"),
]


def test_acall_base_parameter_is_any() -> None:
    hints = typing.get_type_hints(AbstractTool.acall)
    assert hints["tool_input"] is typing.Any


@pytest.mark.parametrize(
    "interface",
    [AbstractChatModel, AbstractLanguageModel],
    ids=["AbstractChatModel", "AbstractLanguageModel"],
)
def test_abstract_astream_is_a_plain_method(interface: type) -> None:
    assert not inspect.iscoroutinefunction(interface.astream)


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    _SHIPPED_ADAPTERS,
    ids=[class_name for _, class_name in _SHIPPED_ADAPTERS],
)
def test_shipped_adapters_stream_with_async_generators(
    module_name: str, class_name: str
) -> None:
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        pytest.skip(f"{class_name} needs an optional extra: {exc}")
    assert inspect.isasyncgenfunction(getattr(module, class_name).astream)


def test_the_embedder_interface_is_one_class_on_both_import_paths() -> None:
    """A shipped embedder is an instance of the interface the vector stores name."""
    from fairlib.core.interfaces import embedder, memory
    from fairlib.modules.memory.embedder import DummyEmbedder

    assert memory.AbstractEmbedder is embedder.AbstractEmbedder
    assert isinstance(DummyEmbedder(), memory.AbstractEmbedder)
