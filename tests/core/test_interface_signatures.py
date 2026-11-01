# <NOT_REVIEWED>
"""The tool and chat-model interfaces declare signatures their implementations honor."""

import importlib
import inspect
import typing
from collections.abc import AsyncIterator, Iterator

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.tool_executor import ToolExecutor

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


def test_the_executor_types_its_event_bus_at_runtime() -> None:
    hints = typing.get_type_hints(ToolExecutor.bind_event_bus)
    assert hints["bus"] is AgentEventBus


def test_abstract_astream_is_a_plain_method() -> None:
    assert not inspect.iscoroutinefunction(AbstractChatModel.astream)


def test_the_chat_model_types_its_streams_as_iterators() -> None:
    kinds = {
        name: typing.get_origin(
            typing.get_type_hints(getattr(AbstractChatModel, name))["return"]
        )
        for name in ("stream", "astream")
    }
    assert kinds == {"stream": Iterator, "astream": AsyncIterator}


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
    adapter = getattr(module, class_name)
    member = "generate" if issubclass(adapter, AbstractModelAdapter) else "astream"
    assert inspect.isasyncgenfunction(getattr(adapter, member))


def test_the_shipped_embedder_subclasses_the_interface_the_stores_name() -> None:
    from fairlib.core.interfaces import embedder
    from fairlib.modules.memory.embedder import SentenceTransformerEmbedder

    assert issubclass(SentenceTransformerEmbedder, embedder.AbstractEmbedder)
