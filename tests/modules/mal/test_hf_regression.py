"""
Regression tests for the HuggingFaceAdapter.

These tests load real models from HuggingFace Hub and verify that the adapter's
full interface works correctly across different model architectures. Unlike the
unit tests (which mock all dependencies) and the robustness tests (which focus
on dtype/quantization configurations), these tests validate end-to-end behavior:

  - Model loading and initialization
  - Single-turn and multi-turn inference
  - System message handling
  - Streaming output
  - Prompt formatting and message preparation
  - Model capabilities reporting
  - Edge cases (empty content, special characters, unicode)

Models are loaded via a module-scoped fixture so each model is downloaded and
initialized only once, then reused across all test cases.

Requirements:
  - GPU with sufficient VRAM (tests skip automatically if no CUDA device)
  - Internet access to download models on first run (HuggingFace Hub caches them)

Usage:
  pytest tests/modules/mal/test_hf_regression.py -v --tb=short
"""

import gc

import pytest
import torch

from fairlib.core.message import Message
from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

# ---------------------------------------------------------------------------
# Skip entire module if no GPU is available
# ---------------------------------------------------------------------------
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="HuggingFace regression tests require a CUDA GPU",
)


# ---------------------------------------------------------------------------
# Model configurations under test
# ---------------------------------------------------------------------------
# Each entry defines a model to load and metadata used by specific tests.
# Keep models small so the full suite finishes in reasonable time on a
# single GPU.  To add a new architecture, append a new pytest.param here.
# ---------------------------------------------------------------------------
MODEL_CONFIGS = [
    pytest.param(
        {
            "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "has_chat_template": True,
            "description": "Small chat model with proper chat template",
        },
        id="tinyllama-1.1b",
    ),
    pytest.param(
        {
            "name": "Qwen/Qwen2.5-0.5B-Instruct",
            "has_chat_template": True,
            "description": "Qwen2.5 0.5B instruction-tuned model",
        },
        id="qwen2.5-0.5b",
    ),
    pytest.param(
        {
            "name": "gpt2",
            "has_chat_template": False,
            "description": "Classic GPT-2 124M (no chat template, tests fallback path)",
        },
        id="gpt2",
    ),
]


# ---------------------------------------------------------------------------
# Module-scoped fixture: load each model once, reuse across all tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", params=MODEL_CONFIGS)
def loaded_model(request):
    """
    Load a HuggingFaceAdapter for each model configuration.

    The adapter is created with streaming enabled and a small max_new_tokens
    to keep inference fast.  All tests in this module run once per model.
    """
    config = request.param
    adapter = HuggingFaceAdapter(
        config["name"],
        stream=True,
        verbose=False,
        max_new_tokens=50,
    )
    yield {"adapter": adapter, "config": config}

    # Per-model cleanup
    if hasattr(adapter, "model"):
        del adapter.model
    if hasattr(adapter, "generator"):
        del adapter.generator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ===================================================================
# Test: Basic Inference
# ===================================================================
class TestInvoke:
    """Verify invoke() returns a well-formed assistant Message."""

    def test_returns_message_object(self, loaded_model):
        adapter = loaded_model["adapter"]
        response = adapter.invoke([Message(role="user", content="Say hello.")])

        assert isinstance(response, Message)
        assert response.role == "assistant"

    def test_non_empty_response(self, loaded_model):
        adapter = loaded_model["adapter"]
        response = adapter.invoke([Message(role="user", content="What is 2 + 2?")])

        assert response.content is not None
        assert len(response.content.strip()) > 0

    def test_no_error_prefix(self, loaded_model):
        """A simple prompt should not produce an error response."""
        adapter = loaded_model["adapter"]
        response = adapter.invoke([Message(role="user", content="Tell me a joke.")])

        assert not response.content.startswith("Error:")


# ===================================================================
# Test: System Messages
# ===================================================================
class TestSystemMessages:
    """Verify that system messages are handled without errors."""

    def test_system_plus_user(self, loaded_model):
        adapter = loaded_model["adapter"]
        messages = [
            Message(role="system", content="You are a helpful assistant."),
            Message(role="user", content="Say hello."),
        ]
        response = adapter.invoke(messages)

        assert isinstance(response, Message)
        assert response.role == "assistant"
        assert len(response.content.strip()) > 0

    def test_system_only_does_not_crash(self, loaded_model):
        """Sending only a system message should not raise."""
        adapter = loaded_model["adapter"]
        messages = [
            Message(role="system", content="You are a pirate."),
            Message(role="user", content="Hi"),
        ]
        response = adapter.invoke(messages)

        assert isinstance(response, Message)


# ===================================================================
# Test: Multi-turn Conversation
# ===================================================================
class TestMultiTurn:
    """Verify the adapter can handle conversation history."""

    def test_two_turn_conversation(self, loaded_model):
        adapter = loaded_model["adapter"]
        messages = [
            Message(role="user", content="My name is Alice."),
            Message(role="assistant", content="Hello Alice!"),
            Message(role="user", content="What is my name?"),
        ]
        response = adapter.invoke(messages)

        assert isinstance(response, Message)
        assert response.role == "assistant"
        assert len(response.content.strip()) > 0

    def test_three_turn_conversation(self, loaded_model):
        adapter = loaded_model["adapter"]
        messages = [
            Message(role="system", content="You are a math tutor."),
            Message(role="user", content="What is 1 + 1?"),
            Message(role="assistant", content="1 + 1 = 2."),
            Message(role="user", content="And what is 2 + 2?"),
            Message(role="assistant", content="2 + 2 = 4."),
            Message(role="user", content="Now what is 4 + 4?"),
        ]
        response = adapter.invoke(messages)

        assert isinstance(response, Message)
        assert response.role == "assistant"
        assert len(response.content.strip()) > 0


# ===================================================================
# Test: Streaming
# ===================================================================
class TestStreaming:
    """Verify the stream() interface produces valid Message chunks."""

    def test_stream_yields_messages(self, loaded_model):
        adapter = loaded_model["adapter"]
        chunks = list(adapter.stream([Message(role="user", content="Count to three.")]))

        assert len(chunks) > 0
        for chunk in chunks:
            assert isinstance(chunk, Message)
            assert chunk.role == "assistant"

    def test_stream_combined_content_non_empty(self, loaded_model):
        adapter = loaded_model["adapter"]
        chunks = list(adapter.stream([Message(role="user", content="Say hello.")]))
        combined = "".join(c.content for c in chunks)

        assert len(combined.strip()) > 0

    def test_stream_with_system_message(self, loaded_model):
        adapter = loaded_model["adapter"]
        messages = [
            Message(role="system", content="Be brief."),
            Message(role="user", content="Hi."),
        ]
        chunks = list(adapter.stream(messages))

        assert len(chunks) > 0
        combined = "".join(c.content for c in chunks)
        assert len(combined.strip()) > 0


# ===================================================================
# Test: Prompt Formatting
# ===================================================================
class TestPromptFormatting:
    """Verify the internal prompt formatting pipeline."""

    def test_format_prompt_returns_string(self, loaded_model):
        adapter = loaded_model["adapter"]
        prompt = adapter._format_prompt([Message(role="user", content="Hello")])

        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_format_prompt_contains_user_content(self, loaded_model):
        adapter = loaded_model["adapter"]
        prompt = adapter._format_prompt(
            [Message(role="user", content="xyzzy_unique_token")]
        )

        assert "xyzzy_unique_token" in prompt

    def test_prepare_messages_clean_dicts(self, loaded_model):
        """_prepare_messages should produce clean dicts without None or metadata."""
        adapter = loaded_model["adapter"]
        prepared = adapter._prepare_messages([
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi there"),
        ])

        assert len(prepared) == 2
        for msg_dict in prepared:
            assert "role" in msg_dict
            assert "content" in msg_dict
            # No None values
            for value in msg_dict.values():
                assert value is not None
            # metadata must not leak into the dict
            assert "metadata" not in msg_dict

    def test_prepare_messages_preserves_tool_fields(self, loaded_model):
        """Tool-related fields should be preserved when set."""
        adapter = loaded_model["adapter"]
        prepared = adapter._prepare_messages([
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "1", "function": {"name": "test"}}],
            ),
        ])

        assert prepared[0]["tool_calls"] == [{"id": "1", "function": {"name": "test"}}]


# ===================================================================
# Test: Model Capabilities
# ===================================================================
class TestModelCapabilities:
    """Verify get_model_capabilities() contract."""

    def test_returns_dict(self, loaded_model):
        caps = loaded_model["adapter"].get_model_capabilities()
        assert isinstance(caps, dict)

    def test_expected_keys(self, loaded_model):
        caps = loaded_model["adapter"].get_model_capabilities()
        assert "function_calling" in caps
        assert "streaming" in caps
        assert "tool_calling" in caps

    def test_hf_capability_values(self, loaded_model):
        """HF adapter should report streaming enabled (we create with stream=True)."""
        caps = loaded_model["adapter"].get_model_capabilities()
        assert caps["function_calling"] is False
        assert caps["tool_calling"] is False
        assert caps["streaming"] is True


# ===================================================================
# Test: Edge Cases
# ===================================================================
class TestEdgeCases:
    """Verify the adapter handles unusual inputs gracefully."""

    def test_empty_content_message(self, loaded_model):
        adapter = loaded_model["adapter"]
        response = adapter.invoke([Message(role="user", content="")])

        assert isinstance(response, Message)
        assert response.role == "assistant"

    def test_special_characters(self, loaded_model):
        adapter = loaded_model["adapter"]
        response = adapter.invoke(
            [Message(role="user", content="What is <html> & 'quotes' \"double\"?")]
        )

        assert isinstance(response, Message)
        assert response.role == "assistant"

    def test_unicode_input(self, loaded_model):
        adapter = loaded_model["adapter"]
        response = adapter.invoke(
            [Message(role="user", content="Translate: こんにちは")]
        )

        assert isinstance(response, Message)
        assert response.role == "assistant"

    def test_newlines_in_content(self, loaded_model):
        adapter = loaded_model["adapter"]
        response = adapter.invoke(
            [Message(role="user", content="Line one\nLine two\nLine three")]
        )

        assert isinstance(response, Message)
        assert response.role == "assistant"


# ===================================================================
# Test: Adapter Properties
# ===================================================================
class TestAdapterProperties:
    """Verify adapter state after initialization."""

    def test_model_name_resolved(self, loaded_model):
        """model_name should be the full HF hub path, not an alias."""
        adapter = loaded_model["adapter"]
        config = loaded_model["config"]
        assert adapter.model_name == config["name"]

    def test_tokenizer_loaded(self, loaded_model):
        adapter = loaded_model["adapter"]
        assert adapter.tokenizer is not None

    def test_model_loaded(self, loaded_model):
        adapter = loaded_model["adapter"]
        assert adapter.model is not None

    def test_generator_loaded(self, loaded_model):
        adapter = loaded_model["adapter"]
        assert adapter.generator is not None

    def test_default_gen_kwargs_set(self, loaded_model):
        adapter = loaded_model["adapter"]
        assert "max_new_tokens" in adapter.default_gen_kwargs
        assert "temperature" in adapter.default_gen_kwargs
        assert "do_sample" in adapter.default_gen_kwargs
        assert adapter.default_gen_kwargs["max_new_tokens"] == 50
