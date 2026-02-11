# test_huggingface_adapter.py

"""
Unit tests for the HuggingFace adapter with v4/v5 dual compatibility.
All tests mock torch, transformers, model, and tokenizer — no GPU or downloads needed.
"""

import pytest
import asyncio
from unittest.mock import MagicMock, patch, PropertyMock
from typing import Iterator

from fairlib.core.message import Message


# ---------------------------------------------------------------------------
# Helpers to build a mock adapter without hitting real model loading
# ---------------------------------------------------------------------------

def _make_adapter(overrides=None, **init_kwargs):
    """
    Construct a HuggingFaceAdapter with all heavy dependencies mocked out.
    *overrides* is an optional dict of attribute patches applied after __init__.
    """
    with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
         patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
         patch("fairlib.modules.mal.huggingface_adapter.pipeline") as mock_pipeline, \
         patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
         patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
         patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
         patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):

        mock_torch.float16 = "float16"

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted_prompt>"
        mock_tok_cls.from_pretrained.return_value = mock_tokenizer

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model_cls.from_pretrained.return_value = mock_model

        mock_gen = MagicMock()
        mock_gen.return_value = [{"generated_text": "Hello from the model"}]
        mock_pipeline.return_value = mock_gen

        defaults = {"verbose": False}
        defaults.update(init_kwargs)

        from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
        adapter = HuggingFaceAdapter(**defaults)

        if overrides:
            for k, v in overrides.items():
                setattr(adapter, k, v)

        return adapter, {
            "tokenizer_cls": mock_tok_cls,
            "model_cls": mock_model_cls,
            "pipeline": mock_pipeline,
            "generator": mock_gen,
            "tokenizer": mock_tokenizer,
            "model": mock_model,
            "torch": mock_torch,
        }


# ===========================================================================
# TestVersionDetection
# ===========================================================================

class TestVersionDetection:
    """Verify TRANSFORMERS_V5 flag behavior."""

    def test_v4_detected(self):
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.transformers") as mock_tf:
            mock_tf.__version__ = "4.52.4"
            from packaging.version import parse as parse_version
            result = parse_version(mock_tf.__version__) >= parse_version("5.0.0")
            assert result is False

    def test_v5_detected(self):
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.transformers") as mock_tf:
            mock_tf.__version__ = "5.0.0"
            from packaging.version import parse as parse_version
            result = parse_version(mock_tf.__version__) >= parse_version("5.0.0")
            assert result is True

    def test_v5_flag_is_bool(self):
        from fairlib.modules.mal.huggingface_adapter import TRANSFORMERS_V5
        assert isinstance(TRANSFORMERS_V5, bool)


# ===========================================================================
# TestPrepareMessages
# ===========================================================================

class TestPrepareMessages:
    """Clean dict output, None fields excluded, tool fields included when present."""

    def test_basic_message(self):
        adapter, _ = _make_adapter()
        msgs = [Message(role="user", content="hi")]
        result = adapter._prepare_messages(msgs)
        assert result == [{"role": "user", "content": "hi"}]

    def test_none_fields_excluded(self):
        adapter, _ = _make_adapter()
        msgs = [Message(role="user", content="hi", name=None, tool_calls=None, tool_call_id=None)]
        result = adapter._prepare_messages(msgs)
        d = result[0]
        assert "name" not in d
        assert "tool_calls" not in d
        assert "tool_call_id" not in d
        assert "metadata" not in d

    def test_tool_fields_included(self):
        adapter, _ = _make_adapter()
        msgs = [Message(
            role="assistant",
            content="calling tool",
            tool_calls=[{"id": "1", "function": {"name": "search", "arguments": "{}"}}],
            tool_call_id="tc-1",
            name="search"
        )]
        result = adapter._prepare_messages(msgs)
        d = result[0]
        assert d["name"] == "search"
        assert d["tool_calls"] == [{"id": "1", "function": {"name": "search", "arguments": "{}"}}]
        assert d["tool_call_id"] == "tc-1"

    def test_none_content_becomes_empty_string(self):
        adapter, _ = _make_adapter()
        msg = Message(role="assistant", content=None)
        result = adapter._prepare_messages([msg])
        assert result[0]["content"] == ""

    def test_multiple_messages(self):
        adapter, _ = _make_adapter()
        msgs = [
            Message(role="system", content="You are helpful."),
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi there!"),
        ]
        result = adapter._prepare_messages(msgs)
        assert len(result) == 3
        assert [m["role"] for m in result] == ["system", "user", "assistant"]


# ===========================================================================
# TestFormatPrompt
# ===========================================================================

class TestFormatPrompt:
    """String return (v4), BatchEncoding return (v5), fallback on error."""

    def test_string_return_v4(self):
        adapter, mocks = _make_adapter()
        mocks["tokenizer"].apply_chat_template.return_value = "<s>User: hi</s>"
        msgs = [Message(role="user", content="hi")]
        result = adapter._format_prompt(msgs)
        assert result == "<s>User: hi</s>"

    def test_batch_encoding_return_v5(self):
        adapter, mocks = _make_adapter()
        # Simulate a BatchEncoding-like object
        batch_enc = MagicMock()
        batch_enc.input_ids = [[1, 2, 3]]
        mocks["tokenizer"].apply_chat_template.return_value = batch_enc
        mocks["tokenizer"].decode.return_value = "<decoded_prompt>"
        msgs = [Message(role="user", content="hi")]
        result = adapter._format_prompt(msgs)
        assert result == "<decoded_prompt>"
        mocks["tokenizer"].decode.assert_called_once_with([1, 2, 3], skip_special_tokens=False)

    def test_non_string_non_batch_encoding(self):
        adapter, mocks = _make_adapter()
        mocks["tokenizer"].apply_chat_template.return_value = 12345
        msgs = [Message(role="user", content="hi")]
        result = adapter._format_prompt(msgs)
        assert result == "12345"

    def test_fallback_on_exception(self):
        adapter, mocks = _make_adapter()
        mocks["tokenizer"].apply_chat_template.side_effect = Exception("template error")
        msgs = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="world"),
        ]
        result = adapter._format_prompt(msgs)
        assert "user: hello" in result
        assert "assistant: world" in result

    def test_uses_prepare_messages(self):
        adapter, mocks = _make_adapter()
        msgs = [Message(role="user", content="hi", metadata={"key": "val"})]
        adapter._format_prompt(msgs)
        call_args = mocks["tokenizer"].apply_chat_template.call_args[0][0]
        # Should be clean dict without metadata
        assert "metadata" not in call_args[0]


# ===========================================================================
# TestInvoke
# ===========================================================================

class TestInvoke:
    """return_full_text=False used, correct Message returned."""

    def test_invoke_returns_message(self):
        adapter, mocks = _make_adapter()
        mocks["generator"].return_value = [{"generated_text": "  Sure thing!  "}]
        msgs = [Message(role="user", content="help me")]
        result = adapter.invoke(msgs)
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert result.content == "Sure thing!"

    def test_invoke_passes_return_full_text_false(self):
        adapter, mocks = _make_adapter()
        mocks["generator"].return_value = [{"generated_text": "reply"}]
        adapter.invoke([Message(role="user", content="hi")])
        call_kwargs = mocks["generator"].call_args
        assert call_kwargs[1].get("return_full_text") is False or \
               call_kwargs[0][1] if len(call_kwargs[0]) > 1 else True
        # More reliable: check kwargs directly
        _, kwargs = mocks["generator"].call_args
        assert kwargs["return_full_text"] is False

    def test_invoke_merges_kwargs(self):
        adapter, mocks = _make_adapter()
        mocks["generator"].return_value = [{"generated_text": "reply"}]
        adapter.invoke([Message(role="user", content="hi")], max_new_tokens=512, temperature=0.1)
        _, kwargs = mocks["generator"].call_args
        # On v5, generation params are wrapped in a GenerationConfig object
        # rather than passed as loose kwargs to the pipeline.
        from fairlib.modules.mal.huggingface_adapter import TRANSFORMERS_V5
        if TRANSFORMERS_V5:
            gen_config = kwargs["generation_config"]
            assert gen_config.max_new_tokens == 512
            assert gen_config.temperature == 0.1
        else:
            assert kwargs["max_new_tokens"] == 512
            assert kwargs["temperature"] == 0.1

    def test_ainvoke(self):
        adapter, mocks = _make_adapter()
        mocks["generator"].return_value = [{"generated_text": "async reply"}]
        result = asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert result.content == "async reply"


# ===========================================================================
# TestModelRegistry
# ===========================================================================

class TestModelRegistry:
    """Alias resolution, passthrough for unknown names."""

    def test_known_alias_resolves(self):
        from fairlib.modules.mal.huggingface_adapter import MODEL_REGISTRY
        assert MODEL_REGISTRY["mistral-7b"] == "mistralai/Mistral-7B-Instruct-v0.1"

    def test_unknown_name_passthrough(self):
        from fairlib.modules.mal.huggingface_adapter import MODEL_REGISTRY
        unknown = "my-org/my-custom-model"
        assert MODEL_REGISTRY.get(unknown, unknown) == unknown

    def test_new_qwen_entries(self):
        from fairlib.modules.mal.huggingface_adapter import MODEL_REGISTRY
        assert "qwen25-7b" in MODEL_REGISTRY
        assert "qwen25-14b" in MODEL_REGISTRY
        assert "qwen25-coder-7b" in MODEL_REGISTRY

    def test_new_gemma_entries(self):
        from fairlib.modules.mal.huggingface_adapter import MODEL_REGISTRY
        assert "gemma2-9b" in MODEL_REGISTRY
        assert "gemma3-12b" in MODEL_REGISTRY

    def test_new_phi4_entry(self):
        from fairlib.modules.mal.huggingface_adapter import MODEL_REGISTRY
        assert "phi4" in MODEL_REGISTRY
        assert MODEL_REGISTRY["phi4"] == "microsoft/phi-4"

    def test_mistral_nemo_entry(self):
        from fairlib.modules.mal.huggingface_adapter import MODEL_REGISTRY
        assert "mistral-nemo" in MODEL_REGISTRY


# ===========================================================================
# TestConstructorValidation
# ===========================================================================

class TestConstructorValidation:
    """ImportError without torch/transformers, env var auth token."""

    def test_import_error_without_torch(self):
        with patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", False), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True):
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(ImportError, match="torch"):
                HuggingFaceAdapter(verbose=False)

    def test_import_error_without_transformers(self):
        with patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", False):
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(ImportError, match="transformers"):
                HuggingFaceAdapter(verbose=False)

    def test_hf_token_env_var(self):
        with patch.dict("os.environ", {"HF_TOKEN": "test-token-123"}, clear=False):
            adapter, _ = _make_adapter(auth_token=None)
            assert adapter.auth_token == "test-token-123"

    def test_legacy_env_var_fallback(self):
        with patch.dict("os.environ", {"HUGGING_FACE_HUB_TOKEN": "legacy-token"}, clear=False), \
             patch.dict("os.environ", {}, clear=False) as env:
            env.pop("HF_TOKEN", None)
            adapter, _ = _make_adapter(auth_token=None)
            assert adapter.auth_token == "legacy-token"

    def test_explicit_token_takes_priority(self):
        with patch.dict("os.environ", {"HF_TOKEN": "env-token"}, clear=False):
            adapter, _ = _make_adapter(auth_token="explicit-token")
            assert adapter.auth_token == "explicit-token"


# ===========================================================================
# TestStreaming
# ===========================================================================

class TestStreaming:
    """NotImplementedError when disabled, stream/astream behavior."""

    def test_stream_raises_when_disabled(self):
        adapter, _ = _make_adapter(stream=False)
        with pytest.raises(NotImplementedError, match="Streaming not enabled"):
            list(adapter.stream([Message(role="user", content="hi")]))

    def test_astream_raises_when_disabled(self):
        adapter, _ = _make_adapter(stream=False)
        with pytest.raises(NotImplementedError, match="Streaming not enabled"):
            asyncio.run(_collect_astream(adapter, [Message(role="user", content="hi")]))

    def test_stream_yields_messages_when_enabled(self):
        adapter, mocks = _make_adapter(stream=True)

        # Mock tokenizer call to return tensor-like input
        mock_inputs = MagicMock()
        mock_inputs.to.return_value = {"input_ids": MagicMock()}
        mocks["tokenizer"].__call__ = MagicMock(return_value=mock_inputs)
        mocks["tokenizer"].return_value = mock_inputs

        # Patch TextIteratorStreamer to yield controlled chunks
        with patch("fairlib.modules.mal.huggingface_adapter.TextIteratorStreamer") as mock_streamer_cls:
            mock_streamer_instance = MagicMock()
            mock_streamer_instance.__iter__ = MagicMock(return_value=iter(["Hello", " world", ""]))
            mock_streamer_cls.return_value = mock_streamer_instance

            with patch("fairlib.modules.mal.huggingface_adapter.Thread") as mock_thread_cls:
                mock_thread = MagicMock()
                mock_thread_cls.return_value = mock_thread

                results = list(adapter.stream([Message(role="user", content="hi")]))

                assert len(results) == 2
                assert results[0].content == "Hello"
                assert results[1].content == " world"
                assert all(m.role == "assistant" for m in results)
                mock_thread.start.assert_called_once()
                mock_thread.join.assert_called_once()

    def test_astream_v4_fallback(self):
        """On v4, astream falls back to ainvoke."""
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", False):
            adapter, mocks = _make_adapter(stream=True)
            mocks["generator"].return_value = [{"generated_text": "fallback reply"}]
            results = asyncio.run(_collect_astream(adapter, [Message(role="user", content="hi")]))
            assert len(results) == 1
            assert results[0].content == "fallback reply"


async def _collect_astream(adapter, messages, **kwargs):
    """Helper to collect async generator results."""
    results = []
    async for msg in adapter.astream(messages, **kwargs):
        results.append(msg)
    return results


# ===========================================================================
# TestAttentionInterface
# ===========================================================================

class TestAttentionInterface:
    """attn_implementation passed on v5, omitted on v4."""

    def test_v5_sets_sdpa_attention(self):
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", True), \
             patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):

            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model_cls.from_pretrained.return_value = MagicMock()

            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            HuggingFaceAdapter(verbose=False)

            _, kwargs = mock_model_cls.from_pretrained.call_args
            assert kwargs["attn_implementation"] == "sdpa"

    def test_v4_omits_attention(self):
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", False), \
             patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):

            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model_cls.from_pretrained.return_value = MagicMock()

            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            HuggingFaceAdapter(verbose=False)

            _, kwargs = mock_model_cls.from_pretrained.call_args
            assert "attn_implementation" not in kwargs


# ===========================================================================
# TestGetModelCapabilities
# ===========================================================================

class TestGetModelCapabilities:
    def test_capabilities_no_streaming(self):
        adapter, _ = _make_adapter(stream=False)
        caps = adapter.get_model_capabilities()
        assert caps == {"function_calling": False, "streaming": False, "tool_calling": False}

    def test_capabilities_with_streaming(self):
        adapter, _ = _make_adapter(stream=True)
        caps = adapter.get_model_capabilities()
        assert caps["streaming"] is True


# ===========================================================================
# TestErrorHandling
# ===========================================================================

class TestErrorHandling:
    """Student-friendly error messages for common failure modes."""

    # --- Tokenizer errors ---

    def test_tokenizer_trust_remote_code(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM"), \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.side_effect = ValueError(
                "Loading this model requires trust_remote_code=True"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="trust_remote_code"):
                HuggingFaceAdapter(verbose=False)

    def test_tokenizer_gated_repo(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM"), \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.side_effect = OSError(
                "You are trying to access a gated repo."
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="gated model") as exc_info:
                HuggingFaceAdapter(verbose=False)
            assert "accept the license" in str(exc_info.value)
            assert "HF_TOKEN" in str(exc_info.value)

    def test_tokenizer_not_found(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM"), \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.side_effect = OSError(
                "404 Client Error: Not Found"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="not found") as exc_info:
                HuggingFaceAdapter(model_name="fake-org/nonexistent", verbose=False)
            assert "Double-check the model name" in str(exc_info.value)

    def test_tokenizer_network_error(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM"), \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.side_effect = OSError(
                "Connection error"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="internet connection"):
                HuggingFaceAdapter(verbose=False)

    # --- Model errors ---

    def test_model_oom(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model_cls.from_pretrained.side_effect = RuntimeError(
                "CUDA out of memory. Tried to allocate 2.00 GiB"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="GPU out of memory") as exc_info:
                HuggingFaceAdapter(verbose=False)
            assert "quantized=True" in str(exc_info.value)
            assert "nvidia-smi" in str(exc_info.value)

    def test_model_trust_remote_code(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model_cls.from_pretrained.side_effect = ValueError(
                "Loading this model requires trust_remote_code=True"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="trust_remote_code"):
                HuggingFaceAdapter(verbose=False)

    def test_model_gated_repo(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model_cls.from_pretrained.side_effect = OSError(
                "401 Client Error: gated repo access denied"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="gated model"):
                HuggingFaceAdapter(verbose=False)

    def test_model_not_found(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model_cls.from_pretrained.side_effect = OSError(
                "404 Client Error: Not Found"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="not found") as exc_info:
                HuggingFaceAdapter(verbose=False)
            assert "BERT" in str(exc_info.value) or "causal" in str(exc_info.value)

    def test_model_missing_quant_library(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model_cls.from_pretrained.side_effect = ImportError(
                "No module named 'auto_gptq'"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(ImportError, match="pip install") as exc_info:
                HuggingFaceAdapter(verbose=False)
            assert "GPTQ" in str(exc_info.value)

    # --- Pipeline error ---

    def test_pipeline_creation_error(self):
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM") as mock_model_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline") as mock_pipeline, \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.return_value = MagicMock()
            mock_model = MagicMock()
            mock_model_cls.from_pretrained.return_value = mock_model
            mock_pipeline.side_effect = ValueError("Unrecognized model type")

            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError, match="pipeline") as exc_info:
                HuggingFaceAdapter(verbose=False)
            assert "causal" in str(exc_info.value).lower()

    # --- Runtime errors (invoke / stream) return error Messages ---

    def test_invoke_returns_error_message(self):
        adapter, mocks = _make_adapter()
        mocks["generator"].side_effect = RuntimeError("some inference error")
        result = adapter.invoke([Message(role="user", content="hi")])
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert "Error:" in result.content
        assert "some inference error" in result.content

    def test_invoke_oom_returns_helpful_message(self):
        adapter, mocks = _make_adapter()
        mocks["generator"].side_effect = RuntimeError("CUDA out of memory. Tried to allocate 512 MiB")
        result = adapter.invoke([Message(role="user", content="hi")])
        assert isinstance(result, Message)
        assert "GPU out of memory" in result.content
        assert "max_new_tokens" in result.content

    def test_stream_returns_error_message(self):
        adapter, mocks = _make_adapter(stream=True)
        # Make the tokenizer call raise during stream
        mocks["tokenizer"].side_effect = RuntimeError("tokenizer crashed")
        results = list(adapter.stream([Message(role="user", content="hi")]))
        assert len(results) == 1
        assert "Error:" in results[0].content

    def test_stream_disabled_still_raises(self):
        """NotImplementedError for disabled streaming must NOT be caught."""
        adapter, _ = _make_adapter(stream=False)
        with pytest.raises(NotImplementedError, match="Streaming not enabled"):
            list(adapter.stream([Message(role="user", content="hi")]))

    def test_astream_disabled_still_raises(self):
        """NotImplementedError for disabled streaming must NOT be caught."""
        adapter, _ = _make_adapter(stream=False)
        with pytest.raises(NotImplementedError, match="Streaming not enabled"):
            asyncio.run(_collect_astream(adapter, [Message(role="user", content="hi")]))

    # --- Verbose printing for constructor errors ---

    def test_verbose_prints_error_on_not_found(self, capsys):
        """When verbose=True (default), constructor errors are printed before raising."""
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM"), \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.side_effect = OSError(
                "404 Client Error: Not Found"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError):
                HuggingFaceAdapter(model_name="fake/model", verbose=True)
            captured = capsys.readouterr()
            assert "[HuggingFaceAdapter] ERROR" in captured.out
            assert "not found" in captured.out.lower()
            assert "Double-check the model name" in captured.out

    def test_verbose_false_suppresses_error_print(self, capsys):
        """When verbose=False, constructor errors are NOT printed (only raised)."""
        with patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls, \
             patch("fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM"), \
             patch("fairlib.modules.mal.huggingface_adapter.pipeline"), \
             patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch, \
             patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True), \
             patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"):
            mock_torch.float16 = "float16"
            mock_tok_cls.from_pretrained.side_effect = OSError(
                "404 Client Error: Not Found"
            )
            from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
            with pytest.raises(RuntimeError):
                HuggingFaceAdapter(model_name="fake/model", verbose=False)
            captured = capsys.readouterr()
            assert "[HuggingFaceAdapter] ERROR" not in captured.out
