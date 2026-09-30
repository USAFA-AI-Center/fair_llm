"""Per-adapter normalization of role="tool" observations.

Every adapter must accept a role="tool" Message without raising. A KEYED
result (tool_call_id present) maps to the provider's native shape where one
exists (OpenAI tool message, Anthropic tool_result block); an UNKEYED result,
or any tool message on a text-only backend (Ollama, HuggingFace), degrades to
the system-text observation shape the text planners' prompts teach.
"""

from unittest.mock import MagicMock, patch

import pytest

from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel, ModelCapabilities
from fairlib.core.message import Message


class _GuardOnlySelf:
    """Self for unbound converter calls. The converters' only self
    dependency is the image-refusal guard and the capabilities record it
    reads; this supplies both without loading a model."""

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
        )

    _refuse_images_without_vision = AbstractChatModel._refuse_images_without_vision


def _history_with_tool(keyed: bool):
    return [
        Message(role="system", content="You are a test agent."),
        Message(role="user", content="q"),
        Message(role="assistant", content="calling"),
        Message(
            role="tool",
            content="result text",
            tool_call_id="call_1" if keyed else None,
        ),
    ]


# --- OpenAI ------------------------------------------------------------------


def _openai_adapter():
    with (
        patch("fairlib.modules.mal.openai_adapter.OPENAI_INSTALLED", True),
        patch("fairlib.modules.mal.openai_adapter.OpenAI") as sync_cls,
        patch("fairlib.modules.mal.openai_adapter.AsyncOpenAI") as async_cls,
    ):
        sync_cls.return_value = MagicMock()
        async_cls.return_value = MagicMock()
        from fairlib.modules.mal.openai_adapter import OpenAIAdapter

        return OpenAIAdapter(api_key="test-key", model_name="gpt-4o")


def test_openai_keyed_tool_message_passes_natively():
    prepared = _openai_adapter()._prepare_messages(_history_with_tool(keyed=True))
    tool_msg = prepared[-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    assert tool_msg["content"] == "result text"


def test_openai_unkeyed_tool_message_degrades_to_system():
    prepared = _openai_adapter()._prepare_messages(_history_with_tool(keyed=False))
    tool_msg = prepared[-1]
    assert tool_msg["role"] == "system"
    assert tool_msg["content"] == "result text"
    assert "tool_call_id" not in tool_msg


# --- Anthropic -----------------------------------------------------------------


def _anthropic_adapter():
    # The adapter guards its SDK import with try/except ImportError, so the
    # Anthropic name (the patch target below) does not exist as a module
    # attribute when the optional SDK is absent - as on CI. Skip these cases
    # there, matching test_anthropic_adapter.py's module-level guard.
    pytest.importorskip("anthropic", reason="anthropic SDK not installed")
    with (
        patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
        patch("fairlib.modules.mal.anthropic_adapter.Anthropic") as sync_cls,
        patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic") as async_cls,
    ):
        sync_cls.return_value = MagicMock()
        async_cls.return_value = MagicMock()
        from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

        return AnthropicAdapter(api_key="test-key", model_name="claude-3-opus-20240229")


def test_anthropic_keyed_tool_message_becomes_tool_result_block():
    system_prompt, messages = _anthropic_adapter()._prepare_messages(
        _history_with_tool(keyed=True)
    )
    tool_msg = messages[-1]
    assert tool_msg["role"] == "user"
    block = tool_msg["content"][0]
    assert block["type"] == "tool_result"
    assert block["tool_use_id"] == "call_1"
    assert block["content"] == "result text"
    assert "result text" not in system_prompt


def test_anthropic_unkeyed_tool_message_hoists_into_system():
    system_prompt, messages = _anthropic_adapter()._prepare_messages(
        _history_with_tool(keyed=False)
    )
    assert "result text" in system_prompt
    assert all(m["role"] in ("user", "assistant") for m in messages)


# --- Gemini ----------------------------------------------------------------------


def _gemini_adapter():
    pytest.importorskip("google.genai", reason="google-genai SDK not installed")
    with patch("fairlib.modules.mal.gemini_adapter.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        from fairlib.modules.mal.gemini_adapter import GeminiAdapter

        return GeminiAdapter(api_key="test-key", model_name="gemini-test")


@pytest.mark.parametrize("keyed", [True, False])
def test_gemini_tool_message_is_sent_as_user_text_in_place(keyed):
    system_instruction, contents = _gemini_adapter()._prepare_messages(
        _history_with_tool(keyed=keyed)
    )
    assert "result text" not in (system_instruction or "")
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[-1].parts[0].text == "result text"


# --- Ollama ----------------------------------------------------------------------


def test_ollama_tool_message_degrades_to_system():
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    adapter = OllamaAdapter(model_name="test-model")
    payload = adapter._prepare_payload(_history_with_tool(keyed=True), stream=False)
    roles = [m["role"] for m in payload["messages"]]
    assert "tool" not in roles
    assert payload["messages"][-1] == {"role": "system", "content": "result text"}


# --- HuggingFace -------------------------------------------------------------------


def test_huggingface_tool_message_degrades_to_system_without_stray_id():
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    # Call it unbound to avoid loading a model in a unit test; the only
    # self touch is the image-refusal guard the stub supplies.
    prepared = HuggingFaceAdapter._prepare_messages(
        _GuardOnlySelf(), _history_with_tool(keyed=True)
    )
    tool_msg = prepared[-1]
    assert tool_msg["role"] == "system"
    assert tool_msg["content"] == "result text"
    # The degraded system message must NOT carry tool_call_id - a stray key is
    # exactly the strict-v5-chat-template leak this adapter documents against.
    assert "tool_call_id" not in tool_msg


def _multi_tool_history():
    """One turn that issued three tool calls, three keyed results back."""
    return [
        Message(role="system", content="You are a test agent."),
        Message(role="user", content="q"),
        Message(role="assistant", content="calling three"),
        Message(role="tool", content="r1", tool_call_id="call_1"),
        Message(role="tool", content="r2", tool_call_id="call_2"),
        Message(role="tool", content="r3", tool_call_id="call_3"),
    ]


def test_anthropic_coalesces_multi_tool_batch_into_one_user_turn():
    # Anthropic requires all tool_result blocks for a turn in ONE user
    # message; consecutive user turns violate role alternation and the API
    # rejects them. A run of keyed tool observations must coalesce.
    _system, messages = _anthropic_adapter()._prepare_messages(_multi_tool_history())
    # The trailing three tool results collapse into a single user turn.
    assert messages[-1]["role"] == "user"
    blocks = messages[-1]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["call_1", "call_2", "call_3"]
    assert [b["content"] for b in blocks] == ["r1", "r2", "r3"]
    # No consecutive user turns.
    roles = [m["role"] for m in messages]
    assert not any(roles[i] == roles[i + 1] == "user" for i in range(len(roles) - 1))


def test_openai_does_not_emit_tool_call_id_on_non_tool_roles():
    # A stray tool_call_id on a system/user/assistant message is out-of-schema
    # for OpenAI; the adapter emits it only on role="tool".
    history = [
        Message(role="system", content="obs", tool_call_id="call_x"),
        Message(role="user", content="q"),
    ]
    prepared = _openai_adapter()._prepare_messages(history)
    assert all("tool_call_id" not in m for m in prepared)


def test_load_balancer_normalizes_tool_role():
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

    # Call it unbound to avoid constructing a live balancer; the only
    # self touch is the image-refusal guard the stub supplies.
    keyed = LoadBalancerAdapter._messages_to_api_format(
        _GuardOnlySelf(), _history_with_tool(keyed=True)
    )
    assert keyed[-1]["role"] == "tool"
    assert keyed[-1]["tool_call_id"] == "call_1"

    unkeyed = LoadBalancerAdapter._messages_to_api_format(
        _GuardOnlySelf(), _history_with_tool(keyed=False)
    )
    assert unkeyed[-1]["role"] == "system"
    assert "tool_call_id" not in unkeyed[-1]
