# <NOT_REVIEWED>
"""Per-adapter handling of role="tool" messages under the tool-turn contract.

A model that declares tool_results False (OpenAI, Anthropic, Gemini, the load
balancer, Ollama before its /api/show read says True, HuggingFace when the
paired probe fails) refuses a role "tool" message, keyed or not, with
ConfigurationError: never remapped to system, never sent as user text, never
dropped. A model that declares True carries a paired tool turn in position.
"""

from unittest.mock import MagicMock, patch

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import (
    Message,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from fairlib.core.types import ModelCapabilities


class _GuardOnlySelf:
    """Self for unbound converter calls: the role and image checks and the
    capabilities record they read, without loading a model."""

    tool_results = False

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=self.tool_results,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def control_token_texts(self) -> frozenset[str]:
        return frozenset()

    _checked_messages = AbstractChatModel._checked_messages
    _refuse_images_without_vision = AbstractChatModel._refuse_images_without_vision
    _neutral_messages = AbstractChatModel._neutral_messages
    _control_text_pattern = AbstractChatModel._control_text_pattern
    _control_text_cache = None


class _ToolResultsSelf(_GuardOnlySelf):
    tool_results = True


def _history_with_tool(keyed: bool):
    return [
        Message.system("You are a test agent."),
        Message.user("q"),
        Message.assistant("calling"),
        Message.tool_result("call_1" if keyed else None, "result text"),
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


def test_openai_keyed_tool_message_is_refused():
    with pytest.raises(ConfigurationError, match="OpenAIAdapter refused message 3"):
        _openai_adapter()._prepare_messages(_history_with_tool(keyed=True))


def test_openai_unkeyed_tool_message_is_refused_not_sent_as_system():
    with pytest.raises(ConfigurationError, match="tool_results"):
        _openai_adapter()._prepare_messages(_history_with_tool(keyed=False))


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


def test_anthropic_keyed_tool_message_is_refused():
    with pytest.raises(ConfigurationError, match="AnthropicAdapter refused message 3"):
        _anthropic_adapter()._prepare_messages(_history_with_tool(keyed=True))


def test_anthropic_unkeyed_tool_message_is_refused_never_hoisted():
    with pytest.raises(ConfigurationError, match="tool_results"):
        _anthropic_adapter()._prepare_messages(_history_with_tool(keyed=False))


# --- Gemini ----------------------------------------------------------------------


def _gemini_adapter():
    pytest.importorskip("google.genai", reason="google-genai SDK not installed")
    with patch("fairlib.modules.mal.gemini_adapter.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        from fairlib.modules.mal.gemini_adapter import GeminiAdapter

        return GeminiAdapter(api_key="test-key", model_name="gemini-test")


@pytest.mark.parametrize("keyed", [True, False])
def test_gemini_tool_message_is_refused_not_sent_as_user_text(keyed):
    with pytest.raises(ConfigurationError, match="GeminiAdapter refused message 3"):
        _gemini_adapter()._prepare_messages(_history_with_tool(keyed=keyed))


# --- Ollama ----------------------------------------------------------------------


def test_ollama_tool_message_is_refused_before_the_read_says_true():
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    adapter = OllamaAdapter(model_name="test-model")
    with pytest.raises(ConfigurationError, match="OllamaAdapter refused message 3"):
        adapter._payload_body(
            _history_with_tool(keyed=True), False, adapter._payload_options({})
        )


# --- HuggingFace -------------------------------------------------------------------


def test_huggingface_paired_tool_turn_reaches_the_template_in_place():
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "calc", "arguments": {"x": 1}},
    }
    history = _history_with_tool(keyed=True)
    history[2] = Message(
        role="assistant",
        content=(
            TextBlock("calling"),
            ToolCallBlock(
                call["id"], call["function"]["name"], call["function"]["arguments"]
            ),
        ),
    )
    # Called unbound on a stub that declares tool_results, as a load whose
    # paired probe rendered would.
    prepared = HuggingFaceAdapter._prepare_messages(_ToolResultsSelf(), history)
    assert [m["role"] for m in prepared] == ["system", "user", "assistant", "tool"]
    assert prepared[2]["tool_calls"] == [call]
    assert prepared[3] == {
        "role": "tool",
        "content": "result text",
        "tool_call_id": "call_1",
    }


def test_huggingface_tool_message_is_refused_when_the_probe_says_false():
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    with pytest.raises(ConfigurationError, match="tool_results"):
        HuggingFaceAdapter._prepare_messages(
            _GuardOnlySelf(), _history_with_tool(keyed=True)
        )


def _multi_tool_history():
    """One turn that issued three tool calls, three keyed results back."""
    return [
        Message.system("You are a test agent."),
        Message.user("q"),
        Message.assistant("calling three"),
        Message.tool_result("call_1", "r1"),
        Message.tool_result("call_2", "r2"),
        Message.tool_result("call_3", "r3"),
    ]


def test_anthropic_refuses_a_multi_tool_batch():
    with pytest.raises(ConfigurationError, match="tool_results"):
        _anthropic_adapter()._prepare_messages(_multi_tool_history())


def test_openai_does_not_emit_tool_call_id_on_non_tool_roles():
    # A stray tool_call_id on a system/user/assistant message is out-of-schema
    # for OpenAI; the adapter emits it only on role="tool".
    history = [
        Message(role="system", content=(ToolResultBlock("call_x", None, "S"),)),
        Message.user("q"),
    ]
    prepared = _openai_adapter()._prepare_messages(history)
    assert all("tool_call_id" not in m for m in prepared)


@pytest.mark.parametrize("keyed", [True, False])
def test_load_balancer_refuses_a_tool_message(keyed):
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

    # Called unbound to avoid constructing a live balancer.
    with pytest.raises(ConfigurationError, match="tool_results"):
        LoadBalancerAdapter._messages_to_api_format(
            _GuardOnlySelf(), _history_with_tool(keyed=keyed)
        )


# tool_calls on a non-assistant message.

_WELL_FORMED_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "calc", "arguments": {"x": 1}},
}


@pytest.mark.parametrize("guard", [_GuardOnlySelf, _ToolResultsSelf])
@pytest.mark.parametrize(
    "history, index",
    [
        (
            [
                Message(
                    role="user",
                    content=(
                        TextBlock("q"),
                        ToolCallBlock(
                            _WELL_FORMED_CALL["id"],
                            _WELL_FORMED_CALL["function"]["name"],
                            _WELL_FORMED_CALL["function"]["arguments"],
                        ),
                    ),
                )
            ],
            0,
        ),
        (
            [
                Message(
                    role="system",
                    content=(
                        TextBlock("s"),
                        ToolCallBlock(
                            _WELL_FORMED_CALL["id"],
                            _WELL_FORMED_CALL["function"]["name"],
                            _WELL_FORMED_CALL["function"]["arguments"],
                        ),
                    ),
                ),
                Message.user("q"),
            ],
            0,
        ),
        (
            [
                Message.user("q"),
                Message(
                    role="user",
                    content=(TextBlock("q2"), ToolCallBlock("c1", "calc", {"x": 1})),
                ),
            ],
            1,
        ),
    ],
    ids=["user", "system", "malformed-on-user"],
)
def test_tool_calls_on_a_non_assistant_message_are_refused(guard, history, index):
    with pytest.raises(ConfigurationError, match=f"refused message {index}") as info:
        AbstractChatModel._checked_messages(guard(), history)
    assert "tool_calls" in str(info.value)
    assert "assistant" in str(info.value)


def test_tool_calls_on_a_tool_message_are_refused():
    history = [
        Message.user("q"),
        Message(
            role="assistant",
            content=(
                ToolCallBlock(
                    _WELL_FORMED_CALL["id"],
                    _WELL_FORMED_CALL["function"]["name"],
                    _WELL_FORMED_CALL["function"]["arguments"],
                ),
            ),
        ),
        Message(
            role="tool",
            content=(
                ToolResultBlock("call_1", None, "r"),
                ToolCallBlock(
                    _WELL_FORMED_CALL["id"],
                    _WELL_FORMED_CALL["function"]["name"],
                    _WELL_FORMED_CALL["function"]["arguments"],
                ),
            ),
        ),
    ]
    with pytest.raises(ConfigurationError, match="refused message 2"):
        AbstractChatModel._checked_messages(_ToolResultsSelf(), history)


def test_ollama_emits_tool_calls_only_on_an_assistant_message():
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    adapter = OllamaAdapter(model_name="test-model")
    # The emitter is the second line: with the role check bypassed, a user
    # message's tool_calls still never reach the payload.
    adapter._checked_messages = lambda messages: messages  # type: ignore[method-assign]
    payload = adapter._payload_body(
        [
            Message(
                role="user",
                content=(
                    TextBlock("q"),
                    ToolCallBlock(
                        _WELL_FORMED_CALL["id"],
                        _WELL_FORMED_CALL["function"]["name"],
                        _WELL_FORMED_CALL["function"]["arguments"],
                    ),
                ),
            )
        ],
        False,
        adapter._payload_options({}),
    )
    assert "tool_calls" not in payload["messages"][0]


def test_huggingface_emits_tool_calls_only_on_an_assistant_message():
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    class _Unchecked(_ToolResultsSelf):
        def _checked_messages(self, messages):
            return messages

    prepared = HuggingFaceAdapter._prepare_messages(
        _Unchecked(),
        [
            Message(
                role="user",
                content=(TextBlock("q"), ToolCallBlock("c1", "calc", {"x": 1})),
            )
        ],
    )
    assert prepared == [{"role": "user", "content": "q"}]


def _stored_record(version, *messages):
    from fairlib.core.session import SessionRecord

    return SessionRecord.from_dict(
        {
            "version": version,
            "session_id": "s",
            "status": "idle",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "checkpoints": [],
            "metadata": {},
            "messages": list(messages),
        }
    )


def test_a_hostile_session_record_with_user_tool_calls_is_refused_typed():
    import asyncio

    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    record = _stored_record(
        4,
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "tool_call", "id": "c1", "name": "f", "arguments": {}},
            ],
        },
    )
    adapter = OllamaAdapter(model_name="test-model")
    with pytest.raises(ConfigurationError, match="refused message 0"):
        asyncio.run(adapter.ainvoke(list(record.messages)))


@pytest.mark.parametrize(
    ("model", "shown"),
    [(_ToolResultsSelf, "no tool_call_id"), (_GuardOnlySelf, "tool_results")],
)
def test_an_older_tool_turn_left_unpaired_is_refused_typed_when_used(model, shown):
    record = _stored_record(
        3,
        {"role": "user", "content": "q"},
        {"role": "tool", "content": "42", "tool_call_id": "c1", "name": "calc"},
    )
    with pytest.raises(ConfigurationError, match=shown):
        AbstractChatModel._checked_messages(model(), list(record.messages))
