# tests/core/test_chat_model_egress.py
"""An adapter states where its transport call goes, and ChatModel checks the answer."""

import importlib
from typing import Any, AsyncIterator, Sequence, Tuple

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.model_events import ModelEvent, ModelRequest, PreparedRequest
from fairlib.core.tool_declarations import (
    VERIFIED_NO_AGENT_SIDE_EGRESS,
    validate_network_egress_declaration,
)
from fairlib.core.types import ModelCapabilities, ModelDescription


class _NoEgressStated(AbstractModelAdapter):
    """Every member of the contract but network_egress."""

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        return PreparedRequest(request, tuple(m.role for m in request.messages))

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        raise AssertionError("no transport call is made here")
        yield

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            max_context_window=None,
            generation_options=frozenset(),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription("NoEgress", "no-egress", "local", {})

    def estimate_token_count(self, text: str) -> int:
        return len(text)


class _Stating(_NoEgressStated):
    """Answers network_egress with what it was given, raising it when it is an exception."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


class _ClassLiar:
    """An object that claims to be a tuple."""

    @property
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride]
        return tuple


def test_every_adapter_must_state_its_egress() -> None:
    with pytest.raises(TypeError, match="network_egress"):
        _NoEgressStated()  # pyright: ignore[reportAbstractUsage]


def test_the_scripted_partner_contacts_nothing() -> None:
    assert ScriptedAdapter(["x"]).network_egress() == ()
    assert ChatModel(ScriptedAdapter(["x"])).network_egress() == ()


def test_chat_model_forwards_what_the_adapter_states() -> None:
    model = ChatModel(_Stating((("api.example.com", 443), ("eu.example.com", 8443))))
    assert model.network_egress() == (
        ("api.example.com", 443),
        ("eu.example.com", 8443),
    )


@pytest.mark.parametrize("empty", [(), []])
def test_an_empty_answer_says_the_call_opens_no_connection(empty: Any) -> None:
    assert ChatModel(_Stating(empty)).network_egress() == ()


def test_a_list_of_lists_comes_back_as_tuples() -> None:
    assert ChatModel(
        _Stating([["a.example", 1], ["b.example", 65535]])
    ).network_egress() == (
        ("a.example", 1),
        ("b.example", 65535),
    )


@pytest.mark.parametrize(
    "malformed",
    [
        None,
        "api.example.com",
        {"api.example.com": 443},
        iter([("api.example.com", 443)]),
        VERIFIED_NO_AGENT_SIDE_EGRESS,
        _ClassLiar(),
        ("api.example.com", 443),
        (("api.example.com",),),
        (("api.example.com", 443, "tcp"),),
        ((443, "api.example.com"),),
        (("api.example.com", "443"),),
        (("api.example.com", 443.0),),
        (("api.example.com", True),),
        (("api.example.com", -1),),
        (("api.example.com", 65536),),
        (("api.example.com", 443), ("eu.example.com", 70000)),
        (("", 443),),
    ],
    ids=lambda value: type(value).__name__,
)
def test_each_malformed_answer_is_refused(malformed: Any) -> None:
    with pytest.raises(ConfigurationError, match="_Stating"):
        ChatModel(_Stating(malformed)).network_egress()


def test_a_raw_failure_of_the_declaration_is_refused_typed() -> None:
    with pytest.raises(ConfigurationError, match="could not state its network egress"):
        ChatModel(_Stating(LookupError("no such target"))).network_egress()


def test_an_adapters_typed_refusal_passes_as_raised() -> None:
    refusal = AdapterError("the target is not known yet")
    with pytest.raises(AdapterError) as caught:
        ChatModel(_Stating(refusal)).network_egress()
    assert caught.value is refusal


def test_a_tool_still_may_not_declare_an_empty_sequence() -> None:
    with pytest.raises(ConfigurationError, match="must not be empty"):
        validate_network_egress_declaration((), tool_name="t")


@pytest.mark.parametrize(
    "malformed",
    [
        "host",
        (("host",),),
        (("host", "1"),),
        (("host", True),),
        (("host", 70000),),
        ((" ", 0),),
    ],
)
def test_a_tool_is_refused_by_the_same_pair_check(malformed: Any) -> None:
    with pytest.raises(ConfigurationError, match="Tool 't' network_egress"):
        validate_network_egress_declaration(malformed, tool_name="t")


def test_a_tool_may_still_declare_the_verified_sentinel_and_none() -> None:
    validate_network_egress_declaration(VERIFIED_NO_AGENT_SIDE_EGRESS, tool_name="t")
    validate_network_egress_declaration(None, tool_name="t")


@pytest.mark.parametrize(
    "sdk, module, name, host",
    [
        ("openai", "openai_adapter", "OpenAIAdapter", "api.openai.com"),
        ("anthropic", "anthropic_adapter", "AnthropicAdapter", "api.anthropic.com"),
        (
            "google.genai",
            "gemini_adapter",
            "GeminiAdapter",
            "generativelanguage.googleapis.com",
        ),
    ],
)
def test_a_provider_adapter_declares_its_one_target(sdk, module, name, host):
    pytest.importorskip(sdk)
    adapter = getattr(importlib.import_module(f"fairlib.modules.mal.{module}"), name)
    assert ChatModel(adapter(api_key="k")).network_egress() == ((host, 443),)
