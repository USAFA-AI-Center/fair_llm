# <NOT_REVIEWED>
"""The response_schema call option on the AbstractChatModel option channel.

response_schema is a call-only neutral option: a model declares it, a call
carries it under its neutral name or a declared synonym, its value is a JSON
Schema dict whose root type is object, the model's response_schema_refusal
judges it before any transport call, and a run's options and a model's
construction options refuse it. The call's ModelRequestEvent states the
schema's digest.
"""

import asyncio
import math
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional

import pytest

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelRequestEvent
from fairlib.core.generation_options import (
    CALL_ONLY_OPTION_NAMES,
    GENERATION_OPTION_NAMES,
    checked_generation_options,
    generation_options_scope,
)
from fairlib.core.interfaces.llm import ModelCapabilities
from fairlib.core.message import Message
from fairlib.core.model_invocation import response_schema_digest
from tests.conformance.test_chat_model_conformance import ConformingFakeModel

_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
_MESSAGES = [Message(role="user", content="hi")]


class _Declaring(ConformingFakeModel):
    """Declares response_schema and a synonym of it; refuses a schema holding 'not'."""

    provider_option_names = frozenset({"fake_budget", "fake_schema"})
    provider_option_aliases = MappingProxyType(
        {"fake_budget": "max_tokens", "fake_schema": "response_schema"}
    )

    def get_model_capabilities(self) -> ModelCapabilities:
        record = super().get_model_capabilities()
        return replace(
            record,
            generation_options=record.generation_options | {"response_schema"},
        )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        if "not" in str(schema):
            return "the fake dialect cannot express the keyword 'not'"
        return None


class _DeclaringWithoutDialect(ConformingFakeModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        record = super().get_model_capabilities()
        return replace(
            record,
            generation_options=record.generation_options | {"response_schema"},
        )


def test_response_schema_is_the_one_call_only_name():
    assert CALL_ONLY_OPTION_NAMES == frozenset({"response_schema"})
    assert not CALL_ONLY_OPTION_NAMES & GENERATION_OPTION_NAMES


def test_the_run_channel_refuses_response_schema():
    with pytest.raises(
        ConfigurationError, match="provider-neutral generation options only"
    ):
        checked_generation_options({"response_schema": _SCHEMA})


def test_a_run_scope_refuses_response_schema():
    with pytest.raises(ConfigurationError, match="refused: 'response_schema'"):
        with generation_options_scope({"response_schema": _SCHEMA}):
            pass


@pytest.mark.parametrize("name", ["response_json_schema", "response_format"])
def test_the_run_channel_refuses_a_provider_spelling_of_the_schema(name):
    with pytest.raises(ConfigurationError, match=f"refused: '{name}'"):
        checked_generation_options({name: _SCHEMA})
    with pytest.raises(ConfigurationError, match=f"refused: '{name}'"):
        with generation_options_scope({name: _SCHEMA}):
            pass


def test_a_gemini_run_refuses_the_schema_under_its_synonym_before_the_transport():
    from tests.modules.mal.test_gemini_adapter import _make_adapter

    adapter, client, _ = _make_adapter()
    with pytest.raises(ConfigurationError, match="refused: 'response_json_schema'"):
        with generation_options_scope({"response_json_schema": _SCHEMA}):
            asyncio.run(adapter.ainvoke(_MESSAGES))
    assert not client.aio.models.generate_content.called


@pytest.mark.parametrize(
    "kwargs",
    [{"options": {"response_schema": _SCHEMA}}, {"response_schema": _SCHEMA}],
    ids=["options", "flat"],
)
def test_a_model_setting_cannot_carry_the_schema(kwargs):
    from types import SimpleNamespace

    from fairlib.core.config_schemas import APIKeys, ModelSettings
    from fairlib.modules.mal.model_manager import ModelManager

    manager = ModelManager(
        SimpleNamespace(
            models={
                "local": ModelSettings(
                    provider="ollama", model_name="qwen:7b", kwargs=kwargs
                )
            },
            default_model="local",
            api_keys=APIKeys(),
            llm=SimpleNamespace(timeout=30),
        )
    )
    with pytest.raises(ConfigurationError, match="response_schema"):
        manager.get_model("local")


def test_a_record_may_declare_response_schema_and_nothing_outside_the_vocabulary():
    record = ConformingFakeModel().get_model_capabilities()
    assert (
        "response_schema"
        in replace(
            record, generation_options=frozenset({"response_schema"})
        ).generation_options
    )
    with pytest.raises(ConfigurationError, match="outside the neutral vocabulary"):
        replace(record, generation_options=frozenset({"response_format"}))


def _cyclic() -> Dict[str, Any]:
    schema: Dict[str, Any] = {"type": "object", "properties": {}}
    schema["properties"]["self"] = schema
    return schema


def _deep(levels: int) -> Dict[str, Any]:
    node: Dict[str, Any] = {"type": "string"}
    for _ in range(levels):
        node = {"type": "object", "properties": {"a": node}}
    return node


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        ([_SCHEMA], "got list"),
        ("{}", "got str"),
        (MappingProxyType(_SCHEMA), "got mappingproxy"),
        ({"type": "string"}, "root type is not object"),
        ({"properties": {}}, "root type is not object"),
        ({"type": "object", "properties": {"a": {"default": math.nan}}}, "not finite"),
        ({"type": "object", "properties": {"a": {"default": {1, 2}}}}, "set"),
        ({"type": "object", 1: "x"}, "a key is int"),
        (_cyclic(), "holds itself"),
        (_deep(70), "deeper than 64"),
    ],
    ids=[
        "list",
        "str",
        "proxy",
        "root-string",
        "root-untyped",
        "nan",
        "set",
        "int-key",
        "cycle",
        "deep",
    ],
)
def test_a_value_that_is_not_a_json_schema_object_is_refused(value, fragment):
    model = _Declaring()
    with pytest.raises(
        ConfigurationError, match="refuses the response_schema option"
    ) as info:
        asyncio.run(model.ainvoke(_MESSAGES, response_schema=value))
    assert fragment in str(info.value)
    assert model.requests == []


def test_a_refusal_never_echoes_the_schema():
    model = _Declaring()
    secret = {"type": "string", "description": "do-not-echo-this"}
    with pytest.raises(ConfigurationError) as info:
        asyncio.run(model.ainvoke(_MESSAGES, response_schema=secret))
    assert "do-not-echo-this" not in str(info.value)


def test_a_shared_subschema_is_a_json_value_not_a_cycle():
    shared = {"type": "string"}
    schema = {
        "type": "object",
        "properties": {"a": shared, "b": shared},
        "additionalProperties": False,
    }
    model = _Declaring()
    asyncio.run(model.ainvoke(_MESSAGES, response_schema=schema))
    assert model.requests[-1]["generation"]["response_schema"] is schema


def test_a_model_that_does_not_declare_it_refuses_the_call():
    model = ConformingFakeModel()
    assert model.response_schema_refusal(_SCHEMA) == (
        "ConformingFakeModel does not declare response_schema"
    )
    with pytest.raises(ConfigurationError, match="does not carry the generation"):
        asyncio.run(model.ainvoke(_MESSAGES, response_schema=_SCHEMA))
    assert model.requests == []


def test_a_declarer_without_a_dialect_refuses_every_schema():
    model = _DeclaringWithoutDialect()
    reason = model.response_schema_refusal(_SCHEMA)
    assert reason is not None and "names no schema dialect" in reason
    with pytest.raises(ConfigurationError, match="names no schema dialect"):
        asyncio.run(model.ainvoke(_MESSAGES, response_schema=_SCHEMA))
    assert model.requests == []


@pytest.mark.parametrize("name", ["response_schema", "fake_schema"])
def test_a_schema_the_dialect_refuses_is_refused_before_the_transport(name):
    model = _Declaring()
    schema = {"type": "object", "properties": {"a": {"not": {"type": "string"}}}}
    with pytest.raises(ConfigurationError, match="cannot express the keyword 'not'"):
        model.invoke(_MESSAGES, **{name: schema})
    assert model.requests == []


def test_a_refusal_method_that_raises_raw_is_refused_typed():
    class _Raising(_Declaring):
        def response_schema_refusal(self, schema):
            raise RuntimeError("dialect bug")

    model = _Raising()
    with pytest.raises(ConfigurationError, match="could not judge the response_schema"):
        asyncio.run(model.ainvoke(_MESSAGES, response_schema=_SCHEMA))
    assert model.requests == []


def test_a_refusal_method_that_raises_a_fairlib_error_passes_it_through():
    class _Raising(_Declaring):
        def response_schema_refusal(self, schema):
            raise ToolInvocationError("typed", tool_name="t")

    with pytest.raises(ToolInvocationError):
        asyncio.run(_Raising().ainvoke(_MESSAGES, response_schema=_SCHEMA))


def test_a_refusal_method_returning_a_non_str_is_refused():
    class _Odd(_Declaring):
        def response_schema_refusal(self, schema):
            return 42

    with pytest.raises(ConfigurationError, match="returned int"):
        asyncio.run(_Odd().ainvoke(_MESSAGES, response_schema=_SCHEMA))


def test_a_synonym_gets_the_value_rule():
    model = _Declaring()
    with pytest.raises(ConfigurationError, match=r"'fake_schema' \(response_schema\)"):
        asyncio.run(model.ainvoke(_MESSAGES, fake_schema=["not", "a", "dict"]))


def test_the_neutral_name_beside_its_synonym_is_refused():
    model = _Declaring()
    with pytest.raises(
        ConfigurationError, match="each spells the generation option response_schema"
    ):
        asyncio.run(
            model.ainvoke(_MESSAGES, response_schema=_SCHEMA, fake_schema=_SCHEMA)
        )


@pytest.mark.parametrize("name", ["response_schema", "fake_schema"])
def test_construction_options_refuse_the_schema_under_any_spelling(name):
    with pytest.raises(ConfigurationError, match="per-call option"):
        _Declaring()._checked_persisted_options({name: _SCHEMA})


@pytest.mark.parametrize("name", ["response_schema", "fake_schema"])
def test_call_response_schema_pops_the_one_spelling(name):
    model = _Declaring()
    options = model._checked_call_options({name: _SCHEMA, "max_tokens": 5})
    assert model._call_response_schema(options) is _SCHEMA
    assert options == {"max_tokens": 5}
    assert model._call_response_schema(options) is None


class _EmittingDeclarer(_Declaring):
    """Passes the popped schema to _emit_request, as a declaring adapter does."""

    def _record(self, messages, options=None):
        self._checked_messages(messages)
        checked = self._checked_call_options(options or {})
        schema = self._call_response_schema(checked)
        self._emit_request(
            messages, tuple(m.role for m in messages), response_schema=schema
        )
        self.requests.append({"generation": checked, "schema": schema})


@pytest.mark.parametrize("name", ["response_schema", "fake_schema"])
def test_the_request_event_states_the_schema_digest(name):
    model = _EmittingDeclarer()
    bus = AgentEventBus()
    events = []
    bus.subscribe(ModelRequestEvent, events.append)
    model.bind_event_bus(bus)
    asyncio.run(model.ainvoke(_MESSAGES, **{name: dict(_SCHEMA)}))
    asyncio.run(model.ainvoke(_MESSAGES))
    assert events[0].response_schema_digest == response_schema_digest(_SCHEMA)
    assert events[1].response_schema_digest is None
    assert "answer" not in repr(events[0])


def test_the_digest_ignores_key_order_and_never_fails():
    reordered = dict(reversed(list(_SCHEMA.items())))
    assert response_schema_digest(reordered) == response_schema_digest(_SCHEMA)
    assert response_schema_digest({"a": math.nan}) == "unavailable"
