# <NOT_REVIEWED>
"""The gates ChatModel runs before an adapter's prepare, over a bare adapter.

The adapter here holds no helper call and no gate of its own, so every refusal
and every settled value below comes from ChatModel. Each gate runs on all four
entries by parametrizing them.
"""

import asyncio
import dataclasses
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, List, Optional, Sequence, Tuple

import httpx
import pytest

from fairlib import (
    AbstractModelAdapter,
    AgentEventBus,
    ChatModel,
    ConfigurationError,
    Message,
    ModelCapabilities,
    ModelDescription,
    ModelEvent,
    ModelFinished,
    ModelInvocationEvent,
    ModelManager,
    ModelRequest,
    ModelRequestEvent,
    PreparedRequest,
    ToolSpec,
)
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.config_schemas import APIKeys, ModelSettings
from fairlib.core.errors import (
    CapabilityDeniedError,
    DegradedResponse,
    GrantKind,
)
from fairlib.core.events import CapabilityDeniedEvent, ModelInvocationOutcome
from fairlib.core.generation_options import (
    GENERATION_OPTION_NAMES,
    generation_options_scope,
)
from fairlib.core.message import MediaBlock, TextBlock, ToolCallBlock
from fairlib.core.model_invocation import (
    DIGEST_UNAVAILABLE,
    request_digest,
    response_schema_digest,
)
from fairlib.core.security_context import security_manager_scope
from fairlib.modules.mal import model_manager as manager_module
from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from tests.modules.mal.adapter_access import adapter_of, use_client

ENTRIES = ["ainvoke", "astream", "invoke", "stream"]
ONE_SHOT_ENTRIES = ["ainvoke", "invoke"]
HELLO = [Message.user("hi")]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


def _capabilities(**overrides: Any) -> ModelCapabilities:
    values: dict[str, Any] = {
        "streaming": True,
        "tool_calling": False,
        "vision": False,
        "max_context_window": None,
        "generation_options": frozenset(),
        "tool_results": False,
        "max_stop_sequences": None,
        "guaranteed_concurrent_calls": None,
    }
    values.update(overrides)
    return ModelCapabilities(**values)


class _Bare(AbstractModelAdapter):
    """An adopter's adapter: it declares and records, and gates nothing."""

    capabilities = _capabilities()
    control_texts: Any = frozenset()

    def __init__(self) -> None:
        self.requests: List[ModelRequest] = []
        self.generated = 0

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        self.requests.append(request)
        return PreparedRequest({}, tuple(m.role for m in request.messages))

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.generated += 1
        yield ModelFinished(Message.assistant("done"))

    def get_model_capabilities(self) -> ModelCapabilities:
        return self.capabilities

    def describe_config(self) -> ModelDescription:
        return ModelDescription("Bare", "bare-model", "bare", {})

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return ()

    def estimate_token_count(self, text: str) -> int:
        return len(text)

    def control_token_texts(self) -> frozenset[str]:
        return self.control_texts


def _adapter(**capabilities: Any) -> _Bare:
    adapter = _Bare()
    adapter.capabilities = _capabilities(**capabilities)
    return adapter


def _call(entry: str, model: ChatModel, messages: Any, **options: Any) -> None:
    """Run one call to its end through one entry."""

    async def streamed() -> None:
        async for _ in model.astream(messages, **options):
            pass

    if entry == "ainvoke":
        asyncio.run(model.ainvoke(messages, **options))
    elif entry == "astream":
        asyncio.run(streamed())
    elif entry == "invoke":
        model.invoke(messages, **options)
    else:
        list(model.stream(messages, **options))


class _Watched:
    """A model bound to a bus, with what reached the adapter and the bus."""

    def __init__(self, adapter: _Bare, **construction: Any) -> None:
        self.adapter = adapter
        self.model = ChatModel(adapter, **construction)
        self.events: List[Any] = []
        bus = AgentEventBus()
        bus.subscribe(ModelRequestEvent, self.events.append)
        bus.subscribe(ModelInvocationEvent, self.events.append)
        bus.subscribe(CapabilityDeniedEvent, self.events.append)
        self.model.bind_event_bus(bus)

    def of(self, kind: type) -> List[Any]:
        return [event for event in self.events if type(event) is kind]


def _forged_role() -> Message:
    message = Message.user("hi")
    object.__setattr__(message, "role", "narrator")
    return message


def _call_on_user() -> Message:
    return Message(role="user", content=(ToolCallBlock("c1", "t", {}),))


def _image() -> Message:
    return Message(role="user", content=(MediaBlock("image/png", b"bytes"),))


def _assistant_call(arguments: Any = None) -> Message:
    call = ToolCallBlock("c1", "t", {"x": 1} if arguments is None else arguments)
    return Message(role="assistant", content=(call,))


# Each row is one refusal: the capabilities, the messages, the call's options
# and the words the ConfigurationError holds.
REFUSALS = {
    "a role outside the vocabulary": ({}, [_forged_role()], {}, "its role is not one"),
    "tool calls on a user turn": ({}, [_call_on_user()], {}, "only an assistant"),
    "a late system message": (
        {},
        [Message.user("a"), Message.system("b")],
        {},
        "after a non-system message",
    ),
    "tool calls on a user turn of a model that declares tool results": (
        {"tool_results": True},
        [
            Message(
                role="user",
                content=(TextBlock("a"), ToolCallBlock("c1", "t", {"x": 1})),
            )
        ],
        {},
        "only an assistant",
    ),
    "a leading run broken by a late system message after an assistant turn": (
        {},
        [
            Message.system("a"),
            Message.user("b"),
            Message.assistant("c"),
            Message.system("d"),
        ],
        {},
        "after a non-system message",
    ),
    "a tool turn with no tool results": (
        {},
        [Message.user("a"), Message.tool_result("c1", "out")],
        {},
        "does not declare the tool_results",
    ),
    "a tool turn not yet stated": (
        {"tool_results": None},
        [Message.user("a"), Message.tool_result("c1", "out")],
        {},
        "has not yet stated",
    ),
    "an unpaired tool turn": (
        {"tool_results": True},
        [Message.user("a"), Message.tool_result("c1", "out")],
        {},
        "refused",
    ),
    "a paired tool turn with no tool results": (
        {},
        [Message.user("a"), _assistant_call(), Message.tool_result("c1", "out")],
        {},
        "does not declare the tool_results",
    ),
    "an unkeyed tool message": (
        {"tool_results": True},
        [
            Message.user("a"),
            Message.assistant("b"),
            Message(role="tool", content=(TextBlock("out"),)),
        ],
        {},
        "has no tool_call_id",
    ),
    "a tool message answering no call": (
        {"tool_results": True},
        [Message.user("a"), _assistant_call(), Message.tool_result("c2", "out")],
        {},
        "matches no tool_calls",
    ),
    "tool call arguments that are no mapping": (
        {"tool_results": True},
        [Message.user("a"), _assistant_call("{}")],
        {},
        "arguments are not a mapping",
    ),
    "images with no vision": ({}, [_image()], {}, "vision"),
    "media input_media does not name": (
        {"input_media": frozenset({"image/jpeg"}), "vision": True},
        [_image()],
        {},
        "input_media does not declare",
    ),
    "a transport setting": ({}, HELLO, {"timeout": 1}, "transport setting"),
    "a neutral option not declared": (
        {},
        HELLO,
        {"temperature": 0.1},
        "does not carry the generation",
    ),
    "an unknown option": ({}, HELLO, {"bogus": 1}, "does not accept the option"),
    "a stop of the wrong shape": (
        {"generation_options": frozenset({"stop"})},
        HELLO,
        {"stop": 3},
        "a stop value is a",
    ),
    "more stops than declared": (
        {"generation_options": frozenset({"stop"}), "max_stop_sequences": 1},
        HELLO,
        {"stop": ["a", "b"]},
        "at most 1 stop sequence",
    ),
    "a schema on a model not declaring it": (
        {},
        HELLO,
        {"response_schema": SCHEMA},
        "does not carry the generation",
    ),
    "a schema that is no JSON Schema object": (
        {"generation_options": frozenset({"response_schema"})},
        HELLO,
        {"response_schema": {"type": "string"}},
        "its root type is not object",
    ),
    "a schema the adapter's dialect refuses": (
        {"generation_options": frozenset({"response_schema"})},
        HELLO,
        {"response_schema": SCHEMA},
        "names no response_schema dialect",
    ),
    "tools on a model not declaring them": (
        {},
        HELLO,
        {"tools": [ToolSpec("t", "d", {"type": "object"})]},
        "does not declare tool_calling",
    ),
}


class TestRefusals:
    @pytest.mark.parametrize("entry", ENTRIES)
    @pytest.mark.parametrize("name", list(REFUSALS))
    def test_a_refused_request_reaches_nothing(self, entry: str, name: str) -> None:
        capabilities, messages, options, words = REFUSALS[name]
        watched = _Watched(_adapter(**capabilities))
        with pytest.raises(ConfigurationError, match=words):
            _call(entry, watched.model, messages, **options)
        assert watched.adapter.requests == []
        assert watched.adapter.generated == 0
        assert watched.events == []

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_refusal_names_the_adapter_never_the_owner(self, entry: str) -> None:
        with pytest.raises(ConfigurationError, match="_Bare") as caught:
            _call(entry, ChatModel(_adapter()), HELLO, bogus=1)
        assert "ChatModel" not in str(caught.value)

    @pytest.mark.parametrize("entry", ENTRIES)
    @pytest.mark.parametrize(
        "name", ["extra_headers", "extra_body", "timeout", "http_options", "base_url"]
    )
    def test_a_transport_name_is_refused_and_its_value_never_echoed(
        self, entry: str, name: str
    ) -> None:
        watched = _Watched(_adapter())
        with pytest.raises(ConfigurationError, match="transport setting") as caught:
            _call(entry, watched.model, HELLO, **{name: "a-secret-value"})
        assert "a-secret-value" not in str(caught.value)
        assert watched.adapter.requests == []
        assert watched.events == []

    @pytest.mark.parametrize("name", sorted(GENERATION_OPTION_NAMES))
    def test_every_neutral_option_the_model_does_not_declare_is_refused(
        self, name: str
    ) -> None:
        watched = _Watched(_adapter())
        with pytest.raises(ConfigurationError, match="does not carry the generation"):
            _call("ainvoke", watched.model, HELLO, **{name: "a"})
        assert watched.adapter.requests == []

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_raw_failure_of_a_declaration_is_refused_typed(self, entry: str) -> None:
        class _Raises(_Bare):
            broken = False

            def get_model_capabilities(self) -> ModelCapabilities:
                if self.broken:
                    raise RuntimeError("no capabilities today")
                return self.capabilities

        adapter = _Raises()
        model = ChatModel(adapter)
        adapter.broken = True
        with pytest.raises(ConfigurationError, match="no capabilities today"):
            _call(entry, model, HELLO)
        assert adapter.requests == []

    def test_a_raw_failure_of_a_declaration_at_construction_is_refused_typed(
        self,
    ) -> None:
        class _Raises(_Bare):
            def get_model_capabilities(self) -> ModelCapabilities:
                raise RuntimeError("no capabilities today")

        with pytest.raises(ConfigurationError, match="no capabilities today"):
            ChatModel(_Raises())

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_raw_failure_of_the_token_estimate_is_refused_typed(
        self, entry: str
    ) -> None:
        class _Raises(_Bare):
            def estimate_token_count(self, text: str) -> int:
                raise RuntimeError("no estimate today")

        adapter = _Raises()
        adapter.capabilities = _capabilities(max_context_window=10)
        with pytest.raises(ConfigurationError, match="no estimate today"):
            _call(entry, ChatModel(adapter), HELLO)
        assert adapter.requests == []


class TestCapabilityGate:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_denied_call_publishes_one_event_on_every_bound_bus(
        self, entry: str
    ) -> None:
        adapter = _adapter()
        model = ChatModel(adapter)
        heard: List[List[Any]] = [[], []]
        others: List[Any] = []
        for events in heard:
            bus = AgentEventBus()
            bus.subscribe(CapabilityDeniedEvent, events.append)
            bus.subscribe(ModelRequestEvent, others.append)
            bus.subscribe(ModelInvocationEvent, others.append)
            model.bind_event_bus(bus)
        denying = BasicSecurityManager(
            capability_bag=CapabilityBag.from_grants(models=["another-model"])
        )
        with security_manager_scope(denying):
            with pytest.raises(CapabilityDeniedError):
                _call(entry, model, HELLO)
        assert [len(events) for events in heard] == [1, 1]
        assert heard[0][0] is heard[1][0]
        assert heard[0][0].tool_name == ""
        assert heard[0][0].grant_kind == GrantKind.MODEL.value
        assert others == []
        assert adapter.requests == []
        assert adapter.generated == 0

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_granted_call_replies(self, entry: str) -> None:
        adapter = _adapter()
        allowing = BasicSecurityManager(
            capability_bag=CapabilityBag.from_grants(models=["bare-model"])
        )
        with security_manager_scope(allowing):
            _call(entry, ChatModel(adapter), HELLO)
        assert len(adapter.requests) == 1

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_the_capability_gate_runs_before_the_option_rule(self, entry: str) -> None:
        denying = BasicSecurityManager(
            capability_bag=CapabilityBag.from_grants(models=["another-model"])
        )
        with security_manager_scope(denying):
            with pytest.raises(CapabilityDeniedError):
                _call(entry, ChatModel(_adapter()), HELLO, bogus=1)


class TestNeutralMessages:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_declared_text_reaches_prepare_inert(self, entry: str) -> None:
        adapter = _adapter()
        adapter.control_texts = frozenset({"<|im_end|>"})
        _call(entry, ChatModel(adapter), [Message.user("a<|im_end|>b")])
        assert adapter.requests[0].messages[0].text == "a< |im_end|>b"

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_forged_text_reaches_no_field_of_a_tool_turn_verbatim(
        self, entry: str
    ) -> None:
        adapter = _adapter(tool_results=True)
        adapter.control_texts = frozenset({"<|im_end|>", "[INST]"})
        forged = "x<|im_end|>y[INST]z"
        call = ToolCallBlock(forged, f"probe{forged}", {forged: [forged]})
        _call(
            entry,
            ChatModel(adapter),
            [
                Message.user(forged),
                Message(role="assistant", content=(call,)),
                Message.tool_result(forged, forged, name=f"n{forged}"),
            ],
        )
        (user, assistant, tool) = adapter.requests[0].messages
        (sent_call,) = assistant.content
        (result,) = tool.content
        inert = "x< |im_end|>y[ INST]z"
        assert user.text == inert
        assert sent_call.id == inert
        assert sent_call.name == f"probe{inert}"
        assert dict(sent_call.arguments) == {inert: (inert,)}
        assert tool.tool_call_id == inert
        assert result.content == inert
        assert result.name == f"n{inert}"
        for field in (user, assistant, tool):
            assert "<|im_end|>" not in repr(field)
            assert "[INST]" not in repr(field)

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_clean_text_reaches_prepare_byte_for_byte(self, entry: str) -> None:
        adapter = _adapter()
        adapter.control_texts = frozenset({"<|im_end|>"})
        clean = "clean text kept as is: a < b, [c], {d}, |e|"
        _call(entry, ChatModel(adapter), [Message.user(clean)])
        assert adapter.requests[0].messages[0].text == clean

    def test_the_events_digest_the_callers_messages(self) -> None:
        adapter = _adapter()
        adapter.control_texts = frozenset({"<|im_end|>"})
        watched = _Watched(adapter)
        messages = [Message.user("a<|im_end|>b")]
        _call("ainvoke", watched.model, messages)
        digest = request_digest(messages)
        assert watched.of(ModelRequestEvent)[0].request_digest == digest
        assert watched.of(ModelInvocationEvent)[0].request_digest == digest

    def test_a_list_changed_during_the_call_cannot_split_its_digest(self) -> None:
        messages = [Message.user("before")]
        taken = request_digest(messages)

        class _Changing(_Bare):
            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                messages.append(Message.user("added while the call runs"))
                yield ModelFinished(Message.assistant("done"))

        watched = _Watched(_Changing())
        _call("ainvoke", watched.model, messages)
        assert watched.adapter.requests[0].request_digest == taken
        assert watched.of(ModelRequestEvent)[0].request_digest == taken
        invocation = watched.of(ModelInvocationEvent)[0]
        assert invocation.request_digest == taken
        assert invocation.message_count == 1

    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_a_call_hashes_its_messages_once(
        self, entry: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        taken: List[Any] = []

        def counted(messages: Any) -> str:
            taken.append(messages)
            return request_digest(messages)

        for module in ("chat_model", "model_invocation", "interfaces.llm"):
            monkeypatch.setattr(f"fairlib.core.{module}.request_digest", counted)
        watched = _Watched(_adapter())
        _call(entry, watched.model, HELLO)
        assert watched.of(ModelRequestEvent)
        assert len(taken) == 1

    def test_with_no_declared_text_the_callers_objects_reach_prepare(self) -> None:
        adapter = _adapter()
        _call("ainvoke", ChatModel(adapter), HELLO)
        assert adapter.requests[0].messages[0] is HELLO[0]

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_an_adapter_that_has_not_declared_is_refused(self, entry: str) -> None:
        class _Undeclared(_Bare):
            control_token_texts = AbstractModelAdapter.control_token_texts

        adapter = _Undeclared()
        with pytest.raises(ConfigurationError, match="control-token"):
            _call(entry, ChatModel(adapter), HELLO)
        assert adapter.requests == []

    @pytest.mark.parametrize("declared", [["<|x|>"], frozenset({"a"}), frozenset({1})])
    def test_a_malformed_declaration_is_refused(self, declared: Any) -> None:
        adapter = _adapter()
        adapter.control_texts = declared
        with pytest.raises(ConfigurationError, match="control_token_texts"):
            _call("ainvoke", ChatModel(adapter), HELLO)
        assert adapter.requests == []

    def test_the_pattern_is_built_once_for_one_declaration(self) -> None:
        class _Fresh(_Bare):
            def control_token_texts(self) -> frozenset[str]:
                return frozenset({"<|a|>"})

        adapter = _Fresh()
        model = ChatModel(adapter)
        _call("ainvoke", model, HELLO)
        first = model._control_texts
        _call("ainvoke", model, HELLO)
        assert model._control_texts is first


class TestOptionsReachPrepare:
    GENERATION = frozenset({"temperature", "max_tokens", "stop"})

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_construction_and_call_options_merge(self, entry: str) -> None:
        adapter = _adapter(generation_options=self.GENERATION)
        model = ChatModel(adapter, options={"temperature": 0.2, "max_tokens": 9})
        _call(entry, model, HELLO, max_tokens=5)
        assert dict(adapter.requests[0].options) == {
            "temperature": 0.2,
            "max_tokens": 5,
        }

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_runs_options_reach_prepare_under_the_call(self, entry: str) -> None:
        adapter = _adapter(generation_options=self.GENERATION)
        with generation_options_scope({"temperature": 0.7, "max_tokens": 3}):
            _call(entry, ChatModel(adapter), HELLO, max_tokens=5)
        assert dict(adapter.requests[0].options) == {
            "temperature": 0.7,
            "max_tokens": 5,
        }

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_run_option_the_model_does_not_carry_is_refused(self, entry: str) -> None:
        adapter = _adapter()
        with generation_options_scope({"temperature": 0.7}):
            with pytest.raises(ConfigurationError, match="temperature"):
                _call(entry, ChatModel(adapter), HELLO)
        assert adapter.requests == []

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_stops_add_up_across_construction_run_and_call(self, entry: str) -> None:
        adapter = _adapter(generation_options=self.GENERATION)
        model = ChatModel(adapter, options={"stop": ["a", "b"]})
        with generation_options_scope({"stop": ["b", "c"]}):
            _call(entry, model, HELLO, stop="d")
        assert adapter.requests[0].options["stop"] == ["a", "b", "c", "d"]

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_stops_count_against_the_limit_together(self, entry: str) -> None:
        adapter = _adapter(generation_options=self.GENERATION, max_stop_sequences=2)
        model = ChatModel(adapter, options={"stop": ["a", "b"]})
        with pytest.raises(ConfigurationError, match="at most 2 stop sequences"):
            _call(entry, model, HELLO, stop="c")
        assert adapter.requests == []

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_the_declared_stop_limit_itself_reaches_prepare(self, entry: str) -> None:
        adapter = _adapter(generation_options=self.GENERATION, max_stop_sequences=3)
        _call(entry, ChatModel(adapter), HELLO, stop=["a", "b", "c"])
        assert adapter.requests[0].options["stop"] == ["a", "b", "c"]

    def test_each_call_merges_afresh(self) -> None:
        adapter = _adapter(generation_options=self.GENERATION)
        model = ChatModel(adapter, options={"stop": ["a"]})
        _call("ainvoke", model, HELLO, stop="b")
        _call("ainvoke", model, HELLO)
        assert adapter.requests[1].options["stop"] == ["a"]

    def test_the_request_options_are_read_only(self) -> None:
        adapter = _adapter(generation_options=self.GENERATION)
        _call("ainvoke", ChatModel(adapter), HELLO, temperature=0.1)
        assert isinstance(adapter.requests[0].options, MappingProxyType)


class _Declaring(_Bare):
    """Declares a provider option and two synonyms of neutral options."""

    provider_option_names = frozenset({"num_ctx", "stop_sequences", "max_new_tokens"})
    provider_option_aliases = MappingProxyType(
        {"stop_sequences": "stop", "max_new_tokens": "max_tokens"}
    )
    capabilities = _capabilities(
        generation_options=frozenset({"stop", "max_tokens"}), max_stop_sequences=2
    )


class TestDeclaredProviderOptions:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_declared_option_is_carried(self, entry: str) -> None:
        adapter = _Declaring()
        _call(entry, ChatModel(adapter), HELLO, num_ctx=5)
        assert adapter.requests[0].options["num_ctx"] == 5

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_an_undeclared_one_is_refused(self, entry: str) -> None:
        adapter = _Declaring()
        with pytest.raises(ConfigurationError, match="num_gpu"):
            _call(entry, ChatModel(adapter), HELLO, num_gpu=5)
        assert adapter.requests == []

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_synonym_gets_the_neutral_options_checks(self, entry: str) -> None:
        adapter = _Declaring()
        with pytest.raises(ConfigurationError, match="stop_sequences"):
            _call(entry, ChatModel(adapter), HELLO, stop_sequences=3)
        with pytest.raises(ConfigurationError, match="at most 2 stop sequences"):
            _call(entry, ChatModel(adapter), HELLO, stop_sequences=["a", "b", "c"])
        assert adapter.requests == []

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_naming_both_spellings_is_refused(self, entry: str) -> None:
        watched = _Watched(_Declaring())
        with pytest.raises(ConfigurationError, match="name one of them"):
            _call(entry, watched.model, HELLO, stop="a", stop_sequences="b")
        assert watched.adapter.requests == []
        assert watched.events == []

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_synonym_of_an_option_the_model_does_not_carry_is_refused(
        self, entry: str
    ) -> None:
        class _Uncarried(_Bare):
            provider_option_names = frozenset({"heat"})
            provider_option_aliases = MappingProxyType({"heat": "temperature"})

        adapter = _Uncarried()
        with pytest.raises(ConfigurationError, match="does not carry the generation"):
            _call(entry, ChatModel(adapter), HELLO, heat=0.5)
        assert adapter.requests == []

    def test_a_synonym_is_refused_in_the_words_of_the_option_it_spells(self) -> None:
        class _Uncarried(_Bare):
            provider_option_names = frozenset({"heat"})
            provider_option_aliases = MappingProxyType({"heat": "temperature"})

        with pytest.raises(ConfigurationError) as by_synonym:
            _call("ainvoke", ChatModel(_Uncarried()), HELLO, heat=0.5)
        with pytest.raises(ConfigurationError) as by_name:
            _call("ainvoke", ChatModel(_Uncarried()), HELLO, temperature=0.5)
        assert str(by_synonym.value) == str(by_name.value)
        assert "generation option(s) temperature; it carries" in str(by_name.value)

    def test_a_construction_synonym_of_an_option_the_model_does_not_carry_is_refused(
        self,
    ) -> None:
        class _Uncarried(_Bare):
            provider_option_names = frozenset({"heat"})
            provider_option_aliases = MappingProxyType({"heat": "temperature"})

        with pytest.raises(ConfigurationError, match="does not carry the generation"):
            ChatModel(_Uncarried(), options={"heat": 0.5})

    def test_a_synonym_reaches_prepare_under_its_neutral_name(self) -> None:
        adapter = _Declaring()
        _call("ainvoke", ChatModel(adapter), HELLO, max_new_tokens=5)
        assert dict(adapter.requests[0].options) == {"max_tokens": 5}

    def test_a_calls_synonym_outranks_a_construction_neutral_name(self) -> None:
        adapter = _Declaring()
        model = ChatModel(adapter, options={"max_tokens": 9})
        _call("ainvoke", model, HELLO, max_new_tokens=5)
        assert dict(adapter.requests[0].options) == {"max_tokens": 5}

    def test_a_calls_neutral_name_outranks_a_construction_synonym(self) -> None:
        adapter = _Declaring()
        model = ChatModel(adapter, options={"max_new_tokens": 9})
        _call("ainvoke", model, HELLO, max_tokens=5)
        assert dict(adapter.requests[0].options) == {"max_tokens": 5}

    def test_stops_add_up_across_spellings(self) -> None:
        adapter = _Declaring()
        model = ChatModel(adapter, options={"stop_sequences": ["a"]})
        _call("ainvoke", model, HELLO, stop="b")
        assert dict(adapter.requests[0].options) == {"stop": ["a", "b"]}

    def test_a_malformed_alias_declaration_is_refused(self) -> None:
        class _Malformed(_Bare):
            provider_option_aliases = {"nope": "stop"}

        with pytest.raises(ConfigurationError, match="provider_option_aliases"):
            _call("ainvoke", ChatModel(_Malformed()), HELLO)


class TestResponseSchema:
    class _Dialect(_Bare):
        provider_option_names = frozenset({"format"})
        provider_option_aliases = {"format": "response_schema"}
        capabilities = _capabilities(generation_options=frozenset({"response_schema"}))

        def response_schema_refusal(self, schema: Any) -> Optional[str]:
            return "it holds a forbidden" if "forbidden" in schema else None

    @pytest.mark.parametrize("entry", ENTRIES)
    @pytest.mark.parametrize("spelling", ["response_schema", "format"])
    def test_it_reaches_prepare_as_its_own_field(
        self, entry: str, spelling: str
    ) -> None:
        adapter = self._Dialect()
        _call(entry, ChatModel(adapter), HELLO, **{spelling: SCHEMA})
        request = adapter.requests[0]
        assert request.response_schema == SCHEMA
        assert dict(request.options) == {}

    def test_a_call_with_none_holds_none(self) -> None:
        adapter = self._Dialect()
        _call("ainvoke", ChatModel(adapter), HELLO)
        assert adapter.requests[0].response_schema is None

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_the_dialect_refuses_before_prepare(self, entry: str) -> None:
        adapter = self._Dialect()
        schema = {"type": "object", "forbidden": True}
        with pytest.raises(ConfigurationError, match="it holds a forbidden"):
            _call(entry, ChatModel(adapter), HELLO, response_schema=schema)
        assert adapter.requests == []

    def test_a_raw_failure_of_the_dialect_is_refused_typed(self) -> None:
        class _Raises(self._Dialect):
            def response_schema_refusal(self, schema: Any) -> Optional[str]:
                raise RuntimeError("no dialect today")

        with pytest.raises(ConfigurationError, match="could not judge"):
            _call("ainvoke", ChatModel(_Raises()), HELLO, response_schema=SCHEMA)

    @pytest.mark.parametrize("entry", ENTRIES)
    @pytest.mark.parametrize("spelling", ["response_schema", "format"])
    def test_the_request_event_states_its_digest(
        self, entry: str, spelling: str
    ) -> None:
        watched = _Watched(self._Dialect())
        _call(entry, watched.model, HELLO, **{spelling: SCHEMA})
        (event,) = watched.of(ModelRequestEvent)
        assert event.response_schema_digest == response_schema_digest(SCHEMA)

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_call_carrying_no_schema_states_no_digest(self, entry: str) -> None:
        watched = _Watched(self._Dialect())
        _call(entry, watched.model, HELLO)
        (event,) = watched.of(ModelRequestEvent)
        assert event.response_schema_digest is None

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_refused_schema_publishes_nothing(self, entry: str) -> None:
        watched = _Watched(self._Dialect())
        schema = {"type": "object", "forbidden": True}
        with pytest.raises(ConfigurationError, match="it holds a forbidden"):
            _call(entry, watched.model, HELLO, format=schema)
        assert watched.adapter.generated == 0
        assert watched.events == []

    def test_construction_options_refuse_it_under_any_spelling(self) -> None:
        for spelling in ("response_schema", "format"):
            with pytest.raises(ConfigurationError, match="per-call option"):
                ChatModel(self._Dialect(), options={spelling: SCHEMA})

    def test_a_run_never_carries_it_to_prepare(self) -> None:
        with pytest.raises(ConfigurationError):
            with generation_options_scope({"response_schema": SCHEMA}):
                pass

    def test_model_request_refuses_a_schema_that_is_no_mapping(self) -> None:
        with pytest.raises(ConfigurationError, match="response_schema"):
            ModelRequest((), response_schema="object")  # type: ignore[arg-type]


class TestImages:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_input_media_is_read_first(self, entry: str) -> None:
        adapter = _adapter(input_media=frozenset({"image/png"}), vision=False)
        _call(entry, ChatModel(adapter), [_image()])
        assert len(adapter.requests) == 1

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_it_falls_to_vision_when_input_media_is_none(self, entry: str) -> None:
        adapter = _adapter(vision=True)
        _call(entry, ChatModel(adapter), [_image()])
        assert len(adapter.requests) == 1


class TestContextWindow:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_full_window_warns_and_still_sends(
        self, entry: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        adapter = _adapter(max_context_window=4)
        with caplog.at_level(logging.WARNING):
            _call(entry, ChatModel(adapter), [Message.user("abcd")])
        warned = [
            record.getMessage()
            for record in caplog.records
            if "Context window usage" in record.getMessage()
        ]
        assert len(warned) == 1
        assert len(adapter.requests) == 1


class TestConstructionOptions:
    def test_they_are_checked_once_and_held_under_neutral_names(self) -> None:
        reads: List[int] = []

        class _Counted(_Declaring):
            def get_model_capabilities(self) -> ModelCapabilities:
                reads.append(1)
                return self.capabilities

        model = ChatModel(_Counted(), options={"max_new_tokens": 9})
        assert reads
        assert model._options == {"max_tokens": 9}

    @pytest.mark.parametrize(
        "options, words",
        [
            ({"api_key": "s"}, "credential"),
            ({"temperature": 0.1}, "does not carry the generation"),
            ({"bogus": 1}, "does not accept the option"),
            ({"timeout": 1}, "transport setting"),
            ({"response_schema": SCHEMA}, "per-call option"),
        ],
    )
    def test_a_bad_option_is_refused_at_construction(
        self, options: Any, words: str
    ) -> None:
        with pytest.raises(ConfigurationError, match=words):
            ChatModel(_adapter(), options=options)

    def test_more_stops_than_declared_are_refused_at_construction(self) -> None:
        adapter = _adapter(generation_options=frozenset({"stop"}), max_stop_sequences=1)
        with pytest.raises(ConfigurationError, match="at most 1 stop sequence"):
            ChatModel(adapter, options={"stop": ["a", "b"]})

    @pytest.mark.parametrize("options", [["temperature"], 3, "temperature"])
    def test_options_that_are_no_mapping_are_refused(self, options: Any) -> None:
        with pytest.raises(ConfigurationError):
            ChatModel(_adapter(), options=options)

    def test_a_later_edit_of_the_callers_mapping_changes_nothing(self) -> None:
        adapter = _adapter(generation_options=frozenset({"stop"}))
        stops = ["a"]
        options = {"stop": stops}
        model = ChatModel(adapter, options=options)
        stops.append("b")
        options["bogus"] = 1
        _call("ainvoke", model, HELLO)
        assert dict(adapter.requests[0].options) == {"stop": ["a"]}

    def test_a_prepare_that_edits_a_list_it_read_changes_no_later_call(self) -> None:
        class _Edits(_Bare):
            capabilities = _capabilities(generation_options=frozenset({"stop"}))

            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                prepared = super().prepare(request, stream=stream)
                request.options["stop"].append("edited")
                return prepared

        adapter = _Edits()
        model = ChatModel(adapter, options={"stop": ["a"]})
        _call("ainvoke", model, HELLO)
        _call("ainvoke", model, HELLO)
        assert adapter.requests[1].options["stop"] == ["a", "edited"]
        assert model._options == {"stop": ["a"]}

    def test_describe_config_reports_them(self) -> None:
        adapter = _adapter(generation_options=frozenset({"temperature"}))
        model = ChatModel(adapter, options={"temperature": 0.2})
        described = model.describe_config()
        assert described.adapter_kwargs == {"options": {"temperature": 0.2}}
        assert dataclasses.replace(described, adapter_kwargs={}).adapter == "Bare"

    def test_describe_config_names_none_when_it_holds_none(self) -> None:
        assert ChatModel(_adapter()).describe_config().adapter_kwargs == {}

    def test_describe_config_gives_a_copy(self) -> None:
        adapter = _adapter(generation_options=frozenset({"stop"}))
        model = ChatModel(adapter, options={"stop": ["a"]})
        model.describe_config().adapter_kwargs["options"]["stop"].append("b")
        assert model.describe_config().adapter_kwargs["options"] == {"stop": ["a"]}


class TestModelManager:
    def _manager(self, monkeypatch: Any, factory: Any, **row: Any) -> ModelManager:
        monkeypatch.setitem(manager_module._PROVIDERS, "scripted", factory)
        return ModelManager(
            SimpleNamespace(
                models={
                    "row": ModelSettings(provider="scripted", model_name="m", **row)
                },
                default_model="row",
                api_keys=APIKeys(),
                llm=SimpleNamespace(timeout=None),
            )
        )

    class _TakesNoOptions(_Bare):
        capabilities = _capabilities(generation_options=frozenset({"temperature"}))

        def __init__(self, model_name: str, timeout: Any) -> None:
            super().__init__()
            self.model_name = model_name

    def test_a_rows_options_reach_the_chat_model(self, monkeypatch: Any) -> None:
        manager = self._manager(
            monkeypatch, self._TakesNoOptions, kwargs={"options": {"temperature": 0.2}}
        )
        model = manager.get_model("row")
        assert isinstance(model, ChatModel)
        _call("ainvoke", model, HELLO)
        assert dict(adapter_of(model).requests[0].options) == {"temperature": 0.2}

    def test_a_rows_temperature_slot_reaches_the_chat_model(
        self, monkeypatch: Any
    ) -> None:
        manager = self._manager(monkeypatch, self._TakesNoOptions, temperature=0.4)
        assert manager.get_model("row")._options == {"temperature": 0.4}

    def test_a_row_option_the_adapter_does_not_carry_is_refused_at_the_build(
        self, monkeypatch: Any
    ) -> None:
        manager = self._manager(
            monkeypatch, self._TakesNoOptions, kwargs={"options": {"bogus": 1}}
        )
        with pytest.raises(ConfigurationError, match="Invalid configuration"):
            manager.get_model("row")

    def test_stops_do_not_double_for_an_adapter_class_whose_signature_takes_options(
        self, monkeypatch: Any
    ) -> None:
        """A class that adds its own options to the request's sends each stop once."""

        class _AddsItsOwn(self._TakesNoOptions):
            capabilities = _capabilities(generation_options=frozenset({"stop"}))

            def __init__(
                self, model_name: str, timeout: Any, options: Any = None
            ) -> None:
                super().__init__(model_name, timeout)
                self.held = options or {}

            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                sent = [*self.held.get("stop", ()), *request.options.get("stop", ())]
                return PreparedRequest(
                    {"stop": sent}, tuple(m.role for m in request.messages)
                )

            async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
                self.sent = payload["stop"]
                yield ModelFinished(Message.assistant("done"))

        manager = self._manager(
            monkeypatch, _AddsItsOwn, kwargs={"options": {"stop": ["END"]}}
        )
        model = manager.get_model("row")
        _call("ainvoke", model, HELLO)
        assert adapter_of(model).held == {}
        assert adapter_of(model).sent == ["END"]

    def test_an_adapter_class_that_requires_options_is_refused_unbuilt(
        self, monkeypatch: Any
    ) -> None:
        built: List[str] = []

        class _Requires(self._TakesNoOptions):
            def __init__(self, model_name: str, timeout: Any, options: Any) -> None:
                built.append(model_name)
                super().__init__(model_name, timeout)

        with pytest.raises(ConfigurationError, match="options"):
            self._manager(monkeypatch, _Requires).get_model("row")
        assert built == []

    def test_a_function_factory_that_takes_no_options_reaches_the_chat_model(
        self, monkeypatch: Any
    ) -> None:
        def factory(model_name: str, timeout: Any) -> AbstractModelAdapter:
            return self._TakesNoOptions(model_name, timeout)

        manager = self._manager(
            monkeypatch, factory, kwargs={"options": {"temperature": 0.2}}
        )
        assert manager.get_model("row")._options == {"temperature": 0.2}

    def test_a_function_factory_that_takes_options_and_builds_an_adapter_is_refused(
        self, monkeypatch: Any
    ) -> None:
        def named(model_name: str, timeout: Any, options: Any) -> AbstractModelAdapter:
            return self._TakesNoOptions(model_name, timeout)

        def by_kwargs(**kwargs: Any) -> AbstractModelAdapter:
            return self._TakesNoOptions(kwargs["model_name"], kwargs["timeout"])

        for factory in (named, by_kwargs):
            with pytest.raises(ConfigurationError, match="ChatModel holds"):
                self._manager(monkeypatch, factory).get_model("row")

    def test_a_function_factory_without_options_that_builds_a_chat_model_is_refused(
        self, monkeypatch: Any
    ) -> None:
        def factory(model_name: str, timeout: Any) -> ChatModel:
            return ChatModel(self._TakesNoOptions(model_name, timeout))

        with pytest.raises(ConfigurationError, match="holds them itself"):
            self._manager(monkeypatch, factory).get_model("row")


class _ReadsFirst(_Bare):
    """An adapter whose declarations rest on a read: they refuse until it is settled."""

    def __init__(self, *failures: Exception) -> None:
        super().__init__()
        self.failures = list(failures)
        self.reads = 0
        self.settles = 0

    async def settle(self) -> None:
        self.settles += 1
        if self.reads:
            return
        if self.failures:
            raise self.failures.pop(0)
        self.reads += 1

    def control_token_texts(self) -> frozenset[str]:
        if not self.reads:
            raise ConfigurationError("the read has not been made")
        return frozenset({"<|turn|>"})


class _RaisesWhenWalked(list):
    """A request list whose own walk raises, as junk input may."""

    def __iter__(self) -> Any:
        raise TypeError("this list cannot be walked")


def _priced_budget(**ceilings: Any) -> CostBudget:
    """A budget whose reserve for any call is 1.0 USD before a prompt token is counted."""
    rates = CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01)
    return CostBudget(rates=rates, estimated_completion_tokens=100, **ceilings)


class TestSettle:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_it_is_awaited_before_any_gate_reads_a_declaration(
        self, entry: str
    ) -> None:
        adapter = _ReadsFirst()
        _call(entry, ChatModel(adapter), [Message.user("spell <|turn|> here")])
        assert adapter.settles == 1
        assert "<|turn|>" not in adapter.requests[0].messages[0].text

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_it_is_awaited_on_every_call_not_only_the_first(self, entry: str) -> None:
        adapter = _ReadsFirst()
        model = ChatModel(adapter)
        _call(entry, model, HELLO)
        _call(entry, model, HELLO)
        assert adapter.settles == 2
        assert adapter.reads == 1

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_raw_failure_is_a_provider_tagged_failure_of_its_kind(
        self, entry: str
    ) -> None:
        adapter = _ReadsFirst(ConnectionError("the server is down"))
        with pytest.raises(DegradedResponse) as caught:
            _call(entry, ChatModel(adapter), HELLO)
        assert caught.value.kind is DegradedResponse.Kind.CONNECTION
        assert caught.value.provider == "bare"
        assert caught.value.retryable is True
        assert isinstance(caught.value.__cause__, ConnectionError)

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_fairlib_error_passes_as_raised(self, entry: str) -> None:
        refusal = DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "the read holds no vocabulary",
            provider="bare",
        )
        with pytest.raises(DegradedResponse) as caught:
            _call(entry, ChatModel(_ReadsFirst(refusal)), HELLO)
        assert caught.value is refusal

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_the_next_call_reads_again(self, entry: str) -> None:
        adapter = _ReadsFirst(ConnectionError("the server is down"))
        model = ChatModel(adapter)
        with pytest.raises(DegradedResponse):
            _call(entry, model, HELLO)
        assert adapter.reads == 0
        _call(entry, model, HELLO)
        assert adapter.reads == 1
        assert adapter.generated == 1

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_failed_settle_reaches_no_transport(self, entry: str) -> None:
        watched = _Watched(_ReadsFirst(ConnectionError("the server is down")))
        with pytest.raises(DegradedResponse):
            _call(entry, watched.model, HELLO)
        assert watched.adapter.requests == []
        assert watched.adapter.generated == 0

    @pytest.mark.parametrize("entry", ONE_SHOT_ENTRIES)
    @pytest.mark.parametrize(
        ("failure", "error_type"),
        [
            (ConnectionError("the server is down"), "DegradedResponse"),
            (ConfigurationError("the read holds no vocabulary"), "ConfigurationError"),
        ],
    )
    def test_a_failed_settle_is_one_failed_invocation_and_no_request(
        self, entry: str, failure: Exception, error_type: str
    ) -> None:
        watched = _Watched(_ReadsFirst(failure))
        with pytest.raises((DegradedResponse, ConfigurationError)):
            _call(entry, watched.model, HELLO)
        assert watched.of(ModelRequestEvent) == []
        invocations = watched.of(ModelInvocationEvent)
        assert [event.outcome for event in invocations] == [
            ModelInvocationOutcome.FAILED
        ]
        assert invocations[0].error_type == error_type
        assert invocations[0].usage is None
        assert invocations[0].request_digest == DIGEST_UNAVAILABLE
        assert invocations[0].message_count == 0

    @pytest.mark.parametrize("entry", ["astream", "stream"])
    def test_a_failed_settle_on_a_stream_entry_publishes_no_invocation(
        self, entry: str
    ) -> None:
        watched = _Watched(_ReadsFirst(ConnectionError("the server is down")))
        with pytest.raises(DegradedResponse):
            _call(entry, watched.model, HELLO)
        assert watched.events == []

    @pytest.mark.parametrize("entry", ONE_SHOT_ENTRIES)
    def test_a_success_publishes_one_invocation_for_the_call(self, entry: str) -> None:
        watched = _Watched(_ReadsFirst(ConnectionError("the server is down")))
        with pytest.raises(DegradedResponse):
            _call(entry, watched.model, HELLO)
        _call(entry, watched.model, HELLO)
        invocations = watched.of(ModelInvocationEvent)
        assert [event.outcome for event in invocations] == [
            ModelInvocationOutcome.FAILED,
            ModelInvocationOutcome.COMPLETED,
        ]
        assert invocations[1].request_digest == request_digest(HELLO)
        assert len(watched.of(ModelRequestEvent)) == 1

    @pytest.mark.parametrize(
        "junk",
        [None, 5, [object()], _RaisesWhenWalked()],
        ids=["none", "an int", "a list of junk", "a list that raises when walked"],
    )
    def test_a_failed_settle_reads_no_messages(self, junk: Any) -> None:
        watched = _Watched(_ReadsFirst(ConnectionError("the server is down")))

        async def call() -> None:
            with cost_budget_scope(_priced_budget()):
                await watched.model.ainvoke(junk)

        with pytest.raises(DegradedResponse):
            asyncio.run(asyncio.wait_for(call(), 5))
        assert len(watched.of(ModelInvocationEvent)) == 1

    def test_a_failed_settle_leaves_the_budget_as_it_found_it(self) -> None:
        budget = _priced_budget()
        model = ChatModel(_ReadsFirst(ConnectionError("the server is down")))

        async def call() -> None:
            with cost_budget_scope(budget):
                await model.ainvoke(HELLO)

        with pytest.raises(DegradedResponse):
            asyncio.run(asyncio.wait_for(call(), 5))
        assert budget.reserved_usd == 0.0
        assert budget.session_spent_usd == 0.0
        assert budget.day_spent_usd == 0.0

    @pytest.mark.parametrize("spent", [1.0, 2.0], ids=["at the ceiling", "past it"])
    def test_a_budget_out_of_room_does_not_hide_a_failed_settle(
        self, spent: float, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "day.json"
        budget = _priced_budget(session_usd_ceiling=1.0, day_ledger_path=ledger)
        budget.settle_usd(spent)
        written = ledger.read_bytes()
        watched = _Watched(_ReadsFirst(ConnectionError("the server is down")))

        async def call() -> None:
            with cost_budget_scope(budget):
                await watched.model.ainvoke(HELLO)

        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(asyncio.wait_for(call(), 5))
        assert caught.value.kind is DegradedResponse.Kind.CONNECTION
        invocations = watched.of(ModelInvocationEvent)
        assert [event.outcome for event in invocations] == [
            ModelInvocationOutcome.FAILED
        ]
        assert invocations[0].error_type == "DegradedResponse"
        assert ledger.read_bytes() == written

    def test_a_failed_settle_never_reaches_the_ledger(self, tmp_path: Path) -> None:
        budget = _priced_budget(day_ledger_path=tmp_path / "day.json")
        model = ChatModel(_ReadsFirst(ConnectionError("the server is down")))

        async def call() -> None:
            with cost_budget_scope(budget):
                await model.ainvoke(HELLO)

        with pytest.raises(DegradedResponse):
            asyncio.run(asyncio.wait_for(call(), 5))
        assert list(tmp_path.iterdir()) == []

    def test_a_refused_gate_after_a_settle_publishes_no_invocation(self) -> None:
        watched = _Watched(_ReadsFirst())
        with pytest.raises(ConfigurationError):
            _call("ainvoke", watched.model, [_forged_role()])
        assert watched.adapter.settles == 1
        assert watched.of(ModelInvocationEvent) == []

    def test_a_dead_show_on_ollama_is_one_failed_invocation_per_call(self) -> None:
        async def dead(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("the server is down", request=request)

        adapter = OllamaAdapter("llama3")
        use_client(adapter, httpx.AsyncClient(transport=httpx.MockTransport(dead)))
        watched = _Watched(adapter)
        for _ in range(3):
            with pytest.raises(DegradedResponse) as caught:
                asyncio.run(asyncio.wait_for(watched.model.ainvoke(HELLO), 5))
            assert caught.value.kind is DegradedResponse.Kind.CONNECTION
        assert watched.of(ModelRequestEvent) == []
        invocations = watched.of(ModelInvocationEvent)
        assert [event.outcome for event in invocations] == (
            [ModelInvocationOutcome.FAILED] * 3
        )
        assert {event.provider for event in invocations} == {"ollama"}
        assert {event.error_type for event in invocations} == {"DegradedResponse"}

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_an_adapter_that_leaves_the_default_just_runs(self, entry: str) -> None:
        adapter = _Bare()
        _call(entry, ChatModel(adapter), HELLO)
        assert adapter.generated == 1

    def test_the_default_answers_none_for_an_adapter_with_nothing_to_read(self) -> None:
        assert asyncio.run(asyncio.wait_for(_Bare().settle(), 5)) is None
