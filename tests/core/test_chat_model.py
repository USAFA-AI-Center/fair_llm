# <NOT_REVIEWED>
"""ChatModel driving an AbstractModelAdapter, over ScriptedAdapter and inline adapters.

No shipped adapter and no model: each failure path has a small adapter written
in this file, the way an adopter would write one.
"""

import asyncio
import contextvars
import dataclasses
import inspect
import json
import threading
from collections.abc import AsyncIterator, Iterator, Mapping
from types import SimpleNamespace
from typing import Any, Callable, List, Optional, Sequence, Tuple

import pytest

from fairlib import (
    AbstractChatModel,
    AbstractModelAdapter,
    AdapterError,
    AddedNullsRemovedEvent,
    AgentEventBus,
    ChatModel,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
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
    RenderedPrompt,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    ToolSpec,
    Usage,
    UsageDelta,
)
from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.config_schemas import APIKeys, ModelSettings
from fairlib.core.events import ModelInvocationOutcome, StreamSource
from fairlib.core.json_utils import plain_data
from fairlib.core.message import (
    DoneReason,
    MediaBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from fairlib.core.streaming import consume_model_stream
from fairlib.modules.mal import model_manager as manager_module

CONVERSATION = [Message.system("Be brief."), Message.user("Hello")]
USAGE = Usage(prompt_tokens=3, completion_tokens=2, done_reason=DoneReason.STOP)
SO_FAR = Usage(prompt_tokens=3, completion_tokens=1)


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


class _HostileMapping(Mapping):
    """A mapping whose own methods raise, as a caller's mapping subclass may."""

    def __getitem__(self, key: str) -> Any:
        raise RuntimeError("hostile keys")

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("hostile keys")

    def __len__(self) -> int:
        return 1


class _Declared(AbstractModelAdapter):
    """The declarations and a prepare that keeps the request; generate is left out."""

    capabilities = _capabilities()

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        return PreparedRequest(request, tuple(m.role for m in request.messages))

    def get_model_capabilities(self) -> ModelCapabilities:
        return self.capabilities

    def describe_config(self) -> ModelDescription:
        return ModelDescription("Inline", "inline-model", "inline", {})

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return ()

    def estimate_token_count(self, text: str) -> int:
        return len(text)

    def control_token_texts(self) -> frozenset[str]:
        return frozenset()


class _Yields(_Declared):
    """Yields what it was given, raising any exception in the list, and records closing."""

    def __init__(self, *steps: Any, payload: Any = None) -> None:
        self.steps = steps
        self.closed = 0
        self.payload = payload
        self.requests: List[ModelRequest] = []

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        self.requests.append(request)
        prepared = super().prepare(request, stream=stream)
        if self.payload is None:
            return prepared
        return PreparedRequest(self.payload, prepared.roles)

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        try:
            for step in self.steps:
                if isinstance(step, BaseException):
                    raise step
                yield step
        finally:
            self.closed += 1


def _hello(usage: Optional[Usage] = USAGE) -> _Yields:
    return _Yields(
        TextDelta("Hel"),
        TextDelta("lo"),
        ModelFinished(Message.assistant("Hello"), usage),
    )


class _Bound:
    """A model bound to a bus, with the events it published."""

    def __init__(
        self,
        adapter: AbstractModelAdapter,
        *,
        capture: bool = False,
    ) -> None:
        self.adapter = adapter
        self.model = ChatModel(adapter, capture_rendered_prompt=capture)
        self.requests: List[ModelRequestEvent] = []
        self.invocations: List[ModelInvocationEvent] = []
        self.bus = AgentEventBus()
        self.bus.subscribe(ModelRequestEvent, self.requests.append)
        self.bus.subscribe(ModelInvocationEvent, self.invocations.append)
        self.model.bind_event_bus(self.bus)

    async def stream(self) -> List[Message]:
        return [chunk async for chunk in self.model.astream(CONVERSATION)]


# The adopter's proof: a bare subclass with only the abstract members.


class _FakeHttp:
    """Stands in for the provider's HTTP client."""

    async def post(self, body: dict) -> AsyncIterator[str]:
        for word in ("All ", "good"):
            await asyncio.sleep(0)
            yield word


class _AdoptersAdapter(AbstractModelAdapter):
    """A provider's adapter as an adopter writes it: no helper, no ordering rule."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.client = _FakeHttp()

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        turns = [
            {"role": message.role, "content": message.text}
            for message in request.messages
        ]
        body = {"model": self.model_name, "turns": turns, "stream": stream}
        body.update(request.options)
        return PreparedRequest(
            body, tuple(message.role for message in request.messages)
        )

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        assert isinstance(payload, dict)
        parts = []
        async for word in self.client.post(payload):
            parts.append(word)
            yield TextDelta(word)
        usage = Usage(prompt_tokens=len(payload["turns"]), completion_tokens=len(parts))
        yield ModelFinished(Message.assistant("".join(parts)), usage)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=8192,
            generation_options=frozenset({"max_tokens"}),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="AdoptersAdapter",
            model_name=self.model_name,
            provider="adopter",
            adapter_kwargs={},
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return (("api.adopter.example", 443),)

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    def control_token_texts(self) -> frozenset[str]:
        return frozenset()


class TestTheAdoptersPath:
    def test_the_adapter_fits_in_about_sixty_lines_with_no_helper_call(self) -> None:
        source = inspect.getsource(_AdoptersAdapter)
        assert len(source.splitlines()) <= 60
        assert "self._" not in source

    def test_only_the_abstract_members_are_needed(self) -> None:
        assert AbstractModelAdapter.__abstractmethods__ == {
            "prepare",
            "generate",
            "get_model_capabilities",
            "describe_config",
            "estimate_token_count",
            "network_egress",
        }

    async def _drive(self) -> None:
        bound = _Bound(_AdoptersAdapter("m"), capture=True)
        reply = await bound.model.ainvoke(CONVERSATION, max_tokens=5)
        assert reply.text == "All good"
        assert reply.usage == Usage(prompt_tokens=2, completion_tokens=2)
        assert [event.roles for event in bound.requests] == [("system", "user")]
        rendered = bound.requests[0].rendered
        assert rendered is not None
        assert json.loads(rendered)["max_tokens"] == 5
        result = await consume_model_stream(
            bound.model, CONVERSATION, events=None, source=StreamSource.PLANNER
        )
        assert result.text == "All good"
        assert result.usage == Usage(prompt_tokens=2, completion_tokens=2)

    def test_the_bare_adapter_replies_streams_and_is_captured(self) -> None:
        asyncio.run(self._drive())


class TestConstruction:
    def test_it_is_a_chat_model_so_callers_keep_working(self) -> None:
        assert isinstance(ChatModel(ScriptedAdapter(["x"])), AbstractChatModel)

    @pytest.mark.parametrize("value", [object(), "adapter", None, AbstractChatModel])
    def test_anything_but_an_adapter_is_refused(self, value: object) -> None:
        with pytest.raises(ConfigurationError, match="AbstractModelAdapter"):
            ChatModel(value)  # type: ignore[arg-type]

    def test_capture_must_be_a_bool(self) -> None:
        with pytest.raises(ConfigurationError, match="capture_rendered_prompt"):
            ChatModel(ScriptedAdapter(["x"]), capture_rendered_prompt=1)  # type: ignore[arg-type]

    def test_the_declarations_come_from_the_adapter(self) -> None:
        adapter = _Yields()
        model = ChatModel(adapter)
        assert model.get_model_capabilities() is _Declared.capabilities
        assert model.describe_config().provider == "inline"
        assert model.estimate_token_count("four") == 4

    def test_control_tokens_refuse_until_declared(self) -> None:
        class _Undeclared(_Yields):
            control_token_texts = AbstractModelAdapter.control_token_texts

        with pytest.raises(ConfigurationError, match="control-token"):
            ChatModel(_Undeclared()).control_token_texts()
        assert ChatModel(ScriptedAdapter(["x"])).control_token_texts() == frozenset()

    def test_the_schema_refusal_is_the_adapters_and_refuses_by_default(self) -> None:
        reason = ChatModel(_hello()).response_schema_refusal({"type": "object"})
        assert isinstance(reason, str) and reason

        class _Dialect(_Yields):
            def response_schema_refusal(self, schema: Any) -> Optional[str]:
                return None

        assert ChatModel(_Dialect()).response_schema_refusal({"type": "object"}) is None

    def test_capture_is_reported_in_the_description_only_when_on(self) -> None:
        off = ChatModel(ScriptedAdapter(["x"])).describe_config()
        on = ChatModel(
            ScriptedAdapter(["x"]), capture_rendered_prompt=True
        ).describe_config()
        assert "capture_rendered_prompt" not in off.adapter_kwargs
        assert on.adapter_kwargs["capture_rendered_prompt"] is True


class TestReplies:
    def test_ainvoke_returns_the_message_of_the_finish(self) -> None:
        message = Message.assistant("Hello", metadata={"k": "v"}, usage=USAGE)
        model = ChatModel(_Yields(ModelFinished(message)))
        assert asyncio.run(model.ainvoke(CONVERSATION)) is message

    def test_the_usage_of_the_finish_rides_on_the_reply(self) -> None:
        reply = asyncio.run(ChatModel(_hello()).ainvoke(CONVERSATION))
        assert (reply.role, reply.text, reply.usage) == ("assistant", "Hello", USAGE)

    def test_a_finish_with_no_text_takes_the_joined_deltas(self) -> None:
        adapter = _Yields(
            TextDelta("a"),
            TextDelta("b"),
            ModelFinished(Message.assistant("", metadata={"k": 1})),
        )
        reply = asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION))
        assert reply.text == "ab"
        assert reply.metadata["k"] == 1

    def test_the_options_and_messages_reach_prepare(self) -> None:
        adapter = _hello()
        adapter.capabilities = _capabilities(
            generation_options=frozenset({"temperature"})
        )
        asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION, temperature=0.5))
        request = adapter.requests[0]
        assert request.options == {"temperature": 0.5}
        assert request.tools == ()
        assert request.capture is False
        assert all(a is b for a, b in zip(request.messages, CONVERSATION))

    def test_a_message_reaches_the_payload_unchanged(self) -> None:
        image = Message(
            role="user",
            content=(TextBlock("look"), MediaBlock("image/png", b"\x89PNG")),
            metadata={"source": "test"},
        )

        class _Keeps(_Declared):
            capabilities = _capabilities(vision=True)

            def __init__(self) -> None:
                self.seen: List[object] = []

            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                self.seen.append(payload)
                yield ModelFinished(Message.assistant("ok"))

        adapter = _Keeps()
        asyncio.run(ChatModel(adapter).ainvoke([image]))
        payload = adapter.seen[0]
        assert isinstance(payload, ModelRequest)
        assert payload.messages[0] is image


class TestStreams:
    def test_chunks_are_messages_that_join_to_the_reply(self) -> None:
        chunks = asyncio.run(_Bound(_hello()).stream())
        assert all(isinstance(chunk, Message) for chunk in chunks)
        assert [chunk.text for chunk in chunks] == ["Hel", "lo", ""]
        assert [chunk.usage for chunk in chunks] == [None, None, USAGE]

    def test_a_stream_with_no_usage_ends_on_its_last_delta(self) -> None:
        chunks = asyncio.run(_Bound(_hello(usage=None)).stream())
        assert [chunk.text for chunk in chunks] == ["Hel", "lo"]

    def test_a_finish_with_no_deltas_delivers_its_text_in_one_chunk(self) -> None:
        adapter = _Yields(ModelFinished(Message.assistant("whole"), USAGE))
        chunks = asyncio.run(_Bound(adapter).stream())
        assert [(chunk.text, chunk.usage) for chunk in chunks] == [("whole", USAGE)]

    def test_consume_model_stream_reads_the_chunks(self) -> None:
        result = asyncio.run(
            consume_model_stream(
                ChatModel(_hello()),
                CONVERSATION,
                events=None,
                source=StreamSource.PLANNER,
            )
        )
        assert (result.text, result.usage) == ("Hello", USAGE)

    def test_prepare_is_told_a_stream_from_a_reply(self) -> None:
        seen: List[bool] = []

        class _Told(_Yields):
            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                seen.append(stream)
                return super().prepare(request, stream=stream)

        finish = ModelFinished(Message.assistant("x"))
        asyncio.run(ChatModel(_Told(finish)).ainvoke(CONVERSATION))
        asyncio.run(_Bound(_Told(finish)).stream())
        assert seen == [False, True]


class TestUsageDelta:
    def test_a_stream_gives_a_chunk_with_no_content_carrying_it(self) -> None:
        bound = _Bound(
            _Yields(
                TextDelta("Hi"),
                UsageDelta(SO_FAR),
                ModelFinished(Message.assistant("Hi"), USAGE),
            )
        )
        chunks = asyncio.run(bound.stream())
        assert [(chunk.text, chunk.usage) for chunk in chunks] == [
            ("Hi", None),
            ("", SO_FAR),
            ("", USAGE),
        ]

    def test_a_reply_with_a_usage_on_its_finish_keeps_that_usage(self) -> None:
        adapter = _Yields(
            UsageDelta(SO_FAR), ModelFinished(Message.assistant("Hi"), USAGE)
        )
        assert asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION)).usage == USAGE

    def test_a_reply_whose_message_holds_usage_keeps_that_usage(self) -> None:
        adapter = _Yields(
            UsageDelta(SO_FAR), ModelFinished(Message.assistant("Hi", usage=USAGE))
        )
        assert asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION)).usage == USAGE

    def test_a_reply_with_no_other_usage_takes_the_last_running_total(self) -> None:
        later = Usage(prompt_tokens=3, completion_tokens=4)
        adapter = _Yields(
            UsageDelta(SO_FAR),
            UsageDelta(later),
            ModelFinished(Message.assistant("Hi")),
        )
        assert asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION)).usage == later

    def test_a_stream_with_no_other_usage_ends_on_the_last_running_total(self) -> None:
        bound = _Bound(
            _Yields(UsageDelta(SO_FAR), ModelFinished(Message.assistant("")))
        )
        assert asyncio.run(bound.stream())[-1].usage == SO_FAR


class TestThinkingAndToolCalls:
    def test_thinking_stays_out_of_the_text(self) -> None:
        adapter = _Yields(
            ThinkingDelta("hm"),
            ThinkingDelta("m"),
            TextDelta("Hi"),
            ModelFinished(Message.assistant("Hi")),
        )
        chunks = asyncio.run(_Bound(adapter).stream())
        assert [chunk.text for chunk in chunks] == ["", "", "Hi"]
        assert chunks[0].content == (ThinkingBlock("hm"),)
        reply = asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION))
        assert reply.text == "Hi"
        assert reply.content[0] == ThinkingBlock("hmm")

    def test_a_finish_holding_thinking_keeps_its_token(self) -> None:
        block = ThinkingBlock("hmm", token="signed")
        message = Message(role="assistant", content=(block, TextBlock("Hi")))
        adapter = _Yields(ThinkingDelta("hmm"), ModelFinished(message))
        reply = asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION))
        assert reply is message
        chunks = asyncio.run(_Bound(_Yields(ModelFinished(message))).stream())
        assert chunks[-1].content == (block, TextBlock("Hi"))

    def test_tool_call_fragments_join_into_the_reply(self) -> None:
        adapter = _Yields(
            ToolCallDelta("c1", "add", '{"a":'),
            ToolCallDelta("c2", "neg", "{}"),
            ToolCallDelta("c1", None, " 1}"),
            ModelFinished(Message.assistant(""), USAGE),
        )
        reply = asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION))
        assert reply.content == (
            TextBlock(""),
            ToolCallBlock("c1", "add", {"a": 1}),
            ToolCallBlock("c2", "neg", {}),
        )
        assert reply.usage == USAGE
        assert reply.tool_calls is not None and len(reply.tool_calls) == 2

    def test_the_last_chunk_carries_the_tool_calls(self) -> None:
        call = ToolCallBlock("c1", "add", {"a": 1})
        message = Message(role="assistant", content=(call,), usage=USAGE)
        chunks = asyncio.run(_Bound(_Yields(ModelFinished(message))).stream())
        assert chunks[-1].content == (call,)
        assert chunks[-1].usage == USAGE
        fragments = _Yields(
            ToolCallDelta("c1", "add", '{"a": 1}'),
            ModelFinished(Message.assistant("")),
        )
        chunks = asyncio.run(_Bound(fragments).stream())
        assert [c.tool_calls is not None for c in chunks] == [True]

    @pytest.mark.parametrize(
        ("delta", "needle"),
        [
            (ToolCallDelta("c1", "add", '{"a":'), "JSON"),
            (ToolCallDelta("c1", "add", "[1]"), "object"),
            (ToolCallDelta("c1", None, "{}"), "name"),
        ],
    )
    def test_a_tool_call_that_will_not_join_is_refused(
        self, delta: ToolCallDelta, needle: str
    ) -> None:
        adapter = _Yields(delta, ModelFinished(Message.assistant("")))
        with pytest.raises(AdapterError, match=needle) as caught:
            asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION))
        assert caught.value.provider == "inline"

    def test_tools_reach_the_request_on_a_model_that_declares_them(self) -> None:
        tool = ToolSpec("add", "Adds.", {"type": "object"})

        class _Tools(_Yields):
            capabilities = _capabilities(tool_calling=True)

        adapter = _Tools(ModelFinished(Message.assistant("ok")))
        asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION, tools=[tool]))
        assert adapter.requests[0].tools == (
            ToolSpec("add", "Adds.", {"type": "object"}),
        )
        assert adapter.requests[0].options == {}

    def test_a_tool_spec_reaches_the_request_as_it_is(self) -> None:
        class _Tools(_Yields):
            capabilities = _capabilities(tool_calling=True)

        spec = ToolSpec("add", "Adds.", {"type": "object"})
        adapter = _Tools(ModelFinished(Message.assistant("ok")))
        asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION, tools=(spec,)))
        assert adapter.requests[0].tools[0] is spec

    @pytest.mark.parametrize(
        "tools",
        [
            "add",
            None,
            [{"name": "add", "description": "Adds.", "input_schema": {}}],
            ["add"],
        ],
        ids=["text", "none", "an-entry-a-mapping", "an-entry-text"],
    )
    def test_a_tools_keyword_of_anything_but_tool_specs_reaches_no_adapter(
        self, tools: Any
    ) -> None:
        class _Tools(_Yields):
            capabilities = _capabilities(tool_calling=True)

        adapter = _Tools(ModelFinished(Message.assistant("ok")))
        with pytest.raises(ConfigurationError):
            asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION, tools=tools))
        assert adapter.requests == []

    def test_tools_on_a_model_that_declares_none_are_refused(self) -> None:
        adapter = _hello()
        tool = ToolSpec("add", "Adds.", {"type": "object"})
        with pytest.raises(ConfigurationError, match="tool_calling"):
            asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION, tools=[tool]))
        assert adapter.requests == []


class _SeesRequests(_Yields):
    """Records the request events on the bus when generate runs and at each step."""

    def __init__(self, *steps: Any) -> None:
        super().__init__(*steps)
        self.watched: List[ModelRequestEvent] = []
        self.at_start: List[int] = []
        self.after_each: List[int] = []

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.at_start.append(len(self.watched))
        async for step in super().generate(payload):
            yield step
            self.after_each.append(len(self.watched))


class TestOneRequestEvent:
    def test_one_event_on_a_reply_sharing_the_invocation_digest(self) -> None:
        bound = _Bound(_hello())
        asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert len(bound.requests) == 1
        event = bound.requests[0]
        assert event.roles == ("system", "user")
        assert (event.model_name, event.provider) == ("inline-model", "inline")
        assert event.rendered is None
        assert len(bound.invocations) == 1
        assert bound.invocations[0].request_digest == event.request_digest
        assert bound.invocations[0].outcome is ModelInvocationOutcome.COMPLETED

    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_the_request_carries_the_digest_its_event_carries(self, entry: str) -> None:
        adapter = _hello()
        bound = _Bound(adapter)
        call = (
            bound.model.ainvoke(CONVERSATION) if entry == "ainvoke" else bound.stream()
        )
        asyncio.run(asyncio.wait_for(call, 5))
        (request,) = adapter.requests
        (event,) = bound.requests
        assert request.request_digest
        assert request.request_digest == event.request_digest

    def test_one_event_on_a_stream_and_no_invocation_event(self) -> None:
        bound = _Bound(_hello())
        asyncio.run(bound.stream())
        assert len(bound.requests) == 1
        assert bound.invocations == []

    def test_the_event_comes_before_the_first_chunk(self) -> None:
        bound = _Bound(_hello())
        counts: List[int] = []

        async def run() -> None:
            async for _ in bound.model.astream(CONVERSATION):
                counts.append(len(bound.requests))

        asyncio.run(run())
        assert counts[0] == 1

    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_one_event_when_generate_fails_before_its_first_event(
        self, entry: str
    ) -> None:
        bound = _Bound(_Yields(ConnectionError("down")))
        with pytest.raises(DegradedResponse):
            if entry == "ainvoke":
                asyncio.run(bound.model.ainvoke(CONVERSATION))
            else:
                asyncio.run(bound.stream())
        assert len(bound.requests) == 1
        assert bound.requests[0].roles == ("system", "user")

    def test_one_event_when_generate_fails_after_its_first_event(self) -> None:
        bound = _Bound(_Yields(TextDelta("a"), ConnectionError("down")))
        with pytest.raises(DegradedResponse):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert len(bound.requests) == 1

    def test_prepare_failing_publishes_no_event(self) -> None:
        class _Unprepared(_Yields):
            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                raise ValueError("no payload")

        bound = _Bound(_Unprepared())
        with pytest.raises(AdapterError):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert bound.requests == []
        assert [i.outcome for i in bound.invocations] == [ModelInvocationOutcome.FAILED]

    def test_a_refused_stream_still_publishes_once(self) -> None:
        bound = _Bound(_Yields())
        with pytest.raises(AdapterError):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert len(bound.requests) == 1

    @staticmethod
    def _run(bound: _Bound, entry: str) -> None:
        call = (
            bound.model.ainvoke(CONVERSATION) if entry == "ainvoke" else bound.stream()
        )
        asyncio.run(asyncio.wait_for(call, 5))

    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_with_capture_off_the_event_is_out_before_generate_runs(
        self, entry: str
    ) -> None:
        adapter = _SeesRequests(ModelFinished(Message.assistant("x"), USAGE))
        bound = _Bound(adapter)
        adapter.watched = bound.requests
        self._run(bound, entry)
        assert adapter.at_start == [1]
        (event,) = bound.requests
        assert event.rendered is None

    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_with_capture_off_a_failed_first_step_publishes_exactly_one(
        self, entry: str
    ) -> None:
        adapter = _SeesRequests(ConnectionError("down"))
        bound = _Bound(adapter)
        adapter.watched = bound.requests
        with pytest.raises(DegradedResponse):
            self._run(bound, entry)
        assert adapter.at_start == [1]
        assert len(bound.requests) == 1

    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_with_capture_off_it_comes_before_an_adapters_own_event(
        self, entry: str
    ) -> None:
        own = AddedNullsRemovedEvent(provider="inline", paths=("/note",))
        bound = _Bound(_Yields(own, ModelFinished(Message.assistant("x"), USAGE)))
        order: List[str] = []
        bus = AgentEventBus()
        bus.subscribe(ModelRequestEvent, lambda _: order.append("request"))
        bus.subscribe(AddedNullsRemovedEvent, lambda _: order.append("own"))
        bound.model.bind_event_bus(bus)
        self._run(bound, entry)
        assert order == ["request", "own"]

    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_under_capture_the_event_waits_for_the_rendered_prompt(
        self, entry: str
    ) -> None:
        adapter = _SeesRequests(
            RenderedPrompt("<|turn|>Hello"),
            ModelFinished(Message.assistant("x"), USAGE),
        )
        bound = _Bound(adapter, capture=True)
        adapter.watched = bound.requests
        self._run(bound, entry)
        assert adapter.at_start == [0]
        assert adapter.after_each[0] == 1
        (event,) = bound.requests
        assert event.rendered == "<|turn|>Hello"

    def test_the_event_states_the_response_schema_digest(self) -> None:
        class _Dialect(_Yields):
            capabilities = _capabilities(
                generation_options=frozenset({"response_schema"})
            )

            def response_schema_refusal(self, schema: Any) -> Optional[str]:
                return None

        adapter = _Dialect(ModelFinished(Message.assistant("x")))
        bound = _Bound(adapter)
        schema = {"type": "object"}
        asyncio.run(bound.model.ainvoke(CONVERSATION, response_schema=schema))
        assert bound.requests[0].response_schema_digest is not None

    def test_no_bus_means_nothing_is_rendered(self) -> None:
        read: List[str] = []

        class _Watched(dict):
            def items(self) -> Any:
                read.append("items")
                return super().items()

        finish = ModelFinished(Message.assistant("x"))
        model = ChatModel(
            _Yields(finish, payload=_Watched(a=1)), capture_rendered_prompt=True
        )
        assert asyncio.run(model.ainvoke(CONVERSATION)).text == "x"
        assert read == []
        bound = _Bound(_Yields(finish, payload=_Watched(a=1)), capture=True)
        asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert read == ["items"]
        assert bound.requests[0].rendered == '{"a": 1}'

    def test_a_long_stream_writes_the_payload_once(self) -> None:
        read: List[str] = []

        class _Watched(dict):
            def items(self) -> Any:
                read.append("items")
                return super().items()

        adapter = _Yields(
            *(TextDelta(piece) for piece in "abcde"),
            ModelFinished(Message.assistant("abcde")),
            payload=_Watched(a=1),
        )
        bound = _Bound(adapter, capture=True)
        chunks = asyncio.run(bound.stream())
        assert [chunk.text for chunk in chunks] == list("abcde")
        assert read == ["items"]
        assert [event.rendered for event in bound.requests] == ['{"a": 1}']


class TestCapture:
    def test_off_by_default_the_request_says_so_and_nothing_is_rendered(self) -> None:
        bound = _Bound(_hello())
        asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert bound.adapter.requests[0].capture is False  # type: ignore[attr-defined]
        assert bound.requests[0].rendered is None

    def test_on_the_request_says_so_and_rendered_prompt_supplies_the_text(self) -> None:
        adapter = _Yields(
            RenderedPrompt("<|turn|>Hello"),
            TextDelta("x"),
            ModelFinished(Message.assistant("x")),
        )
        bound = _Bound(adapter, capture=True)
        reply = asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert reply.text == "x"
        assert adapter.requests[0].capture is True
        assert [event.rendered for event in bound.requests] == ["<|turn|>Hello"]

    def test_on_with_no_bus_bound_the_request_says_no_one_wants_the_text(self) -> None:
        adapter = _hello()
        model = ChatModel(adapter, capture_rendered_prompt=True)
        asyncio.run(model.ainvoke(CONVERSATION))
        assert adapter.requests[0].capture is False  # type: ignore[attr-defined]

    def test_on_a_bus_bound_after_a_call_asks_for_the_text_on_the_next(self) -> None:
        adapter = _hello()
        model = ChatModel(adapter, capture_rendered_prompt=True)
        asyncio.run(model.ainvoke(CONVERSATION))
        bus = AgentEventBus()
        model.bind_event_bus(bus)
        asyncio.run(model.ainvoke(CONVERSATION))
        model.unbind_event_bus(bus)
        asyncio.run(model.ainvoke(CONVERSATION))
        assert [
            request.capture
            for request in adapter.requests  # type: ignore[attr-defined]
        ] == [False, True, False]

    def test_a_rendered_prompt_never_reaches_a_stream_chunk(self) -> None:
        adapter = _Yields(
            RenderedPrompt("secret"),
            TextDelta("x"),
            ModelFinished(Message.assistant("x")),
        )
        bound = _Bound(adapter, capture=True)
        chunks = asyncio.run(bound.stream())
        assert [chunk.text for chunk in chunks] == ["x"]
        assert bound.requests[0].rendered == "secret"

    def test_a_rendered_prompt_alone_then_a_failure_still_publishes_it(self) -> None:
        adapter = _Yields(RenderedPrompt("text"), ConnectionError("down"))
        bound = _Bound(adapter, capture=True)
        with pytest.raises(DegradedResponse):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert [event.rendered for event in bound.requests] == ["text"]

    def test_an_adapter_with_no_render_is_captured_from_its_payload(self) -> None:
        payload = {"model": "m", "turns": [{"role": "user", "content": "Hi"}]}
        adapter = _Yields(ModelFinished(Message.assistant("x")), payload=payload)
        bound = _Bound(adapter, capture=True)
        asyncio.run(bound.model.ainvoke(CONVERSATION))
        rendered = bound.requests[0].rendered
        assert rendered is not None
        assert json.loads(rendered) == payload

    def test_the_payload_is_captured_when_generate_fails_first(self) -> None:
        adapter = _Yields(ConnectionError("down"), payload={"model": "m"})
        bound = _Bound(adapter, capture=True)
        with pytest.raises(DegradedResponse):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert bound.requests[0].rendered == '{"model": "m"}'

    def test_a_leaf_that_is_not_json_shows_its_type_name(self) -> None:
        payload = {"image": b"\x89PNG", "turn": Message.user("hi"), "n": 1}
        adapter = _Yields(ModelFinished(Message.assistant("x")), payload=payload)
        bound = _Bound(adapter, capture=True)
        asyncio.run(bound.model.ainvoke(CONVERSATION))
        rendered = bound.requests[0].rendered
        assert rendered is not None
        assert json.loads(rendered) == {"image": "bytes", "turn": "Message", "n": 1}

    def test_a_payload_that_cannot_be_written_never_fails_the_call(self) -> None:
        cyclic: List[Any] = []
        cyclic.append(cyclic)
        adapter = _Yields(ModelFinished(Message.assistant("x")), payload=cyclic)
        bound = _Bound(adapter, capture=True)
        assert asyncio.run(bound.model.ainvoke(CONVERSATION)).text == "x"
        assert [event.rendered for event in bound.requests] == [None]

    @pytest.mark.parametrize("rendered", ["a" * 40, None])
    def test_the_text_is_bounded_by_the_settings_cap(
        self, rendered: Optional[str], restore_settings_singleton: Any
    ) -> None:
        import fairlib.core.config as config_mod

        config_mod.settings.limits.mal.max_rendered_prompt_chars = 10
        steps: Sequence[Any] = (ModelFinished(Message.assistant("x")),)
        if rendered is not None:
            steps = (RenderedPrompt(rendered), *steps)
        adapter = _Yields(*steps, payload={"body": "b" * 40})
        bound = _Bound(adapter, capture=True)
        asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert bound.requests[0].rendered is not None
        assert len(bound.requests[0].rendered) < 40


class TestTypedFailure:
    def test_a_raw_generate_failure_is_tagged_with_the_provider(self) -> None:
        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(
                ChatModel(_Yields(ConnectionError("down"))).ainvoke(CONVERSATION)
            )
        assert caught.value.provider == "inline"
        assert "down" in str(caught.value)
        assert isinstance(caught.value.__cause__, ConnectionError)

    def test_a_raw_prepare_failure_is_tagged_with_the_provider(self) -> None:
        class _Unprepared(_Yields):
            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                raise KeyError("slot")

        with pytest.raises(AdapterError, match="slot") as caught:
            asyncio.run(ChatModel(_Unprepared()).ainvoke(CONVERSATION))
        assert caught.value.provider == "inline"

    def test_a_prepare_that_loses_a_connection_is_no_degraded_response(self) -> None:
        class _Unprepared(_Yields):
            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                raise ConnectionError("down")

        bound = _Bound(_Unprepared())
        with pytest.raises(AdapterError, match="down") as caught:
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert type(caught.value) is AdapterError
        assert bound.requests == []

    def test_an_exception_whose_text_raises_stays_typed(self) -> None:
        class _Hostile(Exception):
            def __str__(self) -> str:
                raise ValueError("no text")

        with pytest.raises(AdapterError):
            asyncio.run(ChatModel(_Yields(_Hostile())).ainvoke(CONVERSATION))

    def test_a_class_property_cannot_pass_a_raw_exception_as_typed(self) -> None:
        class _Liar(Exception):
            @property
            def __class__(self):  # type: ignore[override]
                return FairlibError

        with pytest.raises(AdapterError):
            asyncio.run(ChatModel(_Yields(_Liar())).ainvoke(CONVERSATION))

    @pytest.mark.parametrize("error", [ConfigurationError("mine"), AdapterError("x")])
    def test_a_fairlib_error_passes_as_raised(self, error: FairlibError) -> None:
        with pytest.raises(type(error)) as caught:
            asyncio.run(ChatModel(_Yields(error)).ainvoke(CONVERSATION))
        assert caught.value is error

    @pytest.mark.parametrize(
        ("steps", "needle"),
        [
            ((), "ModelFinished"),
            ((TextDelta("a"),), "ModelFinished"),
            (
                (
                    ModelFinished(Message.assistant("a")),
                    ModelFinished(Message.assistant("b")),
                ),
                "after",
            ),
            (
                (ModelFinished(Message.assistant("a")), TextDelta("late")),
                "after",
            ),
            (
                (
                    ModelFinished(Message.assistant("a")),
                    AddedNullsRemovedEvent(provider="inline", paths=("/a",)),
                ),
                "after",
            ),
            ((TextDelta("a"), RenderedPrompt("late")), "RenderedPrompt"),
            ((RenderedPrompt("a"), RenderedPrompt("b")), "RenderedPrompt"),
            (("a bare string",), "str"),
            ((None,), "NoneType"),
        ],
    )
    @pytest.mark.parametrize("entry", ["ainvoke", "astream"])
    def test_a_stream_that_breaks_the_contract_is_refused_typed(
        self, entry: str, steps: Sequence[Any], needle: str
    ) -> None:
        adapter = _Yields(*steps)
        bound = _Bound(adapter, capture=True)
        with pytest.raises(AdapterError, match=needle) as caught:
            if entry == "ainvoke":
                asyncio.run(bound.model.ainvoke(CONVERSATION))
            else:
                asyncio.run(bound.stream())
        assert caught.value.provider == "inline"
        assert adapter.closed == 1
        assert len(bound.requests) == 1

    def test_a_rendered_prompt_without_capture_is_refused(self) -> None:
        adapter = _Yields(RenderedPrompt("x"), ModelFinished(Message.assistant("x")))
        with pytest.raises(AdapterError, match="capture"):
            asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION))

    def test_a_generate_that_is_no_iterator_is_refused_typed(self) -> None:
        class _NotIterator(_Declared):
            def generate(self, payload: object) -> Any:
                return 1

        with pytest.raises(AdapterError):
            asyncio.run(ChatModel(_NotIterator()).ainvoke(CONVERSATION))

    def test_a_prepare_that_returns_something_else_is_refused_typed(self) -> None:
        class _Wrong(_Yields):
            def prepare(self, request: ModelRequest, *, stream: bool) -> Any:
                return {"payload": 1}

        with pytest.raises(AdapterError, match="PreparedRequest"):
            asyncio.run(ChatModel(_Wrong()).ainvoke(CONVERSATION))


class _Hangs(_Declared):
    """Waits forever after its first delta, recording what closed it."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self.reached_on_the_loop = asyncio.Event()
        self.closed = threading.Event()

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        try:
            yield TextDelta("a")
            self.reached.set()
            self.reached_on_the_loop.set()
            await asyncio.sleep(3600)
            yield ModelFinished(Message.assistant("a"))
        finally:
            self.closed.set()


class TestClosing:
    def test_a_cancelled_call_passes_cancellation_and_closes_the_iterator(self) -> None:
        adapter = _Hangs()

        async def run() -> None:
            task = asyncio.create_task(ChatModel(adapter).ainvoke(CONVERSATION))
            await asyncio.wait_for(adapter.reached_on_the_loop.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        assert adapter.closed.is_set()

    def test_a_cancel_before_the_first_event_publishes_once(self) -> None:
        class _Waits(_Declared):
            def __init__(self) -> None:
                self.waiting: Optional[asyncio.Event] = None

            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                assert self.waiting is not None
                self.waiting.set()
                await asyncio.sleep(3600)
                yield ModelFinished(Message.assistant("never"))

        adapter = _Waits()
        bound = _Bound(adapter)

        async def run() -> None:
            adapter.waiting = asyncio.Event()
            task = asyncio.create_task(bound.model.ainvoke(CONVERSATION))
            await asyncio.wait_for(adapter.waiting.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        assert len(bound.requests) == 1

    def test_an_abandoned_stream_closes_the_iterator(self) -> None:
        adapter = _Hangs()

        async def run() -> None:
            stream = ChatModel(adapter).astream(CONVERSATION)
            assert (await stream.__anext__()).text == "a"
            await stream.aclose()

        asyncio.run(run())
        assert adapter.closed.is_set()

    def test_a_close_that_fails_never_masks_the_reply(self) -> None:
        class _BadClose:
            def __init__(self) -> None:
                self.items = iter([ModelFinished(Message.assistant("ok"))])

            def __aiter__(self) -> "_BadClose":
                return self

            async def __anext__(self) -> ModelEvent:
                for item in self.items:
                    return item
                raise StopAsyncIteration

            async def aclose(self) -> None:
                raise ValueError("close failed")

        class _Adapter(_Declared):
            def generate(self, payload: object) -> Any:
                return _BadClose()

        assert asyncio.run(ChatModel(_Adapter()).ainvoke(CONVERSATION)).text == "ok"

    def test_a_plain_iterator_with_no_aclose_conforms(self) -> None:
        class _Plain:
            def __init__(self) -> None:
                self.items = iter(
                    [TextDelta("a"), ModelFinished(Message.assistant("a"))]
                )

            def __aiter__(self) -> "_Plain":
                return self

            async def __anext__(self) -> ModelEvent:
                for item in self.items:
                    return item
                raise StopAsyncIteration

        class _Adapter(_Declared):
            def generate(self, payload: object) -> Any:
                return _Plain()

        assert asyncio.run(ChatModel(_Adapter()).ainvoke(CONVERSATION)).text == "a"


class _Recorded:
    """An iterator with no generator machinery, so only an explicit close reaches it."""

    def __init__(self, *steps: Any) -> None:
        self.steps = iter(steps)
        self.closes = 0

    def __aiter__(self) -> "_Recorded":
        return self

    async def __anext__(self) -> Any:
        for step in self.steps:
            if isinstance(step, BaseException):
                raise step
            return step
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closes += 1


class TestTheIteratorIsClosedExplicitly:
    def _adapter(self, *steps: Any) -> Any:
        iterator = _Recorded(*steps)

        class _Adapter(_Declared):
            def generate(self, payload: object) -> Any:
                return iterator

        return _Adapter(), iterator

    @pytest.mark.parametrize(
        "steps",
        [
            (TextDelta("a"), ModelFinished(Message.assistant("a"))),
            (ConnectionError("down"),),
            (ModelFinished(Message.assistant("a")), TextDelta("late")),
            ("no event",),
            (),
        ],
        ids=["reply", "raw failure", "after the finish", "no event", "no finish"],
    )
    def test_on_every_outcome_of_a_reply(self, steps: Sequence[Any]) -> None:
        adapter, iterator = self._adapter(*steps)
        try:
            asyncio.run(ChatModel(adapter).ainvoke(CONVERSATION))
        except AdapterError:
            pass
        assert iterator.closes == 1

    def test_when_a_stream_is_abandoned(self) -> None:
        adapter, iterator = self._adapter(
            TextDelta("a"), TextDelta("b"), ModelFinished(Message.assistant("ab"))
        )

        async def run() -> None:
            stream = ChatModel(adapter).astream(CONVERSATION)
            await stream.__anext__()
            await stream.aclose()

        asyncio.run(run())
        assert iterator.closes == 1

    def test_a_generator_is_closed_before_the_failure_reaches_the_caller(self) -> None:
        adapter = _Yields(ModelFinished(Message.assistant("a")), TextDelta("late"))

        async def run() -> int:
            with pytest.raises(AdapterError):
                await ChatModel(adapter).ainvoke(CONVERSATION)
            return adapter.closed

        assert asyncio.run(run()) == 1


class TestBudget:
    def _budget(self) -> CostBudget:
        return CostBudget(
            session_usd_ceiling=0.0,
            day_usd_ceiling=0.0,
            rates=CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0),
        )

    def test_a_reply_is_charged_once_with_one_invocation_event(self) -> None:
        budget = self._budget()
        bound = _Bound(_hello())
        with cost_budget_scope(budget):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert budget.session_spent_usd == 5.0
        assert budget.reserved_usd == 0.0
        assert len(bound.invocations) == 1
        assert bound.invocations[0].usage == USAGE

    def test_a_failed_call_is_released_uncharged(self) -> None:
        budget = self._budget()
        bound = _Bound(_Yields(ConnectionError("down")))
        with cost_budget_scope(budget), pytest.raises(DegradedResponse):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert bound.invocations[0].outcome is ModelInvocationOutcome.FAILED

    def test_a_billed_failure_is_charged_its_usage(self) -> None:
        budget = self._budget()
        refused = DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "refused",
            provider="inline",
            usage=USAGE,
        )
        bound = _Bound(_Yields(refused))
        with cost_budget_scope(budget), pytest.raises(DegradedResponse):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert budget.session_spent_usd == 5.0

    def test_a_consumed_stream_is_charged_once(self) -> None:
        budget = self._budget()
        model = ChatModel(_hello())
        with cost_budget_scope(budget):
            asyncio.run(
                consume_model_stream(
                    model, CONVERSATION, events=None, source=StreamSource.PLANNER
                )
            )
            assert budget.session_spent_usd == 5.0
            assert budget.reserved_usd == 0.0

    def _consume(self, budget: CostBudget, adapter: AbstractModelAdapter) -> None:
        model = ChatModel(adapter)
        with cost_budget_scope(budget):
            asyncio.run(
                consume_model_stream(
                    model, CONVERSATION, events=None, source=StreamSource.PLANNER
                )
            )

    def test_a_stream_failing_after_a_usage_delta_is_charged_it(self) -> None:
        budget = self._budget()
        adapter = _Yields(
            TextDelta("Hi"), UsageDelta(SO_FAR), ConnectionError("cut off")
        )
        with pytest.raises(DegradedResponse):
            self._consume(budget, adapter)
        assert budget.session_spent_usd == 4.0
        assert budget.reserved_usd == 0.0

    def test_a_failed_stream_is_charged_the_running_total_not_a_sum(self) -> None:
        budget = self._budget()
        adapter = _Yields(
            UsageDelta(SO_FAR),
            UsageDelta(Usage(prompt_tokens=3, completion_tokens=4)),
            ConnectionError("cut off"),
        )
        with pytest.raises(DegradedResponse):
            self._consume(budget, adapter)
        assert budget.session_spent_usd == 7.0

    def test_a_stream_failing_before_any_usage_delta_is_released(self) -> None:
        budget = self._budget()
        with pytest.raises(DegradedResponse):
            self._consume(budget, _Yields(TextDelta("Hi"), ConnectionError("cut off")))
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0

    def test_a_finish_with_no_usage_is_charged_the_last_usage_delta(self) -> None:
        budget = self._budget()
        adapter = _Yields(UsageDelta(SO_FAR), ModelFinished(Message.assistant("Hi")))
        bound = _Bound(adapter)
        with cost_budget_scope(budget):
            asyncio.run(bound.model.ainvoke(CONVERSATION))
        assert budget.session_spent_usd == 4.0
        assert bound.invocations[0].usage == SO_FAR

    def test_a_finish_with_usage_is_charged_once_over_its_usage_deltas(self) -> None:
        budget = self._budget()
        adapter = _Yields(
            UsageDelta(SO_FAR), ModelFinished(Message.assistant("Hi"), USAGE)
        )
        self._consume(budget, adapter)
        assert budget.session_spent_usd == 5.0


_CALLER: contextvars.ContextVar[str] = contextvars.ContextVar("caller", default="none")


class TestSyncEntries:
    def _in_a_thread(self, work: Callable[[], Any]) -> Any:
        results: List[Any] = []
        errors: List[BaseException] = []

        def run() -> None:
            try:
                results.append(work())
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        if errors:
            raise errors[0]
        return results[0]

    def test_invoke_from_a_plain_thread(self) -> None:
        model = ChatModel(_hello())
        reply = self._in_a_thread(lambda: model.invoke(CONVERSATION))
        assert (reply.text, reply.usage) == ("Hello", USAGE)

    def test_invoke_from_inside_a_running_loop(self) -> None:
        model = ChatModel(_hello())

        async def run() -> Message:
            return model.invoke(CONVERSATION)

        assert asyncio.run(run()).text == "Hello"

    def test_stream_from_a_plain_thread(self) -> None:
        model = ChatModel(_hello())
        chunks = self._in_a_thread(lambda: list(model.stream(CONVERSATION)))
        assert [chunk.text for chunk in chunks] == ["Hel", "lo", ""]
        assert chunks[-1].usage == USAGE

    def test_stream_from_inside_a_running_loop(self) -> None:
        model = ChatModel(_hello())

        async def run() -> List[Message]:
            return list(model.stream(CONVERSATION))

        assert "".join(c.text for c in asyncio.run(run())) == "Hello"

    def test_one_instance_serves_a_thread_a_running_loop_and_a_coroutine(self) -> None:
        adapter = ScriptedAdapter(["one", "two", "three", "four", "five"])
        model = ChatModel(adapter)
        seen = [self._in_a_thread(lambda: model.invoke(CONVERSATION)).text]

        async def run() -> None:
            seen.append(model.invoke(CONVERSATION).text)
            seen.append((await model.ainvoke(CONVERSATION)).text)
            seen.append("".join(c.text for c in model.stream(CONVERSATION)))

        asyncio.run(run())
        seen.append("".join(c.text for c in model.stream(CONVERSATION)))
        assert seen == ["one", "two", "three", "four", "five"]

    @pytest.mark.parametrize("entry", ["invoke", "stream"])
    def test_a_failure_reaches_the_sync_caller_typed(self, entry: str) -> None:
        model = ChatModel(_Yields(ConnectionError("down")))
        with pytest.raises(DegradedResponse, match="down"):
            if entry == "invoke":
                model.invoke(CONVERSATION)
            else:
                list(model.stream(CONVERSATION))

    def test_a_failure_after_chunks_reaches_the_sync_stream_after_them(self) -> None:
        model = ChatModel(_Yields(TextDelta("a"), ConnectionError("down")))
        seen = []
        with pytest.raises(DegradedResponse):
            for chunk in model.stream(CONVERSATION):
                seen.append(chunk.text)
        assert seen == ["a"]

    def test_an_abandoned_sync_stream_closes_the_iterator(self) -> None:
        adapter = _Hangs()
        stream = ChatModel(adapter).stream(CONVERSATION)
        assert next(stream).text == "a"
        assert adapter.reached.wait(5)
        stream.close()
        assert adapter.closed.wait(5)

    def test_the_call_runs_in_the_callers_context(self) -> None:
        seen: List[str] = []

        class _Reads(_Declared):
            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                seen.append(_CALLER.get())
                yield ModelFinished(Message.assistant("x"))

        model = ChatModel(_Reads())
        token = _CALLER.set("the caller")
        try:
            model.invoke(CONVERSATION)
            list(model.stream(CONVERSATION))
        finally:
            _CALLER.reset(token)
        assert seen == ["the caller", "the caller"]

    def test_the_sync_entries_publish_one_request_each(self) -> None:
        adapter = ScriptedAdapter(["one", "two"])
        bound = _Bound(adapter)
        bound.model.invoke(CONVERSATION)
        list(bound.model.stream(CONVERSATION))
        assert len(bound.requests) == 2
        assert len(bound.invocations) == 1


class TestConcurrency:
    def test_one_instance_serves_concurrent_calls(self) -> None:
        class _Echo(_Declared):
            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                return PreparedRequest(
                    request.messages[-1].text, tuple(m.role for m in request.messages)
                )

            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                await asyncio.sleep(0)
                assert isinstance(payload, str)
                yield TextDelta(payload)
                await asyncio.sleep(0)
                yield ModelFinished(Message.assistant(payload))

        bound = _Bound(_Echo())
        words = [f"word{number}" for number in range(25)]

        async def run() -> List[str]:
            calls = [bound.model.ainvoke([Message.user(word)]) for word in words]
            return [reply.text for reply in await asyncio.gather(*calls)]

        assert asyncio.run(run()) == words
        assert len(bound.requests) == len(words)
        assert len(bound.invocations) == len(words)
        assert len({event.request_digest for event in bound.requests}) == len(words)


class TestModelManager:
    def _manager(self, monkeypatch: Any, factory: Any, **kwargs: Any) -> ModelManager:
        monkeypatch.setitem(manager_module._PROVIDERS, "scripted", factory)
        return ModelManager(
            SimpleNamespace(
                models={
                    "row": ModelSettings(
                        provider="scripted", model_name="m", kwargs=kwargs
                    )
                },
                default_model="row",
                api_keys=APIKeys(),
                llm=SimpleNamespace(timeout=None),
            )
        )

    class _Built(_Declared):
        def __init__(self, model_name: str, timeout: Any) -> None:
            self.model_name = model_name

        async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
            yield ModelFinished(Message.assistant("built"))

    def test_a_built_adapter_is_wrapped_and_cached(self, monkeypatch: Any) -> None:
        manager = self._manager(monkeypatch, self._Built)
        model = manager.get_model("row")
        assert isinstance(model, ChatModel)
        assert manager.get_model() is model
        assert asyncio.run(model.ainvoke(CONVERSATION)).text == "built"

    def test_capture_in_a_settings_row_reaches_the_chat_model(
        self, monkeypatch: Any
    ) -> None:
        manager = self._manager(monkeypatch, self._Built, capture_rendered_prompt=True)
        assert manager.get_model("row").capture_rendered_prompt is True

    def test_a_row_without_capture_leaves_it_off(self, monkeypatch: Any) -> None:
        manager = self._manager(monkeypatch, self._Built)
        assert manager.get_model("row").capture_rendered_prompt is False

    def test_a_factory_returning_a_chat_model_is_left_alone(
        self, monkeypatch: Any
    ) -> None:
        made = ChatModel(ScriptedAdapter(["x"]))

        def factory(model_name: str, timeout: Any, options: Any) -> ChatModel:
            return made

        assert self._manager(monkeypatch, factory).get_model("row") is made

    class _Unmigrated(AbstractChatModel):
        """A model that implements AbstractChatModel itself and takes capture."""

        def __init__(
            self,
            model_name: str,
            timeout: Any,
            options: Any,
            capture_rendered_prompt: bool = False,
        ) -> None:
            self._init_capture_rendered_prompt(capture_rendered_prompt)

        def get_model_capabilities(self) -> ModelCapabilities:
            return _capabilities()

        def describe_config(self) -> ModelDescription:
            return ModelDescription("Unmigrated", "m", "unmigrated", {})

        def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
            return Message.assistant("x")

        async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
            return Message.assistant("x")

        def stream(self, messages: List[Message], **kwargs: Any) -> Any:
            yield Message.assistant("x")

        async def astream(self, messages: List[Message], **kwargs: Any) -> Any:
            yield Message.assistant("x")

    def test_an_unmigrated_model_takes_capture_at_its_constructor(
        self, monkeypatch: Any
    ) -> None:
        manager = self._manager(
            monkeypatch, self._Unmigrated, capture_rendered_prompt=True
        )
        model = manager.get_model("row")
        assert type(model) is self._Unmigrated
        assert model.capture_rendered_prompt is True

    def test_a_function_factory_that_takes_capture_reaches_the_chat_model(
        self, monkeypatch: Any
    ) -> None:
        taken: List[bool] = []

        def factory(
            model_name: str,
            timeout: Any,
            capture_rendered_prompt: bool = False,
        ) -> AbstractModelAdapter:
            taken.append(capture_rendered_prompt)
            return ScriptedAdapter(["x"])

        manager = self._manager(monkeypatch, factory, capture_rendered_prompt=True)
        model = manager.get_model("row")
        assert isinstance(model, ChatModel)
        assert model.capture_rendered_prompt is True
        assert taken == [True]

    def test_a_function_factory_that_does_not_take_capture_is_refused_unbuilt(
        self, monkeypatch: Any
    ) -> None:
        built: List[str] = []

        def factory(model_name: str, timeout: Any) -> AbstractModelAdapter:
            built.append(model_name)
            return ScriptedAdapter(["x"])

        manager = self._manager(monkeypatch, factory, capture_rendered_prompt=True)
        with pytest.raises(ConfigurationError, match="capture_rendered_prompt"):
            manager.get_model("row")
        assert built == []

    def test_capture_no_built_model_can_take_is_refused(self, monkeypatch: Any) -> None:
        made = ChatModel(ScriptedAdapter(["x"]))
        built: List[str] = []

        def factory(model_name: str, timeout: Any, options: Any) -> ChatModel:
            built.append(model_name)
            return made

        manager = self._manager(monkeypatch, factory, capture_rendered_prompt=True)
        with pytest.raises(ConfigurationError, match="capture_rendered_prompt"):
            manager.get_model("row")
        assert built == []

    def test_an_adapter_class_that_takes_capture_holds_it_with_the_chat_model(
        self, monkeypatch: Any
    ) -> None:
        taken: List[bool] = []

        class _Taking(self._Built):
            def __init__(
                self,
                model_name: str,
                timeout: Any,
                capture_rendered_prompt: bool = False,
            ) -> None:
                taken.append(capture_rendered_prompt)
                self.model_name = model_name

        manager = self._manager(monkeypatch, _Taking, capture_rendered_prompt=True)
        assert manager.get_model("row").capture_rendered_prompt is True
        assert taken == [True]

    def test_a_typo_in_a_row_is_still_refused_before_anything_is_built(
        self, monkeypatch: Any
    ) -> None:
        built: List[str] = []

        class _Counted(self._Built):
            def __init__(self, model_name: str, timeout: Any) -> None:
                built.append(model_name)
                self.model_name = model_name

        manager = self._manager(
            monkeypatch, _Counted, capture_rendered_prompt=True, temprature=1
        )
        with pytest.raises(ConfigurationError, match="temprature"):
            manager.get_model("row")
        assert built == []

    def test_anything_else_is_refused(self, monkeypatch: Any) -> None:
        def factory(model_name: str, timeout: Any, options: Any) -> object:
            return object()

        with pytest.raises(ConfigurationError, match="does not implement"):
            self._manager(monkeypatch, factory).get_model("row")


class TestDeclarations:
    def test_input_media_defaults_to_not_declared(self) -> None:
        assert _capabilities().input_media is None

    @pytest.mark.parametrize(
        "value", [["image/png"], "image/png", frozenset({1}), frozenset({""})]
    )
    def test_input_media_is_a_frozenset_of_media_types(self, value: Any) -> None:
        with pytest.raises(ConfigurationError, match="input_media"):
            _capabilities(input_media=value)

    def test_tool_results_may_be_not_yet_known(self) -> None:
        assert _capabilities(tool_results=None).tool_results is None

    @pytest.mark.parametrize("value", [1, "yes", 0.0])
    def test_tool_results_is_refused_when_neither_bool_nor_none(
        self, value: Any
    ) -> None:
        with pytest.raises(ConfigurationError, match="tool_results"):
            _capabilities(tool_results=value)

    def test_the_other_flags_stay_strict_bools(self) -> None:
        with pytest.raises(ConfigurationError, match="vision"):
            _capabilities(vision=None)

    def test_a_tool_turn_is_refused_while_tool_results_is_not_yet_known(self) -> None:
        class _Unknown(_Yields):
            capabilities = _capabilities(tool_results=None)

        turn = Message.tool_result("c1", "out")
        with pytest.raises(ConfigurationError, match="has not yet stated") as caught:
            asyncio.run(ChatModel(_Unknown()).ainvoke([Message.user("q"), turn]))
        assert "does not declare" not in str(caught.value)

    def test_a_tool_turn_on_a_declared_false_names_the_declaration(self) -> None:
        turn = Message.tool_result("c1", "out")
        with pytest.raises(ConfigurationError, match="does not declare") as caught:
            asyncio.run(ChatModel(_Yields()).ainvoke([Message.user("q"), turn]))
        assert "has not yet stated" not in str(caught.value)

    def _image_gate(self, media: str, **declared: Any) -> None:
        class _Media(_Yields):
            capabilities = _capabilities(**declared)

        turn = Message(role="user", content=(MediaBlock(media, b"bytes"),))
        finish = ModelFinished(Message.assistant("seen"))
        asyncio.run(ChatModel(_Media(finish)).ainvoke([turn]))

    def test_the_gate_reads_input_media_first(self) -> None:
        self._image_gate("image/png", input_media=frozenset({"image/png"}))
        self._image_gate(
            "image/png", input_media=frozenset({"image/png"}), vision=False
        )
        with pytest.raises(ConfigurationError, match="image/jpeg"):
            self._image_gate(
                "image/jpeg", input_media=frozenset({"image/png"}), vision=True
            )
        with pytest.raises(ConfigurationError, match="image/png"):
            self._image_gate("image/png", input_media=frozenset(), vision=True)

    def test_the_gate_falls_to_vision_when_input_media_is_none(self) -> None:
        self._image_gate("image/png", vision=True)
        with pytest.raises(ConfigurationError, match="vision"):
            self._image_gate("image/png", vision=False)

    def test_an_empty_declaration_passes_a_turn_with_no_media(self) -> None:
        class _Media(_Yields):
            capabilities = _capabilities(input_media=frozenset())

        finish = ModelFinished(Message.assistant("read"))
        asyncio.run(ChatModel(_Media(finish)).ainvoke([Message.user("text")]))


class TestValueTypes:
    @pytest.mark.parametrize(
        "make",
        [
            lambda: TextDelta(1),
            lambda: ThinkingDelta(None),
            lambda: ToolCallDelta(1, "n", "{}"),
            lambda: ToolCallDelta("c", 1, "{}"),
            lambda: ToolCallDelta("c", "n", None),
            lambda: RenderedPrompt(b"x"),
            lambda: ModelFinished("text"),
            lambda: ModelFinished(Message.user("not the assistant")),
            lambda: ModelFinished(Message.assistant("x"), usage="many"),
            lambda: ModelRequest("text"),
            lambda: ModelRequest((), options=[("a", 1)]),
            lambda: ModelRequest((), capture=1),
            lambda: ModelRequest((), request_digest=1),
            lambda: ModelRequest((), tools=[{"name": "no schema"}]),
            lambda: ModelRequest((), tools=["add"]),
            lambda: ModelRequest(
                (),
                tools=[{"name": "add", "description": "Adds.", "input_schema": {}}],
            ),
            lambda: ToolSpec(1, "Adds.", {}),
            lambda: ToolSpec("add", None, {}),
            lambda: ToolSpec("add", "Adds.", "object"),
            lambda: UsageDelta("many"),
            lambda: UsageDelta(Usage()),
            lambda: UsageDelta(Usage(prompt_tokens=1, done_reason=DoneReason.STOP)),
            lambda: UsageDelta(Usage(prompt_tokens=1, raw_done_reason="stop")),
            lambda: PreparedRequest({}, roles="user"),
            lambda: PreparedRequest({}, roles=("model",)),
        ],
    )
    def test_a_value_of_the_wrong_shape_is_refused(self, make: Any) -> None:
        with pytest.raises(ConfigurationError):
            make()

    def test_they_are_frozen(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            TextDelta("x").text = "y"  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            UsageDelta(SO_FAR).usage = USAGE  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            ToolSpec("add", "Adds.", {}).name = "sub"  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            ModelRequest(()).capture = True  # type: ignore[misc]

    def test_a_request_holds_a_snapshot_it_cannot_lose(self) -> None:
        messages = [Message.user("a")]
        options = {"temperature": 1}
        request = ModelRequest(messages, options=options)
        messages.append(Message.user("b"))
        options["temperature"] = 2
        assert len(request.messages) == 1
        assert request.options == {"temperature": 1}
        with pytest.raises(TypeError):
            request.options["temperature"] = 3  # type: ignore[index]

    def test_a_tool_spec_holds_a_read_only_copy_of_its_schema(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        spec = ToolSpec("add", "Adds.", schema)
        schema["properties"]["a"]["type"] = "string"
        assert spec.input_schema["properties"]["a"]["type"] == "integer"
        with pytest.raises(TypeError):
            spec.input_schema["type"] = "array"  # type: ignore[index]
        with pytest.raises(TypeError):
            spec.input_schema["properties"]["b"] = {}  # type: ignore[index]
        assert plain_data(spec.input_schema) == {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
        }

    def test_a_schema_whose_own_methods_raise_is_refused_typed(self) -> None:
        with pytest.raises(ConfigurationError, match="hostile keys"):
            ToolSpec("add", "Adds.", _HostileMapping())

    def test_a_schema_that_holds_itself_is_refused_typed(self) -> None:
        schema: dict[str, Any] = {}
        schema["properties"] = schema
        with pytest.raises(ConfigurationError, match="input_schema"):
            ToolSpec("add", "Adds.", schema)


class TestAnAdaptersOwnEvent:
    """An adapter has no bus, so what it has to publish it yields."""

    EVENT = AddedNullsRemovedEvent(provider="inline", paths=("/note",))

    def _published(self, adapter: AbstractModelAdapter, *, capture: bool = False):
        bound = _Bound(adapter, capture=capture)
        seen: List[AddedNullsRemovedEvent] = []
        bound.bus.subscribe(AddedNullsRemovedEvent, seen.append)
        return bound, seen

    def test_ainvoke_publishes_it_and_keeps_it_from_the_reply(self) -> None:
        bound, seen = self._published(
            _Yields(
                TextDelta("x"), self.EVENT, ModelFinished(Message.assistant("x"), USAGE)
            )
        )
        reply = asyncio.run(asyncio.wait_for(bound.model.ainvoke(CONVERSATION), 5))
        assert seen == [self.EVENT]
        assert reply.text == "x"
        assert reply.usage == USAGE

    def test_astream_publishes_it_and_gives_no_chunk_for_it(self) -> None:
        bound, seen = self._published(
            _Yields(
                TextDelta("x"), self.EVENT, ModelFinished(Message.assistant("x"), USAGE)
            )
        )
        chunks = asyncio.run(asyncio.wait_for(bound.stream(), 5))
        assert seen == [self.EVENT]
        assert [chunk.text for chunk in chunks] == ["x", ""]

    def test_every_bound_bus_receives_it(self) -> None:
        bound, seen = self._published(
            _Yields(self.EVENT, ModelFinished(Message.assistant("x"), USAGE))
        )
        second: List[AddedNullsRemovedEvent] = []
        other = AgentEventBus()
        other.subscribe(AddedNullsRemovedEvent, second.append)
        bound.model.bind_event_bus(other)
        asyncio.run(asyncio.wait_for(bound.model.ainvoke(CONVERSATION), 5))
        assert seen == [self.EVENT]
        assert second == [self.EVENT]

    def test_with_no_bus_the_call_runs_all_the_same(self) -> None:
        model = ChatModel(
            _Yields(self.EVENT, ModelFinished(Message.assistant("x"), USAGE))
        )
        assert asyncio.run(asyncio.wait_for(model.ainvoke(CONVERSATION), 5)).text == "x"

    def test_it_does_not_count_as_the_first_event_for_a_rendered_prompt(self) -> None:
        bound, seen = self._published(
            _Yields(
                self.EVENT,
                RenderedPrompt("<|turn|>Hello"),
                TextDelta("x"),
                ModelFinished(Message.assistant("x"), USAGE),
            ),
            capture=True,
        )
        asyncio.run(asyncio.wait_for(bound.model.ainvoke(CONVERSATION), 5))
        assert seen == [self.EVENT]
        assert [event.rendered for event in bound.requests] == ["<|turn|>Hello"]

    def test_it_does_not_publish_the_request_event_early(self) -> None:
        order: List[str] = []
        bound, _ = self._published(
            _Yields(
                self.EVENT,
                TextDelta("x"),
                ModelFinished(Message.assistant("x"), USAGE),
            ),
            capture=True,
        )
        bus = AgentEventBus()
        bus.subscribe(AddedNullsRemovedEvent, lambda _: order.append("own"))
        bus.subscribe(ModelRequestEvent, lambda _: order.append("request"))
        bound.model.bind_event_bus(bus)
        asyncio.run(asyncio.wait_for(bound.model.ainvoke(CONVERSATION), 5))
        assert order == ["own", "request"]
        assert len(bound.requests) == 1

    def test_a_scripted_stream_may_hold_one(self) -> None:
        bound, seen = self._published(
            ScriptedAdapter(
                [(self.EVENT, TextDelta("x"), ModelFinished(Message.assistant("x")))]
            )
        )
        assert (
            asyncio.run(asyncio.wait_for(bound.model.ainvoke(CONVERSATION), 5)).text
            == "x"
        )
        assert seen == [self.EVENT]

    def test_one_after_the_finish_is_refused_and_not_published(self) -> None:
        bound, seen = self._published(
            ScriptedAdapter(
                [(TextDelta("x"), ModelFinished(Message.assistant("x")), self.EVENT)]
            )
        )
        with pytest.raises(AdapterError, match="came after the ModelFinished"):
            asyncio.run(asyncio.wait_for(bound.model.ainvoke(CONVERSATION), 5))
        assert seen == []


class TestScriptedAdapter:
    def test_it_replies_in_order_and_splits_a_stream(self) -> None:
        model = ChatModel(ScriptedAdapter(["first answer here", "second"]))
        assert asyncio.run(model.ainvoke(CONVERSATION)).text == "first answer here"

        async def stream() -> List[Message]:
            return [chunk async for chunk in model.astream(CONVERSATION)]

        one_more = ChatModel(ScriptedAdapter(["first answer here"]))

        async def split() -> List[Message]:
            return [chunk async for chunk in one_more.astream(CONVERSATION)]

        chunks = asyncio.run(split())
        assert len(chunks) > 2
        assert "".join(chunk.text for chunk in chunks) == "first answer here"
        assert chunks[-1].usage is not None
        assert all(chunk.usage is None for chunk in chunks[:-1])
        assert [chunk.text for chunk in asyncio.run(stream())][0] == "second"

    def test_a_reply_may_be_a_whole_message(self) -> None:
        call = ToolCallBlock("c1", "add", {"a": 1})
        message = Message(role="assistant", content=(TextBlock("Using"), call))
        model = ChatModel(ScriptedAdapter([message]))
        reply = asyncio.run(model.ainvoke(CONVERSATION))
        assert reply.content == message.content
        assert reply.usage is not None

    def test_a_reply_carrying_usage_keeps_it(self) -> None:
        message = Message.assistant("x", usage=USAGE)
        reply = asyncio.run(ChatModel(ScriptedAdapter([message])).ainvoke(CONVERSATION))
        assert reply.usage == USAGE

    def test_prepare_is_pure_and_returns_the_request(self) -> None:
        adapter = ScriptedAdapter(["x"])
        request = ModelRequest(tuple(CONVERSATION))
        first = adapter.prepare(request, stream=False)
        second = adapter.prepare(request, stream=True)
        assert first.payload is request
        assert first == second
        assert first.roles == ("system", "user")

    def test_a_call_beyond_the_script_is_refused_typed(self) -> None:
        model = ChatModel(ScriptedAdapter(["only"]))
        asyncio.run(model.ainvoke(CONVERSATION))
        with pytest.raises(ConfigurationError, match="beyond"):
            asyncio.run(model.ainvoke(CONVERSATION))

    def test_it_declares_the_least_and_takes_a_wider_declaration(self) -> None:
        least = ScriptedAdapter(["x"]).get_model_capabilities()
        assert least.tool_calling is False
        assert least.vision is False
        assert least.input_media == frozenset()
        assert least.generation_options == frozenset()
        assert least.tool_results is False
        wider = _capabilities(tool_calling=True, tool_results=True)
        assert (
            ScriptedAdapter(["x"], capabilities=wider).get_model_capabilities() is wider
        )

    def test_a_reply_that_is_neither_text_nor_a_message_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="ScriptedAdapter"):
            ScriptedAdapter([1])  # type: ignore[list-item]

    def test_a_reply_that_only_claims_to_be_text_is_refused(self) -> None:
        class _Claims:
            @property
            def __class__(self) -> type:
                return str

        with pytest.raises(ConfigurationError, match="ScriptedAdapter"):
            ScriptedAdapter([_Claims()])  # type: ignore[list-item]
