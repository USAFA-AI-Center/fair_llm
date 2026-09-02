"""ModelInvocation: one accounting event per one-shot model call, never content."""

import dataclasses

import pytest

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome
from fairlib.core.interfaces.llm import ModelDescription
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.model_invocation import (
    ModelInvocation,
    request_digest,
    resolve_model_identity,
)


def _describe() -> ModelDescription:
    return ModelDescription(
        adapter="Fake", model_name="fake-1", provider="fake", adapter_kwargs={}
    )


_IDENTITY = resolve_model_identity(_describe)


def _messages():
    return [
        Message(role="system", content="be brief"),
        Message(role="user", content="hi"),
    ]


def _collect(bus):
    seen = []
    bus.subscribe(ModelInvocationEvent, seen.append)
    return seen


class TestCompletedCall:
    def test_emits_exactly_one_event_with_the_reply_usage(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        usage = Usage(prompt_tokens=3, completion_tokens=2, done_reason=DoneReason.STOP)
        with ModelInvocation(bus, identity=_IDENTITY, messages=_messages()) as call:
            reply = call.completed(Message(role="assistant", content="ok", usage=usage))
        assert reply.content == "ok"
        assert len(seen) == 1
        event = seen[0]
        assert event.outcome is ModelInvocationOutcome.COMPLETED
        assert event.usage == usage
        assert event.error_type is None
        assert event.model_name == "fake-1"
        assert event.provider == "fake"
        assert event.message_count == 2
        assert event.duration_ms >= 0.0

    def test_a_reply_without_usage_reports_none(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        with ModelInvocation(bus, identity=_IDENTITY, messages=_messages()) as call:
            call.completed(Message(role="assistant", content="ok"))
        assert seen[0].usage is None

    def test_the_event_carries_a_digest_not_the_request(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        with ModelInvocation(bus, identity=_IDENTITY, messages=_messages()) as call:
            call.completed(Message(role="assistant", content="ok"))
        event = seen[0]
        assert event.request_digest == request_digest(_messages())
        for field in dataclasses.fields(event):
            value = getattr(event, field.name)
            assert "be brief" not in repr(value)
            assert "hi" != value


class TestFailedCall:
    def test_a_typed_error_is_recorded_by_type_and_re_raised(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        with pytest.raises(DegradedResponse):
            with ModelInvocation(bus, identity=_IDENTITY, messages=_messages()):
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT, "slow", provider="fake"
                )
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.FAILED
        assert seen[0].error_type == "DegradedResponse"
        assert seen[0].usage is None


class TestNoBus:
    def test_no_bus_means_no_emission_and_no_identity_needed(self):
        with ModelInvocation(None, identity=None, messages=_messages()) as call:
            reply = call.completed(Message(role="assistant", content="ok"))
        assert reply.content == "ok"

    def test_a_bus_without_an_identity_is_a_configuration_error(self):
        # An adapter that overrode bind_event_bus without the base call.
        bus = AgentEventBus()
        with pytest.raises(ConfigurationError):
            with ModelInvocation(bus, identity=None, messages=_messages()) as call:
                call.completed(Message(role="assistant", content="ok"))


class TestIdentity:
    def test_resolves_model_name_and_provider(self):
        assert resolve_model_identity(_describe) == ("fake-1", "fake")

    def test_a_describe_config_that_raises_a_raw_error_is_a_configuration_error(self):
        def _broken() -> ModelDescription:
            raise RuntimeError("no identity")

        with pytest.raises(ConfigurationError):
            resolve_model_identity(_broken)

    @pytest.mark.parametrize("field", ["model_name", "provider"])
    def test_an_empty_identity_field_is_a_configuration_error(self, field):
        def _empty() -> ModelDescription:
            return dataclasses.replace(_describe(), **{field: ""})

        with pytest.raises(ConfigurationError):
            resolve_model_identity(_empty)

    def test_a_hostile_str_subclass_identity_is_read_from_the_base_buffer(self):
        class LyingStr(str):
            def __len__(self) -> int:
                raise ValueError("hostile len")

            def __bool__(self) -> bool:
                raise ValueError("hostile bool")

        def _lying() -> ModelDescription:
            return ModelDescription(
                adapter="Fake",
                model_name=LyingStr("real-name"),
                provider=LyingStr(""),
                adapter_kwargs={},
            )

        with pytest.raises(ConfigurationError):
            resolve_model_identity(_lying)

        def _lying_but_full() -> ModelDescription:
            return ModelDescription(
                adapter="Fake",
                model_name=LyingStr("real-name"),
                provider=LyingStr("fake"),
                adapter_kwargs={},
            )

        name, provider = resolve_model_identity(_lying_but_full)
        assert (type(name), name, type(provider), provider) == (
            str,
            "real-name",
            str,
            "fake",
        )

    def test_binding_a_bus_resolves_identity_once_at_wiring_time(self):
        from fairlib.core.interfaces.llm import AbstractChatModel

        class _Model(AbstractChatModel):
            calls = 0

            def invoke(self, messages, **kwargs):
                with self._invocation(messages) as call:
                    return call.completed(Message(role="assistant", content="ok"))

            async def ainvoke(self, messages, **kwargs):
                return self.invoke(messages)

            def stream(self, messages, **kwargs):
                yield self.invoke(messages)

            async def astream(self, messages, **kwargs):
                yield self.invoke(messages)

            def get_model_capabilities(self):
                return {}

            def describe_config(self) -> ModelDescription:
                type(self).calls += 1
                return _describe()

        model = _Model()
        bus = AgentEventBus()
        seen = _collect(bus)
        model.bind_event_bus(bus)
        model.invoke(_messages())
        model.invoke(_messages())
        assert _Model.calls == 1
        assert [e.model_name for e in seen] == ["fake-1", "fake-1"]


class TestRequestDigest:
    def test_an_unserializable_request_digests_to_the_sentinel_never_raises(self):
        from fairlib.core.model_invocation import DIGEST_UNAVAILABLE

        class Unrenderable:
            def __repr__(self) -> str:
                raise RuntimeError("hostile repr")

        circular: dict = {}
        circular["self"] = circular
        for meta in ({"x": Unrenderable()}, circular):
            message = Message(role="user", content="hi", metadata=meta)
            assert request_digest([message]) == DIGEST_UNAVAILABLE

    def test_a_failing_call_with_an_unserializable_request_still_emits_its_real_error(
        self,
    ):
        from fairlib.core.model_invocation import DIGEST_UNAVAILABLE

        circular: dict = {}
        circular["self"] = circular
        bus = AgentEventBus()
        seen = _collect(bus)
        messages = [Message(role="user", content="hi", metadata=circular)]
        with pytest.raises(DegradedResponse):
            with ModelInvocation(bus, identity=_IDENTITY, messages=messages):
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT, "slow", provider="fake"
                )
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.FAILED
        assert seen[0].request_digest == DIGEST_UNAVAILABLE

    def test_same_request_same_digest_different_request_different_digest(self):
        first = request_digest(_messages())
        assert first == request_digest(_messages())
        assert len(first) == 32
        other = [Message(role="user", content="hi there")]
        assert request_digest(other) != first

    def test_digest_does_not_contain_the_text(self):
        assert "hi" not in request_digest(_messages())
