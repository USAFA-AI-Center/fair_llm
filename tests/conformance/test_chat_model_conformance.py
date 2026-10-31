# <NOT_REVIEWED>
# test_chat_model_conformance.py

"""Tests for the chat-model conformance suite, on pure-python fake adapters."""

import asyncio
import base64
import contextlib
import threading
import time
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import pytest

from fairlib.conformance import (
    ChatModelConformanceCase,
    CheckStatus,
    ConformanceReport,
    acheck_chat_model_conformance,
    check_chat_model_conformance,
)
from fairlib.conformance.chat_models import _CHECKS
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.security_context import enforce_model_capability_for_llm
from fairlib.core.types import ModelCapabilities, ModelDescription

# The usage of the reply billed_failure_accounting has the fake refuse.
_BILLED_USAGE = Usage(prompt_tokens=1000, completion_tokens=50)


class ConformingFakeModel(AbstractChatModel):
    """A recording fake that honors every rule: the baseline the broken twins derive from.

    The async body yields to the loop, so the loop check sees it run beside the call.
    """

    reply_text = "ready."
    # A declared stop-count limit, so stop_sequence_limit runs its calls.
    max_stop: Optional[int] = 3
    # A provider synonym of max_tokens, so option_synonym_handling runs its
    # calls; the shared option rule carries and checks it.
    provider_option_names = frozenset({"fake_budget"})
    provider_option_aliases = MappingProxyType({"fake_budget": "max_tokens"})

    def __init__(
        self,
        model_name: str = "fake-conforming-1",
        timeout: Optional[float] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        # The construction contract every adapter shares (conformance check
        # construction); the fake keeps no generation defaults of its own.
        self.model_name = model_name
        self.timeout = timeout
        self.options = dict(options or {})
        self.requests: List[Dict[str, Any]] = []
        self.failing = False
        self.billing = False

    def last_request(self) -> object:
        return self.requests[-1] if self.requests else None

    @contextlib.contextmanager
    def failure(self):
        self.failing = True
        try:
            yield
        finally:
            self.failing = False

    @contextlib.contextmanager
    def billed(self):
        """Every ainvoke answers with a billed reply the fake refuses."""
        self.billing = True
        try:
            yield _BILLED_USAGE
        finally:
            self.billing = False

    def _billed_refusal(self) -> DegradedResponse:
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "the model refused the call",
            provider="fake",
            usage=_BILLED_USAGE,
        )

    def control_token_texts(self) -> frozenset[str]:
        # The fake frames turns with one marker, as a templated model does.
        return frozenset({"<|fake_end|>"})

    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        self._checked_messages(messages)
        messages = self._neutral_messages(messages)
        options = self._merged(self._checked_call_options(options or {}))
        self._emit_request(messages, tuple(m.role for m in messages))
        if self.failing:
            raise DegradedResponse.classify(
                ConnectionError("transport down"), provider="fake"
            )
        # Images are recorded the way a provider payload carries them:
        # lifted to base64 text beside the message content.
        self.requests.append(
            {
                "payload": [
                    (
                        m.role,
                        m.content,
                        tuple(
                            base64.b64encode(image).decode("ascii")
                            for image in m.images
                        ),
                        m.tool_calls,
                        m.tool_call_id,
                    )
                    for m in messages
                ],
                "generation": dict(options or {}),
            }
        )

    def _merged(self, call: Dict[str, Any]) -> Dict[str, Any]:
        """The construction options under the call's, through the shared layer rule."""
        return self._merged_option_layers(self.options, call)

    def _reply(self) -> Message:
        return Message(
            role="assistant",
            content=self.reply_text,
            usage=Usage(
                prompt_tokens=6,
                completion_tokens=1,
                model="fake",
                done_reason=DoneReason.STOP,
                raw_done_reason="stop",
            ),
        )

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        with self._invocation(messages) as call:
            self._record(messages, kwargs)
            return call.completed(self._reply())

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        async with self._invocation(messages) as call:
            await asyncio.sleep(0.06)
            self._record(messages, kwargs)
            if self.billing:
                raise self._billed_refusal()
            return call.completed(self._reply())

    def _chunks(self) -> List[Message]:
        """The reply in two chunks, the last carrying the usage record."""
        return [
            Message(role="assistant", content=self.reply_text[:3]),
            Message(
                role="assistant",
                content=self.reply_text[3:],
                usage=self._reply().usage,
            ),
        ]

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        self._enforce_model_capability()
        self._record(messages, kwargs)
        yield from self._chunks()

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        self._enforce_model_capability()
        self._record(messages, kwargs)
        for chunk in self._chunks():
            await asyncio.sleep(0)
            yield chunk

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=True,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=True,
            max_stop_sequences=self.max_stop,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="fake",
            adapter_kwargs={},
        )


_SAMPLE_IMAGE = b"\xff\xd8\xffconformance-image-bytes"


def _construction_stop_factory(model: ConformingFakeModel):
    """Build the model's class again with one construction stop, keeping its limit."""

    def build(stop: str) -> ChatModelConformanceCase:
        built = type(model)(options={"stop": [stop]})
        built.max_stop = model.max_stop
        return _case(built, construction_stop_case=None)

    return build


def _assert_conforms_but_for_the_billed_row(report: ConformanceReport) -> None:
    """_case gives no billed_failure_mode hook, so that one row has nothing to see."""
    assert not report.failures, report.render()
    assert [f.check for f in report.not_observed] == ["billed_failure_accounting"], (
        report.render()
    )


def _case(model: ConformingFakeModel, **overrides) -> ChatModelConformanceCase:
    fields = dict(
        model=model,
        recorded_request=model.last_request,
        failure_mode=model.failure,
        vision_sample=Message(
            role="user", content="what is in this image?", images=(_SAMPLE_IMAGE,)
        ),
        construction_stop_case=_construction_stop_factory(model),
    )
    fields.update(overrides)
    return ChatModelConformanceCase(**fields)


def _report_within(case: ChatModelConformanceCase, seconds: float):
    """Run the suite under the test's own deadline, so a suite whose bound
    stopped working fails the test instead of hanging the harness."""
    return asyncio.run(asyncio.wait_for(acheck_chat_model_conformance(case), seconds))


def _status(report, check: str) -> CheckStatus:
    return next(f.status for f in report.findings if f.check == check)


def _detail(report, check: str) -> str:
    return next(f.detail for f in report.findings if f.check == check)


def test_conforming_model_passes_every_check():
    model = ConformingFakeModel()
    report = check_chat_model_conformance(
        _case(model, billed_failure_mode=model.billed)
    )
    assert report.ok, report.render()
    assert [f.check for f in report.findings] == [name for name, _ in _CHECKS]
    assert all(f.status is CheckStatus.PASSED for f in report.findings), report.render()
    # Only the exact-True flags are listed; a non-empty option set is not a flag.
    assert _detail(report, "capabilities") == "declares streaming, vision, tool_results"


def test_report_subject_prefers_the_label_then_the_described_name():
    labeled = check_chat_model_conformance(
        _case(ConformingFakeModel(), label="the twin under test")
    )
    assert labeled.subject == "the twin under test"
    named = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert named.subject == "fake-conforming-1"


def test_wire_checks_are_not_observed_without_a_recording_hook():
    report = check_chat_model_conformance(
        _case(ConformingFakeModel(), recorded_request=None, failure_mode=None)
    )
    assert _status(report, "system_message_delivery") is CheckStatus.NOT_OBSERVED
    assert _status(report, "stateless_calls") is CheckStatus.NOT_OBSERVED
    assert _status(report, "typed_failure") is CheckStatus.NOT_OBSERVED
    assert not report.ok


def test_delivery_is_not_observed_when_the_sample_has_no_system_turn():
    report = check_chat_model_conformance(
        _case(
            ConformingFakeModel(),
            sample_messages=[Message(role="user", content="hi")],
        )
    )
    assert _status(report, "system_message_delivery") is CheckStatus.NOT_OBSERVED
    assert "no system turn" in _detail(report, "system_message_delivery")


class _DropsSystemModel(ConformingFakeModel):
    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        super()._record([m for m in messages if m.role != "system"])


def test_a_dropped_system_message_is_a_finding():
    report = check_chat_model_conformance(_case(_DropsSystemModel()))
    assert _status(report, "system_message_delivery") is CheckStatus.FAILED
    assert "does not reach the provider payload" in _detail(
        report, "system_message_delivery"
    )


class _StatefulModel(ConformingFakeModel):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._history: List[Message] = []

    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        # The conversation after the system turn accumulates across the
        # calls the role contract accepts.
        self._checked_messages(messages)
        self._history.extend(m for m in messages if m.role != "system")
        super()._record([*messages[:1], *self._history])


def test_an_adapter_that_accumulates_history_is_a_finding():
    report = check_chat_model_conformance(_case(_StatefulModel()))
    assert _status(report, "stateless_calls") is CheckStatus.FAILED
    assert "carrying state between calls" in _detail(report, "stateless_calls")


class _StrReplyModel(ConformingFakeModel):
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages):
            await asyncio.sleep(0)
            self._record(messages, kwargs)
            return self.reply_text  # type: ignore[return-value]


def test_a_reply_that_is_not_a_message_is_a_finding():
    report = check_chat_model_conformance(_case(_StrReplyModel()))
    assert _status(report, "ainvoke_returns_assistant_message") is CheckStatus.FAILED
    assert "not a Message" in _detail(report, "ainvoke_returns_assistant_message")


class _RawErrorModel(ConformingFakeModel):
    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        if self.failing:
            raise ConnectionError("raw escape")
        super()._record(messages)


def test_a_raw_transport_error_is_a_finding():
    report = check_chat_model_conformance(_case(_RawErrorModel()))
    assert _status(report, "typed_failure") is CheckStatus.FAILED
    assert "ConnectionError" in _detail(report, "typed_failure")


def test_a_degraded_response_is_the_passing_error_channel():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert _status(report, "typed_failure") is CheckStatus.PASSED
    assert "DegradedResponse" in _detail(report, "typed_failure")
    assert "kind=" in _detail(report, "typed_failure")


class _DivergentStreamModel(ConformingFakeModel):
    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        self._record(messages, kwargs)
        await asyncio.sleep(0)
        yield Message(role="assistant", content="something else entirely")


def test_a_stream_that_diverges_from_ainvoke_is_a_finding():
    report = check_chat_model_conformance(_case(_DivergentStreamModel()))
    assert _status(report, "streaming_consistency") is CheckStatus.FAILED
    assert "do not concatenate" in _detail(report, "streaming_consistency")


class _MismatchedSyncModel(ConformingFakeModel):
    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            self._record(messages, kwargs)
            return call.completed(
                Message(role="assistant", content="a different answer")
            )


def test_sync_and_async_disagreement_is_a_finding():
    report = check_chat_model_conformance(_case(_MismatchedSyncModel()))
    assert _status(report, "sync_async_parity") is CheckStatus.FAILED
    assert "different content" in _detail(report, "sync_async_parity")


def test_a_live_transport_leaves_the_content_comparisons_not_observed():
    report = check_chat_model_conformance(
        _case(_MismatchedSyncModel(), deterministic=False)
    )
    assert _status(report, "sync_async_parity") is CheckStatus.NOT_OBSERVED
    assert _status(report, "streaming_consistency") is CheckStatus.NOT_OBSERVED


class _BlockingModel(ConformingFakeModel):
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            time.sleep(0.12)
            self._record(messages, kwargs)
            return call.completed(self._reply())


def test_an_ainvoke_that_blocks_the_loop_is_a_finding():
    report = check_chat_model_conformance(_case(_BlockingModel()))
    assert _status(report, "ainvoke_cooperates_with_the_loop") is CheckStatus.FAILED
    assert "held the event loop" in _detail(report, "ainvoke_cooperates_with_the_loop")


class _BlocksThenAwaitsModel(ConformingFakeModel):
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            time.sleep(0.12)
            await asyncio.sleep(0.02)
            self._record(messages, kwargs)
            return call.completed(self._reply())


def test_an_ainvoke_that_stalls_the_loop_fails_even_with_ticks_after_the_stall():
    report = check_chat_model_conformance(_case(_BlocksThenAwaitsModel()))
    assert _status(report, "ainvoke_cooperates_with_the_loop") is CheckStatus.FAILED
    assert "held the event loop for" in _detail(
        report, "ainvoke_cooperates_with_the_loop"
    )


def test_a_fake_transport_inside_the_budget_passes_the_loop_check():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert _status(report, "ainvoke_cooperates_with_the_loop") is CheckStatus.PASSED
    assert "largest gap" in _detail(report, "ainvoke_cooperates_with_the_loop")


class _ShrinkingEstimateModel(ConformingFakeModel):
    def estimate_token_count(self, text: str) -> int:
        return max(0, 50 - len(text))


def test_an_estimate_that_shrinks_with_length_is_a_finding():
    report = check_chat_model_conformance(_case(_ShrinkingEstimateModel()))
    assert _status(report, "token_estimate") is CheckStatus.FAILED
    assert "shrank" in _detail(report, "token_estimate")


class _DictDescriptionModel(ConformingFakeModel):
    def describe_config(self):  # type: ignore[override]
        return {"model": "fake"}


def test_a_description_that_is_not_a_model_description_is_a_finding():
    report = check_chat_model_conformance(_case(_DictDescriptionModel()))
    assert _status(report, "describe_config") is CheckStatus.FAILED
    assert "not a ModelDescription" in _detail(report, "describe_config")
    assert report.subject == "_DictDescriptionModel"


class _HangingModel(ConformingFakeModel):
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")


def test_a_call_that_never_returns_is_bounded_by_the_case():
    report = _report_within(_case(_HangingModel(), timeout_seconds=0.2), 10)
    assert not report.ok
    assert any("exceeded timeout_seconds" in f.detail for f in report.failures), (
        report.render()
    )


def test_the_sync_wrapper_refuses_a_running_loop():
    async def scenario():
        with pytest.raises(ConfigurationError, match="running event loop"):
            check_chat_model_conformance(_case(ConformingFakeModel()))

    asyncio.run(scenario())


def test_an_empty_system_turn_is_not_observed_not_passed():
    # An empty needle is a substring of every payload, so a search for it
    # can only ever report delivery; the honest verdict is not observed.
    for content in ("", "  \n"):
        case = _case(
            ConformingFakeModel(),
            sample_messages=[
                Message(role="system", content=content),
                Message(role="user", content="hello"),
            ],
        )
        report = check_chat_model_conformance(case)
        assert _status(report, "system_message_delivery") is CheckStatus.NOT_OBSERVED
        assert "no content to trace" in _detail(report, "system_message_delivery")


class _BlockingDescribeModel(ConformingFakeModel):
    def describe_config(self) -> ModelDescription:  # type: ignore[override]
        time.sleep(0.4)
        return super().describe_config()


def test_a_blocking_declared_surface_read_is_bounded_by_the_case():
    # describe_config never yields to the loop; the worker-thread bound
    # still turns it into a timed-out finding, and the report's subject
    # falls back to the class name rather than waiting on the same read.
    report = _report_within(_case(_BlockingDescribeModel(), timeout_seconds=0.05), 10)
    assert _status(report, "describe_config") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "describe_config")
    assert report.subject == "_BlockingDescribeModel"


class _BlockingDescribePropertyModel(ConformingFakeModel):
    # The attribute lookup itself blocks, before any call could be made.
    @property  # type: ignore[override]
    def describe_config(self):
        time.sleep(0.4)
        return lambda: ConformingFakeModel.describe_config(self)


def test_a_blocking_attribute_lookup_is_bounded_by_the_case():
    # Reading the member blocks before any call happens; the lookup runs
    # inside the worker-thread closure, so the bound still fires and the
    # report completes.
    report = _report_within(
        _case(_BlockingDescribePropertyModel(), timeout_seconds=0.05), 10
    )
    assert _status(report, "describe_config") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "describe_config")
    assert report.subject == "_BlockingDescribePropertyModel"


class _BlockingAinvokePropertyModel(ConformingFakeModel):
    @property  # type: ignore[override]
    def ainvoke(self):
        time.sleep(0.4)

        def _bound(messages, **kwargs):
            return ConformingFakeModel.ainvoke(self, messages, **kwargs)

        return _bound


def test_a_blocking_call_lookup_is_bounded_by_the_case():
    # A behavioral check's attribute lookup blocks; the coroutine is
    # constructed inside the worker-thread closure, so the bound fires
    # instead of the loop stalling.
    report = _report_within(
        _case(_BlockingAinvokePropertyModel(), timeout_seconds=0.05), 15
    )
    check = "ainvoke_returns_assistant_message"
    assert _status(report, check) is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, check)


class _WedgedLookupModel(ConformingFakeModel):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.release = threading.Event()

    @property  # type: ignore[override]
    def describe_config(self):
        while not self.release.is_set():
            time.sleep(0.01)
        return lambda: ConformingFakeModel.describe_config(self)


def test_a_lookup_that_never_returns_cannot_wedge_the_report():
    # The lookup holds forever until released after the fact; the report
    # still completes and asyncio.run tears down without waiting on the
    # abandoned daemon threads.
    model = _WedgedLookupModel()
    try:
        report = _report_within(_case(model, timeout_seconds=0.05), 10)
    finally:
        model.release.set()
    assert _status(report, "describe_config") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "describe_config")
    assert report.subject == "_WedgedLookupModel"


def test_a_blocking_recorded_request_hook_is_bounded_by_the_case():
    # The hook is wired to the transport under test; a hook that blocks is
    # a timed-out finding, never a stalled loop.
    model = ConformingFakeModel()

    def blocking_hook():
        time.sleep(0.4)
        return model.last_request()

    report = _report_within(
        _case(model, recorded_request=blocking_hook, timeout_seconds=0.05), 15
    )
    check = "system_message_delivery"
    assert _status(report, check) is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, check)


def test_a_blocking_failure_mode_hook_is_bounded_by_the_case():
    # Entering the failure context blocks; the context-manager protocol
    # runs off the loop, so the bound fires.
    model = ConformingFakeModel()

    @contextlib.contextmanager
    def blocking_failure():
        time.sleep(0.4)
        with model.failure():
            yield

    report = _report_within(
        _case(model, failure_mode=blocking_failure, timeout_seconds=0.05), 15
    )
    assert _status(report, "typed_failure") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "typed_failure")


class _BlockingContentMessage(Message):
    def __init__(self, role: str) -> None:
        object.__setattr__(self, "role", role)

    @property  # type: ignore[override]
    def content(self):
        time.sleep(0.4)
        return "late"


class _BlockingReplyModel(ConformingFakeModel):
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            await asyncio.sleep(0)
            self._record(messages, kwargs)
            return call.completed(_BlockingContentMessage(role="assistant"))


def test_a_blocking_reply_property_is_bounded_by_the_case():
    # The reply is a genuine Message subclass whose content read blocks;
    # reply reads run off the loop, so the bound fires and the report
    # completes.
    report = _report_within(_case(_BlockingReplyModel(), timeout_seconds=0.05), 15)
    check = "ainvoke_returns_assistant_message"
    assert _status(report, check) is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, check)


class _BlockingFieldDescription(ModelDescription):
    @property  # type: ignore[override]
    def adapter(self):
        time.sleep(0.4)
        return "late"

    @adapter.setter
    def adapter(self, value) -> None:
        pass


class _BlockingDescriptionFieldModel(ConformingFakeModel):
    def describe_config(self) -> ModelDescription:
        return _BlockingFieldDescription(
            adapter="x", model_name="m", provider="fake", adapter_kwargs={}
        )


def test_a_blocking_description_field_is_bounded_by_the_case():
    # The description is a genuine ModelDescription subclass whose field
    # read blocks; the whole validation runs inside the closure, so the
    # bound fires instead of the field read passing unbounded.
    report = _report_within(
        _case(_BlockingDescriptionFieldModel(), timeout_seconds=0.05), 15
    )
    assert _status(report, "describe_config") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "describe_config")


class _BlockingCapabilitiesModel(ConformingFakeModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        time.sleep(0.4)
        return super().get_model_capabilities()


def test_a_blocking_capability_read_is_bounded_by_the_case():
    report = _report_within(
        _case(_BlockingCapabilitiesModel(), timeout_seconds=0.05), 15
    )
    assert _status(report, "capabilities") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "capabilities")


class _BlockingCompareInt(int):
    def __lt__(self, other):
        time.sleep(0.4)
        return False


class _BlockingEstimateModel(ConformingFakeModel):
    def estimate_token_count(self, text: str) -> int:
        return _BlockingCompareInt(3)


def test_a_blocking_estimate_comparison_is_bounded_by_the_case():
    report = _report_within(_case(_BlockingEstimateModel(), timeout_seconds=0.05), 15)
    assert _status(report, "token_estimate") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "token_estimate")


class _HostileReprStr(str):
    def __contains__(self, item):
        time.sleep(0.4)
        return False

    def __eq__(self, other):
        time.sleep(0.4)
        return False

    def __ne__(self, other):
        time.sleep(0.4)
        return True

    __hash__ = str.__hash__


class _HostileReprPayload:
    def __init__(self, inner: str) -> None:
        self._inner = inner

    def __repr__(self) -> str:
        return _HostileReprStr(self._inner)


def test_a_hostile_payload_repr_is_normalized_inside_the_closure():
    # repr() hands back a str subclass whose comparison dunders lie and
    # block; the closure normalizes it to a plain str, so the loop-side
    # membership and equality tests judge the payload on its merits.
    model = ConformingFakeModel()

    def hostile_hook():
        return _HostileReprPayload(repr(model.last_request()))

    case = _case(model, recorded_request=hostile_hook, timeout_seconds=0.5)
    report = _report_within(case, 10)
    assert _status(report, "system_message_delivery") is CheckStatus.PASSED
    assert _status(report, "stateless_calls") is CheckStatus.PASSED


# The vision image-handling check: carriage when vision is declared, a
# typed refusal when it is not, and never a silent drop.


class _TextOnlyModel(ConformingFakeModel):
    """Accepts every message but declares no vision: the silent-drop shape."""

    def get_model_capabilities(self) -> ModelCapabilities:
        return replace(super().get_model_capabilities(), vision=False)


class _RefusingTextModel(_TextOnlyModel):
    """No vision declared, and images are refused on the typed channel,
    the way every shipped adapter refuses via the interface helper."""

    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        if any(m.images for m in messages):
            raise ConfigurationError("no vision capability on this model")
        super()._record(messages)


class _UntypedRefusingModel(_TextOnlyModel):
    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        if any(m.images for m in messages):
            raise ValueError("images not supported")
        super()._record(messages)


class _DropsImagesModel(ConformingFakeModel):
    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        super()._record([Message(role=m.role, content=m.content) for m in messages])


def test_vision_check_fails_when_an_undeclared_model_accepts_images():
    report = check_chat_model_conformance(_case(_TextOnlyModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.FAILED
    assert "never dropped" in _detail(report, "vision_image_handling")


def test_vision_check_passes_when_an_undeclared_model_refuses_typed():
    report = check_chat_model_conformance(_case(_RefusingTextModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.PASSED
    assert "refused on the typed channel" in _detail(report, "vision_image_handling")


def test_vision_check_fails_when_the_refusal_is_untyped():
    report = check_chat_model_conformance(_case(_UntypedRefusingModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.FAILED
    assert "ConfigurationError" in _detail(report, "vision_image_handling")


class _DegradingTextModel(_TextOnlyModel):
    """No vision declared, and images surface as a provider degradation."""

    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        if any(m.images for m in messages):
            raise DegradedResponse("images not supported", provider="fake")
        super()._record(messages, options)


def test_vision_check_fails_when_the_refusal_is_a_degradation():
    report = check_chat_model_conformance(_case(_DegradingTextModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.FAILED
    assert "never a provider degradation" in _detail(report, "vision_image_handling")


def test_vision_check_is_not_observed_without_a_vision_sample():
    report = check_chat_model_conformance(
        _case(ConformingFakeModel(), vision_sample=None)
    )
    assert _status(report, "vision_image_handling") is CheckStatus.NOT_OBSERVED
    assert "sample" in _detail(report, "vision_image_handling")


def test_vision_check_is_not_observed_when_the_sample_carries_no_image_bytes():
    report = check_chat_model_conformance(
        _case(
            ConformingFakeModel(),
            vision_sample=Message(role="user", content="look", images=(b"",)),
        )
    )
    assert _status(report, "vision_image_handling") is CheckStatus.NOT_OBSERVED


def test_vision_check_is_not_observed_without_a_recording_hook():
    report = check_chat_model_conformance(
        _case(ConformingFakeModel(), recorded_request=None, failure_mode=None)
    )
    assert _status(report, "vision_image_handling") is CheckStatus.NOT_OBSERVED


def test_vision_check_fails_when_the_adapter_drops_the_images():
    report = check_chat_model_conformance(_case(_DropsImagesModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.FAILED
    assert "do not reach" in _detail(report, "vision_image_handling")


def test_vision_check_passes_when_every_image_is_carried():
    report = check_chat_model_conformance(
        _case(
            ConformingFakeModel(),
            vision_sample=Message(
                role="user", content="both", images=(b"first-img", b"second-img")
            ),
        )
    )
    assert _status(report, "vision_image_handling") is CheckStatus.PASSED


class _NoUsageModel(ConformingFakeModel):
    """Conforming in every way except that it drops the provider usage block."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        async with self._invocation(messages) as call:
            await asyncio.sleep(0.06)
            self._record(messages, kwargs)
            return call.completed(Message(role="assistant", content=self.reply_text))


def test_usage_check_is_unconditional_and_passes_when_the_reply_carries_usage():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert _status(report, "usage_reporting") is CheckStatus.PASSED
    assert "done_reason=stop" in _detail(report, "usage_reporting")


def test_usage_check_fails_when_a_model_drops_usage():
    report = check_chat_model_conformance(_case(_NoUsageModel()))
    assert _status(report, "usage_reporting") is CheckStatus.FAILED
    assert not report.ok
    # The fixture differs from the conforming model in usage alone, so
    # the one failure is the usage check; the capability gate and the
    # invocation event it keeps still pass.
    assert _status(report, "model_capability_gating") is CheckStatus.PASSED
    assert _status(report, "model_invocation_event") is CheckStatus.PASSED
    assert [f.check for f in report.failures] == ["usage_reporting"]


class _DropsBudgetModel(ConformingFakeModel):
    """A model that ignores the output budget instead of carrying it."""

    def _record(
        self, messages: List[Message], options: Optional[Dict[str, Any]] = None
    ) -> None:
        dropped = {k: v for k, v in (options or {}).items() if k != "max_tokens"}
        super()._record(messages, dropped)


def test_output_budget_check_passes_when_the_budget_reaches_the_request():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert _status(report, "output_budget_accepted") is CheckStatus.PASSED


def test_output_budget_check_fails_when_a_model_drops_max_tokens():
    report = check_chat_model_conformance(_case(_DropsBudgetModel()))
    assert _status(report, "output_budget_accepted") is CheckStatus.FAILED
    assert not report.ok
    # The fixture declares max_tokens and drops it before the option rule,
    # so the budget check, the vocabulary check and the synonym check (the
    # dropped name never meets its synonym) catch it and nothing else fails.
    assert [f.check for f in report.failures] == [
        "output_budget_accepted",
        "generation_option_handling",
        "option_synonym_handling",
    ]


class _DeclaresNothingModel(ConformingFakeModel):
    """A model that declares no generation options but accepts every one."""

    def get_model_capabilities(self) -> ModelCapabilities:
        return replace(super().get_model_capabilities(), generation_options=frozenset())

    def _checked_call_options(self, kwargs):
        # Accepts every option without the shared check: the silent-drop shape.
        return dict(kwargs)


class _RawRefusalModel(ConformingFakeModel):
    """A model that refuses an option with a raw builtin instead of a typed error."""

    def get_model_capabilities(self) -> ModelCapabilities:
        return replace(
            super().get_model_capabilities(),
            generation_options=frozenset({"max_tokens"}),
        )

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        for name in kwargs:
            if name != "max_tokens":
                raise TypeError(f"unexpected keyword argument {name!r}")
        return await super().ainvoke(messages, **kwargs)


class _TypedRefusalModel(_RawRefusalModel):
    """A model that refuses an option it does not carry on the typed channel."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        for name in kwargs:
            if name != "max_tokens":
                raise ConfigurationError(f"this model does not carry {name}")
        return await ConformingFakeModel.ainvoke(self, messages, **kwargs)


def test_generation_option_check_fails_a_model_that_declares_nothing_and_accepts_all():
    report = check_chat_model_conformance(_case(_DeclaresNothingModel()))
    assert _status(report, "generation_option_handling") is CheckStatus.FAILED
    assert "refused, never dropped" in _detail(report, "generation_option_handling")


class _DictCapabilitiesModel(ConformingFakeModel):
    """A model still returning the untyped capability dict."""

    def get_model_capabilities(self):  # type: ignore[override]
        return {"vision": True, "generation_options": frozenset()}


def test_capability_checks_fail_a_model_that_returns_a_dict():
    report = check_chat_model_conformance(_case(_DictCapabilitiesModel()))
    assert _status(report, "capabilities") is CheckStatus.FAILED
    assert "not a ModelCapabilities" in _detail(report, "capabilities")
    assert _status(report, "generation_option_handling") is CheckStatus.FAILED
    assert "did not return a ModelCapabilities" in _detail(
        report, "generation_option_handling"
    )


def test_generation_option_check_fails_a_raw_refusal():
    report = check_chat_model_conformance(_case(_RawRefusalModel()))
    assert _status(report, "generation_option_handling") is CheckStatus.FAILED
    assert "the contract is a FairlibError subclass" in _detail(
        report, "generation_option_handling"
    )


class _RefusesAfterTheBoundModel(_RawRefusalModel):
    """A model whose typed refusal of a generation option comes after the case's bound.

    Every other name is refused in time, so the option loop is what must notice.
    """

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        for name in kwargs:
            if name != "max_tokens":
                if name in GENERATION_OPTION_NAMES:
                    time.sleep(0.2)
                raise ConfigurationError(f"this model does not carry {name}")
        return await ConformingFakeModel.ainvoke(self, messages, **kwargs)


def test_generation_option_check_fails_a_refusal_after_the_bound():
    report = check_chat_model_conformance(
        _case(_RefusesAfterTheBoundModel(), timeout_seconds=0.1)
    )
    assert _status(report, "generation_option_handling") is CheckStatus.FAILED
    detail = _detail(report, "generation_option_handling")
    assert "escaped as a timeout" in detail
    assert "exceeded timeout_seconds" in detail


def test_generation_option_check_passes_a_typed_refusal():
    report = check_chat_model_conformance(_case(_TypedRefusalModel()))
    assert _status(report, "generation_option_handling") is CheckStatus.PASSED


class _SilentModel(ConformingFakeModel):
    """Conforming in every way except that its one-shot calls emit no event."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        await asyncio.sleep(0.06)
        self._record(messages, kwargs)
        return self._reply()


class _ChattyModel(ConformingFakeModel):
    """Conforming in every way except that one call emits two events."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        with self._invocation(messages):
            pass
        return await super().ainvoke(messages, **kwargs)


class _SilentFailureModel(ConformingFakeModel):
    """Emits the event on success only; a failing call emits none."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        await asyncio.sleep(0.06)
        self._record(messages, kwargs)
        with self._invocation(messages) as call:
            return call.completed(self._reply())


def test_invocation_event_check_passes_for_the_conforming_model():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert _status(report, "model_invocation_event") is CheckStatus.PASSED
    assert "fake/fake-conforming-1" in _detail(report, "model_invocation_event")


def test_a_model_that_emits_no_event_is_a_finding():
    report = check_chat_model_conformance(_case(_SilentModel()))
    assert [f.check for f in report.failures] == [
        "model_invocation_event",
        "concurrent_calls",
    ]
    assert "emitted 0" in _detail(report, "model_invocation_event")


def test_a_model_that_emits_two_events_is_a_finding():
    report = check_chat_model_conformance(_case(_ChattyModel()))
    assert _status(report, "model_invocation_event") is CheckStatus.FAILED
    assert "emitted 2" in _detail(report, "model_invocation_event")


def test_a_failing_call_must_emit_one_failed_event():
    report = check_chat_model_conformance(_case(_SilentFailureModel()))
    assert _status(report, "model_invocation_event") is CheckStatus.FAILED
    assert "failing call emitted 0" in _detail(report, "model_invocation_event")


class _BilledRefusalModel(ConformingFakeModel):
    """A failing call is a reply the provider billed and the adapter refused."""

    def _billed_refusal(self) -> DegradedResponse:
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "the model refused the call",
            provider="fake",
            usage=self._reply().usage,
        )

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if not self.failing:
            return await super().ainvoke(messages, **kwargs)
        self._enforce_model_capability()
        with self._invocation(messages):
            await asyncio.sleep(0.06)
            raise self._billed_refusal()


class _UnchargedRefusalModel(_BilledRefusalModel):
    """Attaches the billed usage only after the accounting block has released the call."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if not self.failing:
            return await super().ainvoke(messages, **kwargs)
        self._enforce_model_capability()
        try:
            with self._invocation(messages):
                await asyncio.sleep(0.06)
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.MALFORMED_RESPONSE, "refused"
                )
        except DegradedResponse as exc:
            raise self._billed_refusal() from exc


def test_a_failure_carrying_a_billed_reply_records_its_usage_on_the_event():
    report = check_chat_model_conformance(_case(_BilledRefusalModel()))
    assert _status(report, "model_invocation_event") is CheckStatus.PASSED


def test_a_billed_failure_the_accounting_never_saw_is_a_finding():
    report = check_chat_model_conformance(_case(_UnchargedRefusalModel()))
    assert _status(report, "model_invocation_event") is CheckStatus.FAILED
    assert "billed usage" in _detail(report, "model_invocation_event")


class _UsageDroppingModel(ConformingFakeModel):
    """Refuses the billed reply without its usage, so the call is released uncharged."""

    def _billed_refusal(self) -> DegradedResponse:
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "the model refused the call",
            provider="fake",
        )


class _MiscountingModel(ConformingFakeModel):
    """Attaches a usage that is not the one the billed reply reported."""

    def _billed_refusal(self) -> DegradedResponse:
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "the model refused the call",
            provider="fake",
            usage=Usage(prompt_tokens=1, completion_tokens=0),
        )


class _AcceptingModel(ConformingFakeModel):
    """Answers the billed reply as if it were a reply."""

    def _billed_refusal(self) -> DegradedResponse:
        return None  # type: ignore[return-value]

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self.billing = False
        return await super().ainvoke(messages, **kwargs)


class _RawBilledRefusalModel(ConformingFakeModel):
    """Refuses the billed reply with a raw exception."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if self.billing:
            raise ConnectionError("refused")
        return await super().ainvoke(messages, **kwargs)


def _billed_report(model: ConformingFakeModel):
    return check_chat_model_conformance(_case(model, billed_failure_mode=model.billed))


def test_a_billed_refusal_carrying_its_usage_is_charged_once():
    model = ConformingFakeModel()
    report = _billed_report(model)
    assert _status(report, "billed_failure_accounting") is CheckStatus.PASSED
    assert "1000/50" in _detail(report, "billed_failure_accounting")
    assert model.cost_budget is None


@pytest.mark.parametrize(
    "model, fragment",
    [
        (_UsageDroppingModel(), "carries no usage"),
        (_MiscountingModel(), "carries 1/0"),
        (_AcceptingModel(), "instead of a typed error"),
        (_RawBilledRefusalModel(), "ConnectionError"),
    ],
)
def test_a_billed_refusal_that_is_not_charged_as_billed_is_a_finding(model, fragment):
    report = _billed_report(model)
    assert _status(report, "billed_failure_accounting") is CheckStatus.FAILED
    assert fragment in _detail(report, "billed_failure_accounting")
    assert model.cost_budget is None


def test_the_billed_failure_check_is_not_observed_without_its_hook():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert _status(report, "billed_failure_accounting") is CheckStatus.NOT_OBSERVED
    assert "no billed_failure_mode hook" in _detail(report, "billed_failure_accounting")


def test_the_billed_failure_check_leaves_a_budget_the_case_bound():
    from fairlib.core.budget import CostBudget

    model = ConformingFakeModel()
    mine = CostBudget()
    model.bind_cost_budget(mine)
    report = _billed_report(model)
    assert _status(report, "billed_failure_accounting") is CheckStatus.NOT_OBSERVED
    assert model.cost_budget is mine


def test_a_bus_the_case_bound_before_the_suite_stays_bound_alone_after():
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ModelInvocationEvent

    model = ConformingFakeModel()
    mine = AgentEventBus()
    heard = []
    mine.subscribe(ModelInvocationEvent, heard.append)
    model.bind_event_bus(mine)
    check_chat_model_conformance(_case(model))
    assert [bus for bus, _ in model._bound_buses.values()] == [mine]
    heard.clear()
    asyncio.run(model.ainvoke([Message(role="user", content="hi")]))
    assert len(heard) == 1


def test_the_suite_leaves_no_bus_bound_on_a_model_it_found_unbound():
    model = ConformingFakeModel()
    check_chat_model_conformance(_case(model))
    assert not model._observed()


class _CountingModel(ConformingFakeModel):
    """The conforming fake, counting every entry-point call for the spend pin.

    A call that raises before anything reaches the fake's request log, while
    no failure mode is active, is counted as a refusal as well. Both tallies
    are mutable containers, so a shallow copy the suite makes of the model
    counts into the same totals.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls: Dict[str, int] = {
            "invoke": 0,
            "ainvoke": 0,
            "stream": 0,
            "astream": 0,
        }
        self._refused: List[int] = [0]
        # concurrent_calls runs invoke from several threads at once, so
        # each update goes under one lock and the counts stay exact.
        self._count_lock = threading.Lock()

    def _count(self, entry: str) -> None:
        with self._count_lock:
            self.calls[entry] += 1

    @property
    def refusals(self) -> int:
        return self._refused[0]

    def _count_refusal(self, sent_before: int) -> None:
        with self._count_lock:
            if len(self.requests) == sent_before and not self.failing:
                self._refused[0] += 1

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._count("invoke")
        sent = len(self.requests)
        try:
            return super().invoke(messages, **kwargs)
        except Exception:
            self._count_refusal(sent)
            raise

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._count("ainvoke")
        sent = len(self.requests)
        try:
            return await super().ainvoke(messages, **kwargs)
        except Exception:
            self._count_refusal(sent)
            raise

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        self._count("stream")
        sent = len(self.requests)
        try:
            yield from super().stream(messages, **kwargs)
        except Exception:
            self._count_refusal(sent)
            raise

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        self._count("astream")
        sent = len(self.requests)
        try:
            async for chunk in super().astream(messages, **kwargs):
                yield chunk
        except Exception:
            self._count_refusal(sent)
            raise


def test_a_full_report_spends_the_documented_number_of_calls():
    # The case docstring states the spend so a live case knows its cost;
    # this pin moves whenever a check adds or removes a call.
    model = _CountingModel()
    report = check_chat_model_conformance(
        _case(model, billed_failure_mode=model.billed)
    )
    assert report.ok, report.render()
    # Ninety-eight plus four for the fake's one provider option synonym, and
    # four for response_schema_handling, which refuses the schema the fake
    # does not declare on every entry. control_token_text_inert spends three
    # (forged text, a forged tool turn, clean text); the fake's declaration
    # answers at once, so control_token_texts_declared spends none.
    # concurrent_calls spends eight ainvoke and eight invoke.
    assert model.calls == {"invoke": 20, "ainvoke": 59, "stream": 13, "astream": 14}
    assert sum(model.calls.values()) == 106
    # Forty-one refusals plus four for the synonym and four for the schema,
    # as the case docstring states.
    assert model.refusals == 49


def test_a_model_with_no_stop_limit_spends_five_calls_fewer():
    model = _CountingModel()
    model.max_stop = None
    report = check_chat_model_conformance(_case(model))
    _assert_conforms_but_for_the_billed_row(report)
    assert sum(model.calls.values()) == 100


class _HostileReplyMessage(Message):
    """A reply whose usage read raises; accounting must survive it."""

    def __getattribute__(self, name: str):
        if name == "usage":
            raise RuntimeError("hostile usage")
        return super().__getattribute__(name)


class _HostileReplyModel(ConformingFakeModel):
    def _reply(self) -> Message:
        return _HostileReplyMessage(role="assistant", content=self.reply_text)


def test_a_hostile_reply_still_lands_one_invocation_event_per_call():
    report = check_chat_model_conformance(_case(_HostileReplyModel()))
    assert _status(report, "model_invocation_event") is CheckStatus.PASSED


def _forged_record(**overrides) -> ModelCapabilities:
    values = dict(
        streaming=True,
        tool_calling=False,
        vision=False,
        max_context_window=None,
        generation_options=frozenset(GENERATION_OPTION_NAMES),
    )
    values.update(overrides)
    forged = object.__new__(ModelCapabilities)
    for name, value in values.items():
        object.__setattr__(forged, name, value)
    return forged


class _BlockingTruth:
    ran = False

    def __bool__(self):
        type(self).ran = True
        time.sleep(0.4)
        return True


class _ForgedVisionModel(_RefusingTextModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _forged_record(vision=_BlockingTruth())


def test_vision_check_never_runs_a_forged_vision_value_s_truth_method():
    _BlockingTruth.ran = False
    report = check_chat_model_conformance(_case(_ForgedVisionModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.PASSED
    assert _BlockingTruth.ran is False


class _ForgedEntriesModel(_TypedRefusalModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _forged_record(generation_options=frozenset({"max_tokens", 7, object()}))


def test_generation_option_check_ignores_forged_non_str_entries():
    report = check_chat_model_conformance(_case(_ForgedEntriesModel()))
    assert _status(report, "generation_option_handling") is CheckStatus.PASSED
    assert "carries max_tokens" in _detail(report, "generation_option_handling")


class _ForgedContainerModel(_TypedRefusalModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _forged_record(generation_options=["max_tokens"])


def test_generation_option_check_fails_a_declaration_that_is_not_a_frozenset():
    report = check_chat_model_conformance(_case(_ForgedContainerModel()))
    assert _status(report, "generation_option_handling") is CheckStatus.FAILED
    assert "not a frozenset" in _detail(report, "generation_option_handling")


@dataclass(frozen=True)
class _WiderRecord(ModelCapabilities):
    extra_flag: bool = True


class _WiderRecordModel(ConformingFakeModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _WiderRecord(**asdict(super().get_model_capabilities()))


def test_capability_detail_names_only_the_record_s_own_flags():
    report = check_chat_model_conformance(_case(_WiderRecordModel()))
    assert _status(report, "capabilities") is CheckStatus.PASSED
    assert _detail(report, "capabilities") == "declares streaming, vision, tool_results"


class _ForgedForeignNameModel(_TypedRefusalModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _forged_record(
            generation_options=frozenset({"max_tokens", "x" * 5000, "num_predict"})
        )


def test_generation_option_detail_names_only_vocabulary_entries():
    report = check_chat_model_conformance(_case(_ForgedForeignNameModel()))
    assert _status(report, "generation_option_handling") is CheckStatus.PASSED
    detail = _detail(report, "generation_option_handling")
    assert "carries max_tokens;" in detail
    assert "num_predict" not in detail
    assert len(detail) < 300


class _NoRequestEventModel(ConformingFakeModel):
    """Builds its requests without publishing them."""

    def _emit_request(self, messages, roles, rendered=None) -> None:
        return None


class _DoubleRequestEventModel(ConformingFakeModel):
    """Publishes every request twice."""

    def _emit_request(self, messages, roles, rendered=None) -> None:
        super()._emit_request(messages, roles, rendered)
        super()._emit_request(messages, roles, rendered)


class _UnjoinedRequestEventModel(ConformingFakeModel):
    """Publishes a digest of other messages, so the event joins no invocation."""

    def _emit_request(self, messages, roles, rendered=None) -> None:
        super()._emit_request(
            [Message(role="user", content="something else")], roles, rendered
        )


class _ProviderRoleModel(ConformingFakeModel):
    """Passes the provider's own role name; the shared helper refuses to publish it."""

    def _emit_request(self, messages, roles, rendered=None) -> None:
        super()._emit_request(
            messages,
            tuple("model" if r == "assistant" else r for r in roles) + ("model",),
            rendered,
        )


class _DirectProviderRoleModel(ConformingFakeModel):
    """Publishes its own event, bypassing the helper, with a provider role name."""

    def _emit_request(self, messages, roles, rendered=None) -> None:
        from fairlib.core.events import ModelRequestEvent
        from fairlib.core.model_invocation import request_digest

        assert self._observed() and self._invocation_identity
        self._emit_event(
            ModelRequestEvent(
                model_name=self._invocation_identity[0],
                provider=self._invocation_identity[1],
                request_digest=request_digest(messages),
                roles=("system", "model"),
            )
        )


def test_request_event_passes_a_conforming_model():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert _status(report, "request_event") is CheckStatus.PASSED


@pytest.mark.parametrize(
    "model_class, fragment",
    [
        (_NoRequestEventModel, "0 ModelRequestEvent"),
        (_DoubleRequestEventModel, "2 ModelRequestEvent"),
        (_UnjoinedRequestEventModel, "request_digest"),
        (_ProviderRoleModel, "0 ModelRequestEvent"),
        (_DirectProviderRoleModel, "Role vocabulary"),
    ],
)
def test_request_event_fails_a_broken_twin(model_class, fragment):
    report = check_chat_model_conformance(_case(model_class()))
    assert _status(report, "request_event") is CheckStatus.FAILED
    assert fragment in _detail(report, "request_event")


def test_a_missing_request_event_names_the_refused_role_cause():
    report = check_chat_model_conformance(_case(_ProviderRoleModel()))
    detail = _detail(report, "request_event")
    assert "outside fairlib's Role vocabulary" in detail
    assert "warning log" in detail


class _CaptureOffLeakModel(ConformingFakeModel):
    """Capture is off, yet it publishes rendered text past the shared helper."""

    def _emit_request(self, messages, roles, rendered=None) -> None:
        from fairlib.core.events import ModelRequestEvent
        from fairlib.core.model_invocation import request_digest

        assert self._observed() and self._invocation_identity
        self._emit_event(
            ModelRequestEvent(
                model_name=self._invocation_identity[0],
                provider=self._invocation_identity[1],
                request_digest=request_digest(messages),
                roles=tuple(roles),
                rendered="tool output and user data",
            )
        )


class _CaptureOnModel(ConformingFakeModel):
    """Opts in through the interface helper and passes its rendered text."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._init_capture_rendered_prompt(True)

    def _emit_request(self, messages, roles, rendered=None) -> None:
        super()._emit_request(messages, roles, "the rendered prompt")


class _SilentStreamModel(ConformingFakeModel):
    """Publishes its one-shot requests but not its async stream's."""

    async def astream(self, messages, **kwargs):
        self._silent = True
        try:
            async for chunk in super().astream(messages, **kwargs):
                yield chunk
        finally:
            self._silent = False

    def _emit_request(self, messages, roles, rendered=None) -> None:
        if getattr(self, "_silent", False):
            return
        super()._emit_request(messages, roles, rendered)


class _DoubleStreamModel(ConformingFakeModel):
    """Publishes its async stream's request twice."""

    async def astream(self, messages, **kwargs):
        super()._emit_request(messages, tuple(m.role for m in messages))
        async for chunk in super().astream(messages, **kwargs):
            yield chunk


class _NoStreamingModel(ConformingFakeModel):
    """Declares no streaming capability."""

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=True,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )


def test_request_event_fails_rendered_text_published_with_capture_off():
    report = check_chat_model_conformance(_case(_CaptureOffLeakModel()))
    assert _status(report, "request_event") is CheckStatus.FAILED
    assert "capture_rendered_prompt" in _detail(report, "request_event")


def test_request_event_passes_rendered_text_under_capture():
    report = check_chat_model_conformance(_case(_CaptureOnModel()))
    assert _status(report, "request_event") is CheckStatus.PASSED


@pytest.mark.parametrize(
    "model_class, fragment",
    [
        (_SilentStreamModel, "astream published 0 ModelRequestEvent"),
        (_DoubleStreamModel, "astream published 2 ModelRequestEvent"),
    ],
)
def test_request_event_fails_a_stream_twin(model_class, fragment):
    report = check_chat_model_conformance(_case(model_class()))
    assert _status(report, "request_event") is CheckStatus.FAILED
    assert fragment in _detail(report, "request_event")


def test_request_event_names_the_stream_half_it_checked():
    report = check_chat_model_conformance(_case(ConformingFakeModel()))
    assert "astream" in _detail(report, "request_event")


def test_request_event_leaves_out_the_stream_half_without_streaming():
    report = check_chat_model_conformance(_case(_NoStreamingModel()))
    assert _status(report, "request_event") is CheckStatus.PASSED
    assert "declares no streaming" in _detail(report, "request_event")


# The message-role contract checks.


def _finding(check_name: str, case: ChatModelConformanceCase):
    check = dict(_CHECKS)[check_name]
    return asyncio.run(check(case))


class _FalseToolResultsModel(ConformingFakeModel):
    """The conforming fake declaring no native tool results: it refuses tool turns."""

    def get_model_capabilities(self) -> ModelCapabilities:
        return replace(super().get_model_capabilities(), tool_results=False)


class _SkipsRoleCheck(ConformingFakeModel):
    """Sends whatever it is given; the base for the models that skip the role check."""

    def _record(self, messages, options=None) -> None:
        self._emit_request(messages, tuple(m.role for m in messages))
        self.requests.append(
            {
                "payload": [
                    (m.role, m.content, (), m.tool_calls, m.tool_call_id)
                    for m in messages
                ],
                "generation": dict(options or {}),
            }
        )


class _HoistingModel(_SkipsRoleCheck):
    """Moves the last user turn into the system instruction."""

    def _record(self, messages, options=None) -> None:
        if len(messages) > 2 and messages[-1].role == "user":
            system = Message(
                role="system", content=f"{messages[0].content} {messages[-1].content}"
            )
            messages = [system, *messages[1:-1]]
        super()._record(messages, options)


class _ReorderingModel(_SkipsRoleCheck):
    """Sends the non-system turns in reverse order."""

    def _record(self, messages, options=None) -> None:
        head = [m for m in messages if m.role == "system"]
        tail = [m for m in messages if m.role != "system"]
        super()._record(head + tail[::-1], options)


class _DropsLastTurnModel(_SkipsRoleCheck):
    def _record(self, messages, options=None) -> None:
        super()._record(messages[:-1], options)


def test_message_order_delivery_passes_a_conforming_model():
    finding = _finding("message_order_delivery", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_HoistingModel, "out of order"),
        (_ReorderingModel, "out of order"),
        (_DropsLastTurnModel, "0 time(s)"),
    ],
)
def test_message_order_delivery_fails_a_broken_twin(model_class, fragment):
    finding = _finding("message_order_delivery", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


def test_message_order_delivery_is_not_observed_without_a_recording_hook():
    finding = _finding(
        "message_order_delivery", _case(ConformingFakeModel(), recorded_request=None)
    )
    assert finding.status is CheckStatus.NOT_OBSERVED


class _HoistsLateSystemModel(_SkipsRoleCheck):
    def _record(self, messages, options=None) -> None:
        systems = [m for m in messages if m.role == "system"]
        rest = [m for m in messages if m.role != "system"]
        super()._record(systems + rest, options)


class _SendsLateSystemInPlaceModel(_SkipsRoleCheck):
    """Sends a late system message where it stands."""


class _UntypedRefusalModel(ConformingFakeModel):
    def _checked_messages(self, messages):
        if any(m.role == "system" for m in messages[1:]):
            raise ValueError("late system message")
        return super()._checked_messages(messages)


class _DegradingRefusalModel(ConformingFakeModel):
    def _checked_messages(self, messages):
        if any(m.role == "system" for m in messages[1:]):
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.BAD_REQUEST, "late system", provider="fake"
            )
        return super()._checked_messages(messages)


class _AcceptsUnknownRoleModel(ConformingFakeModel):
    def _checked_messages(self, messages):
        return super()._checked_messages(
            [m for m in messages if m.role in ("system", "user", "assistant", "tool")]
        )


def test_non_leading_system_refusal_passes_a_conforming_model():
    finding = _finding("non_leading_system_refusal", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_HoistsLateSystemModel, "accepted a system message after"),
        (_SendsLateSystemInPlaceModel, "accepted a system message after"),
        (_UntypedRefusalModel, "ValueError"),
        (_DegradingRefusalModel, "DegradedResponse"),
        (_AcceptsUnknownRoleModel, "accepted a role outside"),
    ],
)
def test_non_leading_system_refusal_fails_a_broken_twin(model_class, fragment):
    finding = _finding("non_leading_system_refusal", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


class _RemapsToolToSystemModel(ConformingFakeModel):
    """Declares tool results but sends the tool turn as a system message."""

    def _record(self, messages, options=None) -> None:
        self._checked_messages(messages)
        remapped = [
            Message(role="system", content=m.content) if m.role == "tool" else m
            for m in messages
        ]
        self._emit_request(messages, tuple(m.role for m in remapped))
        self.requests.append(
            {"payload": [(m.role, m.content, m.tool_calls) for m in remapped]}
        )


class _CarriesWhileDeclaringFalseModel(_SkipsRoleCheck):
    def get_model_capabilities(self) -> ModelCapabilities:
        return replace(super().get_model_capabilities(), tool_results=False)


class _RefusesWhileDeclaringTrueModel(ConformingFakeModel):
    def _checked_messages(self, messages):
        if any(m.role == "tool" for m in messages):
            raise ConfigurationError("no tool turns here")
        return super()._checked_messages(messages)


class _AcceptsUnpairedModel(ConformingFakeModel):
    def _checked_messages(self, messages):
        return messages


def test_tool_result_handling_passes_a_carrying_model():
    finding = _finding("tool_result_handling", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert finding.detail.startswith("carries a paired tool turn")


def test_tool_result_handling_passes_a_refusing_model():
    finding = _finding("tool_result_handling", _case(_FalseToolResultsModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert finding.detail.startswith("refuses tool turns")


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_RemapsToolToSystemModel, "request event reports roles"),
        (
            _CarriesWhileDeclaringFalseModel,
            "does not declare tool_results but accepted",
        ),
        (_RefusesWhileDeclaringTrueModel, "declares tool_results but refused"),
        (_AcceptsUnpairedModel, "accepted an unkeyed tool message"),
    ],
)
def test_tool_result_handling_fails_a_broken_twin(model_class, fragment):
    finding = _finding("tool_result_handling", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


def test_a_refusal_check_runs_every_entry_of_a_streaming_model():
    model = _CountingModel()
    finding = _finding("non_leading_system_refusal", _case(model))
    assert finding.status is CheckStatus.PASSED
    assert model.calls == {"invoke": 2, "ainvoke": 2, "stream": 2, "astream": 2}


class _SkipsRoleCheckOnStreamModel(ConformingFakeModel):
    """Checks roles on every entry but stream."""

    def stream(self, messages, **kwargs):
        self._enforce_model_capability()
        self._emit_request(messages, tuple(m.role for m in messages))
        self.requests.append({"payload": [(m.role, m.content) for m in messages]})
        yield Message(role="assistant", content=self.reply_text)


def test_a_role_check_forgotten_on_one_entry_fails():
    finding = _finding(
        "non_leading_system_refusal", _case(_SkipsRoleCheckOnStreamModel())
    )
    assert finding.status is CheckStatus.FAILED
    assert finding.detail.startswith("stream accepted")


class _SkipsGateOnInvokeModel(ConformingFakeModel):
    """Consults the capability bag on every entry but invoke."""

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            self._record(messages, kwargs)
            return call.completed(self._reply())


def test_a_capability_gate_forgotten_on_one_entry_fails():
    report = check_chat_model_conformance(_case(_SkipsGateOnInvokeModel()))
    assert _status(report, "model_capability_gating") is CheckStatus.FAILED
    assert _detail(report, "model_capability_gating").startswith("invoke accepted")


class _GatesWithoutTheEventModel(ConformingFakeModel):
    """Refuses a denied model on every entry but publishes no CapabilityDeniedEvent."""

    def _enforce_model_capability(self) -> None:
        enforce_model_capability_for_llm(self)


def test_a_capability_gate_that_publishes_no_event_fails():
    report = check_chat_model_conformance(_case(_GatesWithoutTheEventModel()))
    assert _status(report, "model_capability_gating") is CheckStatus.FAILED
    assert "CapabilityDeniedEvent" in _detail(report, "model_capability_gating")


class _SkipsImageRefusalOnStreamModel(_RefusingTextModel):
    """Refuses images on every entry but stream, where they are dropped."""

    def stream(self, messages, **kwargs):
        self._enforce_model_capability()
        ConformingFakeModel._record(
            self, [Message(role=m.role, content=m.content) for m in messages]
        )
        yield Message(role="assistant", content=self.reply_text)


def test_an_image_refusal_forgotten_on_one_entry_fails():
    report = check_chat_model_conformance(_case(_SkipsImageRefusalOnStreamModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.FAILED
    assert _detail(report, "vision_image_handling").startswith("stream accepted")


def test_the_gate_and_the_image_refusal_run_on_every_entry_of_a_conforming_model():
    report = check_chat_model_conformance(_case(_RefusingTextModel()))
    assert _status(report, "vision_image_handling") is CheckStatus.PASSED
    assert "on every entry" in _detail(report, "vision_image_handling")
    assert _status(report, "model_capability_gating") is CheckStatus.PASSED


# The bind contract: fan-out and unbind.


class _ReplacingBindModel(ConformingFakeModel):
    """Keeps only the last bus bound, the pre-fan-out behavior."""

    def bind_event_bus(self, bus) -> None:
        self._bound_buses = {}
        super().bind_event_bus(bus)


class _DoubleDeliveryModel(ConformingFakeModel):
    """Delivers every event twice to each bus."""

    def _emit_event(self, event) -> None:
        super()._emit_event(event)
        super()._emit_event(event)


class _IgnoresUnbindModel(ConformingFakeModel):
    def unbind_event_bus(self, bus) -> None:
        return None


class _DropsOnFirstUnbindModel(ConformingFakeModel):
    """Forgets a bus at its first unbind however often it was bound."""

    def unbind_event_bus(self, bus) -> None:
        if self._bound_buses:
            self._bound_buses.pop(id(bus), None)


def test_bus_fan_out_passes_a_conforming_model():
    finding = _finding("bus_fan_out", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_ReplacingBindModel, "two bound buses heard 0 and 2"),
        (_DoubleDeliveryModel, "the same event more than once"),
        (_IgnoresUnbindModel, "an unbound bus still heard"),
        (_DropsOnFirstUnbindModel, "bound twice and unbound once heard 0"),
    ],
)
def test_bus_fan_out_fails_a_broken_twin(model_class, fragment):
    finding = _finding("bus_fan_out", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


class _NoStreamUsageModel(ConformingFakeModel):
    def _chunks(self) -> List[Message]:
        return [Message(role="assistant", content=self.reply_text)]


class _EarlyStreamUsageModel(ConformingFakeModel):
    def _chunks(self) -> List[Message]:
        head, tail = super()._chunks()
        return [
            Message(role="assistant", content=head.content, usage=tail.usage),
            tail,
        ]


def test_streaming_usage_passes_a_conforming_model():
    finding = _finding("streaming_usage", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_NoStreamUsageModel, "the last chunk of stream carries no Usage"),
        (_EarlyStreamUsageModel, "stream carried a Usage before its last chunk"),
    ],
)
def test_streaming_usage_fails_a_broken_twin(model_class, fragment):
    finding = _finding("streaming_usage", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


def test_streaming_usage_does_not_apply_to_a_model_that_does_not_stream():
    finding = _finding("streaming_usage", _case(_NoStreamingModel()))
    assert finding.status is CheckStatus.NOT_APPLICABLE


class _SkipsOptionCheckOnAstreamModel(ConformingFakeModel):
    """Checks options on every entry but astream, where anything passes."""

    async def astream(self, messages, **kwargs):
        self._enforce_model_capability()
        self._checked_messages(messages)
        self._emit_request(messages, tuple(m.role for m in messages))
        self.requests.append({"payload": [(m.role, m.content) for m in messages]})
        for chunk in self._chunks():
            yield chunk


def test_an_option_check_forgotten_on_one_entry_fails():
    finding = _finding(
        "generation_option_handling", _case(_SkipsOptionCheckOnAstreamModel())
    )
    assert finding.status is CheckStatus.FAILED
    assert finding.detail.startswith("astream accepted a request body option")


class _IgnoresRunOptionsModel(ConformingFakeModel):
    """Checks call keywords but never reads the run's options."""

    def _checked_call_options(self, kwargs):
        from fairlib.core.generation_options import canonical_option_names

        return self._checked_option_names(canonical_option_names(kwargs))


def test_a_model_that_drops_the_run_options_fails():
    finding = _finding("generation_option_handling", _case(_IgnoresRunOptionsModel()))
    assert finding.status is CheckStatus.FAILED
    assert "generation_options_scope does not reach the request" in finding.detail


class _PositionalOnlyModel(ConformingFakeModel):
    """Takes no construction keywords: ModelManager could not build it."""

    def __init__(self) -> None:
        super().__init__()


class _NamelessModel(ConformingFakeModel):
    def describe_config(self) -> ModelDescription:
        return replace(super().describe_config(), model_name="  ")


def test_construction_passes_a_conforming_model():
    finding = _finding("construction", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_PositionalOnlyModel, "does not accept model_name, timeout, options"),
        (_NamelessModel, "model_name is not a non-empty str"),
    ],
)
def test_construction_fails_a_broken_twin(model_class, fragment):
    finding = _finding("construction", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


def test_the_chat_model_docstring_names_every_check():
    from fairlib.core.interfaces.llm import AbstractChatModel

    doc = AbstractChatModel.__doc__ or ""
    missing = [name for name, _ in _CHECKS if name not in doc]
    assert missing == []


# The stop-count limit.


def test_a_declared_stop_limit_that_is_enforced_passes():
    finding = _finding("stop_sequence_limit", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "3" in finding.detail


def test_the_declared_limit_itself_is_carried_to_the_request():
    model = ConformingFakeModel()
    _finding("stop_sequence_limit", _case(model))
    carried = [r for r in model.requests if len(r["generation"].get("stop", ())) == 3]
    assert carried


def test_no_declared_stop_limit_does_not_apply_and_says_why():
    model = ConformingFakeModel()
    model.max_stop = None
    finding = _finding("stop_sequence_limit", _case(model))
    assert finding.status is CheckStatus.NOT_APPLICABLE
    assert "no stop-sequence limit" in finding.detail


class _NoStopModel(ConformingFakeModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=True,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES - {"stop"}),
            tool_results=True,
            max_stop_sequences=2,
            guaranteed_concurrent_calls=None,
        )


def test_the_limit_does_not_apply_to_a_model_that_does_not_carry_stop():
    finding = _finding("stop_sequence_limit", _case(_NoStopModel()))
    assert finding.status is CheckStatus.NOT_APPLICABLE
    assert "does not carry stop" in finding.detail


class _UnenforcedStopLimitModel(ConformingFakeModel):
    """Declares a limit of 3 but lets a longer stop list through to the transport."""

    def _checked_call_options(self, kwargs):
        options = dict(kwargs)
        stop = options.pop("stop", None)
        checked = super()._checked_call_options(options)
        if stop is not None:
            checked["stop"] = stop
        return checked

    def _merged(self, call: Dict[str, Any]) -> Dict[str, Any]:
        return {**self.options, **call}


def test_a_declared_limit_that_is_not_enforced_fails():
    finding = _finding("stop_sequence_limit", _case(_UnenforcedStopLimitModel()))
    assert finding.status is CheckStatus.FAILED
    assert "4 stop sequences" in finding.detail


class _OverRefusingStopModel(ConformingFakeModel):
    """Declares a limit of 3 but refuses even 3 stop sequences."""

    def _checked_call_options(self, kwargs):
        stop = kwargs.get("stop")
        if isinstance(stop, list) and len(stop) >= 3:
            from fairlib.core.errors import ConfigurationError

            raise ConfigurationError("too many stops")
        return super()._checked_call_options(kwargs)


def test_a_model_that_refuses_its_own_declared_limit_fails():
    finding = _finding("stop_sequence_limit", _case(_OverRefusingStopModel()))
    assert finding.status is CheckStatus.FAILED
    assert "the declared limit" in finding.detail


class _HugeStopLimitModel(ConformingFakeModel):
    max_stop = 2**40


def test_a_limit_too_large_to_probe_is_not_observed_without_building_the_list():
    finding = _finding("stop_sequence_limit", _case(_HugeStopLimitModel()))
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert "too large to probe" in finding.detail


# Only an assistant message carries tool_calls.


class _SendsUserToolCallsModel(ConformingFakeModel):
    """Checks roles but strips tool_calls off a user message before the check."""

    def _checked_messages(self, messages):
        return super()._checked_messages(
            [
                Message(role=m.role, content=m.content)
                if m.role == "user" and m.tool_calls
                else m
                for m in messages
            ]
        )


class _UntypedUserToolCallsRefusalModel(ConformingFakeModel):
    def _checked_messages(self, messages):
        if any(m.role == "user" and m.tool_calls for m in messages):
            raise KeyError("function")
        return super()._checked_messages(messages)


def test_tool_calls_role_refusal_passes_a_conforming_model():
    finding = _finding("tool_calls_role_refusal", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_SendsUserToolCallsModel, "accepted a user message carrying tool_calls"),
        (_UntypedUserToolCallsRefusalModel, "KeyError"),
    ],
)
def test_tool_calls_role_refusal_fails_a_broken_twin(model_class, fragment):
    finding = _finding("tool_calls_role_refusal", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


# Provider option synonyms.


class _NoSynonymModel(ConformingFakeModel):
    provider_option_names = frozenset()
    provider_option_aliases = MappingProxyType({})


class _CountingNoSynonymModel(_NoSynonymModel, _CountingModel):
    pass


class _AcceptsDoubleNamingModel(ConformingFakeModel):
    """Drops the synonym before the option rule, so both names are accepted."""

    def _checked_call_options(self, kwargs):
        kept = {k: v for k, v in kwargs.items() if k != "fake_budget"}
        return super()._checked_call_options(kept)


class _SynonymOfAnUncarriedOptionModel(ConformingFakeModel):
    provider_option_names = frozenset({"fake_k"})
    provider_option_aliases = MappingProxyType({"fake_k": "top_k"})

    def get_model_capabilities(self) -> ModelCapabilities:
        record = super().get_model_capabilities()
        return replace(record, generation_options=record.generation_options - {"top_k"})


class _MalformedSynonymModel(ConformingFakeModel):
    provider_option_names = frozenset({"fake_budget"})
    provider_option_aliases = [("fake_budget", "max_tokens")]  # type: ignore[assignment]


def test_option_synonym_handling_does_not_apply_to_a_model_without_synonyms():
    finding = _finding("option_synonym_handling", _case(_NoSynonymModel()))
    assert finding.status is CheckStatus.NOT_APPLICABLE


def test_option_synonym_handling_passes_a_model_whose_synonyms_are_refused_beside_their_option():
    finding = _finding("option_synonym_handling", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_AcceptsDoubleNamingModel, "accepted max_tokens named together"),
        (_SynonymOfAnUncarriedOptionModel, "does not carry"),
        (_MalformedSynonymModel, "provider_option_aliases is refused"),
    ],
)
def test_option_synonym_handling_fails_a_broken_twin(model_class, fragment):
    finding = _finding("option_synonym_handling", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


def test_a_model_without_synonyms_spends_four_calls_fewer():
    model = _CountingNoSynonymModel()
    report = check_chat_model_conformance(_case(model))
    _assert_conforms_but_for_the_billed_row(report)
    assert sum(model.calls.values()) == 101
    assert model.refusals == 45


# The construction stop layer.


class _ReplacingConstructionStopModel(ConformingFakeModel):
    """Lets a call's options replace the construction options per name, stop included."""

    def _merged(self, call: Dict[str, Any]) -> Dict[str, Any]:
        return {**self.options, **call}


class _UncountedConstructionStopModel(ConformingFakeModel):
    """Adds the construction stop to the call's but never counts it against the limit."""

    def _merged(self, call: Dict[str, Any]) -> Dict[str, Any]:
        merged = {**self.options, **call}
        stops = list(self.options.get("stop", [])) + list(call.get("stop", []))
        if stops:
            merged["stop"] = stops
        return merged


def test_construction_stop_merge_passes_a_conforming_model():
    finding = _finding("construction_stop_merge", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "3" in finding.detail


def test_construction_stop_merge_carries_both_stops_to_the_request():
    built: List[ConformingFakeModel] = []
    model = ConformingFakeModel()
    factory = _construction_stop_factory(model)

    def recording(stop: str) -> ChatModelConformanceCase:
        case = factory(stop)
        built.append(case.model)
        return case

    _finding("construction_stop_merge", _case(model, construction_stop_case=recording))
    (subject,) = built
    stops = [r["generation"].get("stop") for r in subject.requests]
    assert any(
        stop is not None and len(stop) == 2 and stop[0].endswith("construction-stop")
        for stop in stops
    ), stops


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_ReplacingConstructionStopModel, "does not reach the request payload"),
        (_UncountedConstructionStopModel, "accepted"),
    ],
)
def test_construction_stop_merge_fails_a_broken_twin(model_class, fragment):
    finding = _finding("construction_stop_merge", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


def test_construction_stop_merge_is_not_observed_without_a_construction_stop_case():
    case = _case(ConformingFakeModel(), construction_stop_case=None)
    finding = _finding("construction_stop_merge", case)
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert "construction stop" in finding.detail


def test_construction_stop_merge_does_not_apply_to_a_model_that_does_not_carry_stop():
    finding = _finding("construction_stop_merge", _case(_NoStopModel()))
    assert finding.status is CheckStatus.NOT_APPLICABLE
    assert "does not carry stop" in finding.detail


def test_construction_stop_merge_without_a_limit_checks_the_carriage_only():
    model = ConformingFakeModel()
    model.max_stop = None
    finding = _finding("construction_stop_merge", _case(model))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "no stop-sequence limit" in finding.detail


def test_construction_stop_merge_with_a_limit_of_one_still_refuses_the_pair():
    model = ConformingFakeModel()
    model.max_stop = 1
    finding = _finding("construction_stop_merge", _case(model))
    assert finding.status is CheckStatus.PASSED, finding.detail
    model = _UncountedConstructionStopModel()
    model.max_stop = 1
    finding = _finding("construction_stop_merge", _case(model))
    assert finding.status is CheckStatus.FAILED


def test_construction_stop_merge_fails_when_the_case_factory_raises():
    def broken(stop: str) -> ChatModelConformanceCase:
        raise ConfigurationError("cannot build")

    case = _case(ConformingFakeModel(), construction_stop_case=broken)
    finding = _finding("construction_stop_merge", case)
    assert finding.status is CheckStatus.FAILED
    assert "construction_stop_case raised" in finding.detail


def test_construction_stop_merge_fails_when_the_factory_returns_no_case():
    case = _case(ConformingFakeModel(), construction_stop_case=lambda stop: object())
    finding = _finding("construction_stop_merge", case)
    assert finding.status is CheckStatus.FAILED
    assert "did not return a ChatModelConformanceCase" in finding.detail


def test_the_construction_stop_model_spends_five_calls():
    built: List[_CountingModel] = []

    def build(stop: str) -> ChatModelConformanceCase:
        subject = _CountingModel(options={"stop": [stop]})
        built.append(subject)
        return _case(subject, construction_stop_case=None)

    model = _CountingModel()
    report = check_chat_model_conformance(_case(model, construction_stop_case=build))
    _assert_conforms_but_for_the_billed_row(report)
    (subject,) = built
    # One carried call, then the over-long pair refused on every entry.
    assert subject.calls == {"invoke": 1, "ainvoke": 2, "stream": 1, "astream": 1}


# The response_schema contract.


class _SchemaDeclaringModel(ConformingFakeModel):
    """Declares response_schema and a synonym, judged by the grammar dialect."""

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

    def response_schema_refusal(self, schema):
        from fairlib.modules.mal.schema_dialects import OPENAI_STRICT, schema_refusal

        return schema_refusal(schema, OPENAI_STRICT)

    def control_token_texts(self) -> frozenset[str]:
        # A structured-role provider, as the hosted APIs are.
        return frozenset()

    def _record(self, messages, options=None):
        self._checked_messages(messages)
        checked = self._merged(self._checked_call_options(options or {}))
        schema = self._call_response_schema(checked)
        self._emit_request(
            messages, tuple(m.role for m in messages), response_schema=schema
        )
        if self.failing:
            raise DegradedResponse.classify(
                ConnectionError("transport down"), provider="fake"
            )
        self.requests.append(
            {
                "payload": [
                    (
                        m.role,
                        m.content,
                        tuple(
                            base64.b64encode(image).decode("ascii")
                            for image in m.images
                        ),
                        m.tool_calls,
                        m.tool_call_id,
                    )
                    for m in messages
                ],
                "generation": checked,
                "schema": schema,
            }
        )


class _SchemaWithoutDialectModel(_SchemaDeclaringModel):
    def response_schema_refusal(self, schema):
        return AbstractChatModel.response_schema_refusal(self, schema)


class _SchemaIgnoringVerdictModel(_SchemaDeclaringModel):
    """Sends the open bag its verdict refuses, by dropping it before the option check."""

    def _record(self, messages, options=None):
        options = dict(options or {})
        schema = options.get("response_schema", {})
        if "fairlib_conformance_open_bag" in str(schema):
            options.pop("response_schema")
        super()._record(messages, options)


class _SchemaWithoutDigestModel(_SchemaDeclaringModel):
    def _emit_request(self, messages, roles, rendered=None, response_schema=None):
        super()._emit_request(messages, roles, rendered)


class _SchemaPersistedModel(_SchemaDeclaringModel):
    def _checked_persisted_options(self, kwargs):
        return dict(kwargs)


class _SchemaDroppedModel(_SchemaDeclaringModel):
    """Emits the digest but never sends the schema."""

    def _record(self, messages, options=None):
        super()._record(messages, options)
        self.requests[-1].pop("schema")
        self.requests[-1]["generation"].pop("response_schema", None)


def test_response_schema_handling_passes_a_declarer_with_a_dialect():
    model = _SchemaDeclaringModel()
    finding = _finding("response_schema_handling", _case(model))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "2 spelling(s)" in finding.detail
    assert "open bag refused" in finding.detail
    assert "recursion carried" in finding.detail


def test_response_schema_handling_is_not_observed_without_a_payload_hook():
    model = _SchemaDroppedModel()
    finding = _finding("response_schema_handling", _case(model, recorded_request=None))
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert "no recorded_request hook to observe the payload" in finding.detail


def test_response_schema_handling_passes_a_model_that_refuses_it_everywhere():
    finding = _finding("response_schema_handling", _case(ConformingFakeModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "does not declare response_schema" in finding.detail


def test_a_full_report_on_a_schema_declarer_passes():
    report = check_chat_model_conformance(_case(_SchemaDeclaringModel()))
    _assert_conforms_but_for_the_billed_row(report)


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_SchemaWithoutDialectModel, "refuses a plain closed object"),
        (_SchemaIgnoringVerdictModel, "it is refused typed, never sent"),
        (_SchemaWithoutDigestModel, "does not state its digest"),
        (_SchemaPersistedModel, "accepted as a construction option"),
        (_SchemaDroppedModel, "does not reach the request payload"),
    ],
)
def test_response_schema_handling_fails_a_broken_twin(model_class, fragment):
    finding = _finding("response_schema_handling", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


def test_request_event_fails_a_digest_on_a_call_without_a_schema():
    class _AlwaysDigest(ConformingFakeModel):
        def _emit_request(self, messages, roles, rendered=None, response_schema=None):
            super()._emit_request(messages, roles, rendered, response_schema={})

    finding = _finding("request_event", _case(_AlwaysDigest()))
    assert finding.status is CheckStatus.FAILED
    assert "carried no schema" in finding.detail


# Budget steps off the event loop.


class _SyncInvocationInAinvokeModel(ConformingFakeModel):
    """Opens the invocation with a plain with in ainvoke, so its budget steps run on the loop."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        with self._invocation(messages) as call:
            await asyncio.sleep(0)
            self._record(messages, kwargs)
            return call.completed(self._reply())


def test_ainvoke_budget_steps_off_loop_passes_a_conforming_model():
    model = ConformingFakeModel()
    finding = _finding("ainvoke_budget_steps_off_loop", _case(model))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert model.cost_budget is None


def test_ainvoke_budget_steps_off_loop_fails_an_invocation_opened_with_with():
    finding = _finding(
        "ainvoke_budget_steps_off_loop", _case(_SyncInvocationInAinvokeModel())
    )
    assert finding.status is CheckStatus.FAILED
    assert "event-loop thread" in finding.detail
    assert "async with" in finding.detail


def test_ainvoke_budget_steps_off_loop_is_not_observed_for_a_case_that_bound_a_budget():
    from fairlib.core.budget import CostBudget

    model = ConformingFakeModel()
    budget = CostBudget()
    model.bind_cost_budget(budget)
    finding = _finding("ainvoke_budget_steps_off_loop", _case(model))
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert model.cost_budget is budget


def test_ainvoke_budget_steps_off_loop_is_not_observed_for_a_model_that_never_reserves():
    finding = _finding("ainvoke_budget_steps_off_loop", _case(_SilentModel()))
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert "model_invocation_event" in finding.detail


# The control-token declaration and its inertness.


class _RawControlTextModel(ConformingFakeModel):
    """Declares its marker but records message text as given, never neutralized."""

    def _neutral_messages(self, messages):
        return list(messages)


def test_the_inert_check_passes_neutralized_text_and_fails_raw_text():
    passing = _finding("control_token_text_inert", _case(ConformingFakeModel()))
    assert passing.status is CheckStatus.PASSED, passing.detail
    raw = _finding("control_token_text_inert", _case(_RawControlTextModel()))
    assert raw.status is CheckStatus.FAILED
    assert "'<|fake_end|>' reached the request verbatim" in raw.detail


class _UndeclaredModel(ConformingFakeModel):
    control_token_texts = AbstractChatModel.control_token_texts


def test_an_undeclared_model_fails_the_declared_check_with_no_request():
    model = _UndeclaredModel()
    finding = _finding("control_token_texts_declared", _case(model))
    assert finding.status is CheckStatus.FAILED
    assert "AbstractChatModel default" in finding.detail
    assert model.requests == []


def test_a_declaration_missing_an_expected_text_fails_the_inert_check():
    model = ConformingFakeModel()
    case = _case(model, expected_control_texts=frozenset({"<|fake_end|>", "<|eot|>"}))
    finding = _finding("control_token_text_inert", case)
    assert finding.status is CheckStatus.FAILED
    assert "misses 1" in finding.detail and "<|eot|>" in finding.detail
    assert model.requests == []


class _DeferringModel(_CountingModel):
    def control_token_texts(self) -> frozenset[str]:
        return AbstractChatModel.control_token_texts(self)


def test_a_deferring_declaration_fails_after_one_request_and_a_cold_ollama_passes():
    pytest.importorskip("httpx")
    from tests.modules.mal.test_ollama_adapter import _ALL_SIGNALS, _show_adapter

    model = _DeferringModel()
    finding = _finding("control_token_texts_declared", _case(model))
    assert finding.status is CheckStatus.FAILED
    assert "raised ConfigurationError after a request" in finding.detail
    assert sum(model.calls.values()) == 1

    adapter, client = _show_adapter(_ALL_SIGNALS)
    cold = ChatModelConformanceCase(model=adapter)
    finding = _finding("control_token_texts_declared", cold)
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert len(client.show_posts()) == 1


@pytest.mark.parametrize(
    "expected", ["<|im_end|>", frozenset({"<|im_end|>", 7}), {"<|im_end|>": 1}, 3]
)
def test_a_case_refuses_expected_control_texts_that_are_not_a_collection_of_str(
    expected: Any,
) -> None:
    """A bare str would be read character by character; it is refused at construction."""
    with pytest.raises(ConfigurationError, match="expected_control_texts"):
        _case(ConformingFakeModel(), expected_control_texts=expected)


@pytest.mark.parametrize(
    "expected",
    [
        ["<|im_end|>", "<|im_start|>"],
        ("<|im_end|>", "<|im_start|>"),
        {"<|im_end|>", "<|im_start|>"},
        frozenset({"<|im_end|>", "<|im_start|>"}),
    ],
)
def test_a_case_reads_expected_control_texts_from_any_collection_of_str(
    expected: Any,
) -> None:
    case = _case(ConformingFakeModel(), expected_control_texts=expected)
    assert case.expected_control_texts == frozenset({"<|im_end|>", "<|im_start|>"})
    assert type(case.expected_control_texts) is frozenset


class _HostileTexts(set):
    """A set whose own iteration raises."""

    def __iter__(self) -> Any:
        raise RuntimeError("no iteration here")


class _LyingTexts(list):
    """A list whose own iteration yields texts it does not hold."""

    def __iter__(self) -> Any:
        return iter(["<|forged|>"])


def test_a_case_reads_expected_control_texts_by_their_base_type_and_refuses_typed() -> (
    None
):
    """A collection's own iteration is never run: a raising one cannot leak a raw error."""
    case = _case(ConformingFakeModel(), expected_control_texts=_HostileTexts({"<|a|>"}))
    assert case.expected_control_texts == frozenset({"<|a|>"})
    case = _case(ConformingFakeModel(), expected_control_texts=_LyingTexts(["<|b|>"]))
    assert case.expected_control_texts == frozenset({"<|b|>"})


def test_the_expected_control_texts_annotation_is_the_stored_frozenset() -> None:
    import typing

    hints = typing.get_type_hints(ChatModelConformanceCase)
    assert hints["expected_control_texts"] == typing.Optional[frozenset[str]]


# Concurrent calls: count, events, budget, and the declared floor.


class _GatedModel(ConformingFakeModel):
    """The conforming fake whose replies wait in the ConcurrencyGate a case installs."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.gate: Any = None

    @contextlib.contextmanager
    def install_gate(self, gate: Any) -> Iterator[None]:
        self.gate = gate
        try:
            yield
        finally:
            self.gate = None

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        gate = self.gate
        if gate is None:
            return super().invoke(messages, **kwargs)
        with gate.hold():
            return super().invoke(messages, **kwargs)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        gate = self.gate
        if gate is None:
            return await super().ainvoke(messages, **kwargs)
        async with gate.ahold():
            return await super().ainvoke(messages, **kwargs)


def _concurrent(model: ConformingFakeModel, **overrides: Any):
    return _finding("concurrent_calls", _case(model, **overrides))


def _is_numbered(messages: List[Message], index: int) -> bool:
    return messages[-1].content == f"concurrent call {index}"


class _DropsOneEventModel(ConformingFakeModel):
    """One of the concurrent ainvoke calls opens no invocation."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if not _is_numbered(messages, 3):
            return await super().ainvoke(messages, **kwargs)
        self._enforce_model_capability()
        await asyncio.sleep(0.06)
        self._record(messages, kwargs)
        return self._reply()


class _DuplicatesOneEventModel(ConformingFakeModel):
    """One of the concurrent ainvoke calls publishes a second event."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if _is_numbered(messages, 3):
            with self._invocation(messages):
                pass
        return await super().ainvoke(messages, **kwargs)


class _LeavesAReservationModel(ConformingFakeModel):
    """One of the concurrent ainvoke calls reserves against the budget and never settles."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        budget = self.cost_budget
        if _is_numbered(messages, 3) and budget is not None:
            budget.reserve_before_call(0.01)
        return await super().ainvoke(messages, **kwargs)


class _BoundedModel(_GatedModel):
    """Lets eight calls in at once on each entry while it declares no bound."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._threads = threading.BoundedSemaphore(8)
        self._tasks: Optional[asyncio.Semaphore] = None

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._threads:
            return super().invoke(messages, **kwargs)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if self._tasks is None:
            self._tasks = asyncio.Semaphore(8)
        async with self._tasks:
            return await super().ainvoke(messages, **kwargs)

    def get_model_capabilities(self) -> ModelCapabilities:
        return replace(
            super().get_model_capabilities(), guaranteed_concurrent_calls=None
        )


class _OneAtATimeModel(_GatedModel):
    """Serves one call at a time on each entry and declares a floor of 1."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._thread_lock = threading.Lock()
        self._task_lock: Optional[asyncio.Lock] = None

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._thread_lock:
            return super().invoke(messages, **kwargs)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if self._task_lock is None:
            self._task_lock = asyncio.Lock()
        # The reply is served at once: sixty-four serial calls stay quick.
        self._enforce_model_capability()
        async with self._task_lock:
            gate = self.gate
            async with self._invocation(messages) as call:
                if gate is None:
                    self._record(messages, kwargs)
                else:
                    async with gate.ahold():
                        self._record(messages, kwargs)
                return call.completed(self._reply())

    def get_model_capabilities(self) -> ModelCapabilities:
        return replace(super().get_model_capabilities(), guaranteed_concurrent_calls=1)


class _ForgedFloorModel(ConformingFakeModel):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _forged_record(guaranteed_concurrent_calls=0)


def test_concurrent_calls_pass_under_a_gate_the_case_installs():
    model = _GatedModel()
    finding = _concurrent(model, concurrency_gate=model.install_gate)
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "64 concurrent calls per entry" in finding.detail
    assert "64 in flight together (guaranteed_concurrent_calls None)" in finding.detail


def test_a_dropped_event_among_concurrent_calls_is_a_finding():
    finding = _concurrent(_DropsOneEventModel())
    assert finding.status is CheckStatus.FAILED
    assert "8 concurrent ainvoke calls emitted 7" in finding.detail


def test_a_duplicate_event_among_concurrent_calls_is_a_finding():
    finding = _concurrent(_DuplicatesOneEventModel())
    assert finding.status is CheckStatus.FAILED
    assert "8 concurrent ainvoke calls emitted 9" in finding.detail


def test_a_reservation_left_by_concurrent_calls_is_a_finding():
    finding = _concurrent(_LeavesAReservationModel())
    assert finding.status is CheckStatus.FAILED
    assert "holds a reservation" in finding.detail


def test_a_bound_below_the_declared_floor_is_a_finding(monkeypatch):
    from fairlib.conformance import chat_models

    # The gate expires quickly; the eight inside never become sixty-four.
    monkeypatch.setattr(chat_models, "_GATE_WAIT_SECONDS", 0.3)
    model = _BoundedModel()
    finding = _concurrent(model, concurrency_gate=model.install_gate)
    assert finding.status is CheckStatus.FAILED
    assert "only 8 of 64 ainvoke calls were in flight together" in finding.detail


def test_a_declared_floor_of_one_is_met_by_one_call_at_a_time():
    model = _OneAtATimeModel()
    finding = _concurrent(model, concurrency_gate=model.install_gate)
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "1 in flight together (guaranteed_concurrent_calls 1)" in finding.detail


def test_concurrent_calls_without_a_gate_pass_with_the_floor_unchecked():
    finding = _concurrent(ConformingFakeModel())
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "8 concurrent calls per entry" in finding.detail
    assert "floor not checked: no concurrency_gate" in finding.detail


def test_a_forged_concurrency_floor_is_a_finding():
    finding = _concurrent(_ForgedFloorModel())
    assert finding.status is CheckStatus.FAILED
    assert finding.detail == "guaranteed_concurrent_calls is not a positive int or None"


class _PartialStreamUsageModel(ConformingFakeModel):
    """Streams the usage read so far on content-less chunks between its text chunks."""

    def _partials(self) -> List[Usage]:
        return [Usage(prompt_tokens=6), Usage(prompt_tokens=6, completion_tokens=1)]

    def _chunks(self) -> List[Message]:
        head, tail = super()._chunks()
        partials = [
            Message(role="assistant", content="", usage=usage)
            for usage in self._partials()
        ]
        return [head, *partials, tail]


class _DoneReasonPartialModel(_PartialStreamUsageModel):
    def _partials(self) -> List[Usage]:
        return [Usage(prompt_tokens=6, done_reason=DoneReason.STOP)]


class _DecreasingPartialModel(_PartialStreamUsageModel):
    def _partials(self) -> List[Usage]:
        return [
            Usage(prompt_tokens=6, completion_tokens=1),
            Usage(prompt_tokens=5, completion_tokens=1),
        ]


class _VanishingCountModel(_PartialStreamUsageModel):
    def _partials(self) -> List[Usage]:
        return [Usage(prompt_tokens=6, completion_tokens=1), Usage(prompt_tokens=6)]


class _PartialAboveFinalModel(_PartialStreamUsageModel):
    def _partials(self) -> List[Usage]:
        return [Usage(prompt_tokens=6, completion_tokens=9)]


def test_streaming_usage_accepts_cumulative_partials_on_content_less_chunks():
    finding = _finding("streaming_usage", _case(_PartialStreamUsageModel()))
    assert finding.status is CheckStatus.PASSED, finding.detail


@pytest.mark.parametrize(
    ("model_class", "fragment"),
    [
        (_DoneReasonPartialModel, "stream yielded a partial Usage that names a"),
        (_DecreasingPartialModel, "prompt_tokens went from 6 to 5"),
        (_VanishingCountModel, "completion_tokens went from 1 to None"),
        (_PartialAboveFinalModel, "completion_tokens 1, below the 9"),
    ],
    ids=["done-reason", "decreasing", "int-then-none", "above-the-final"],
)
def test_streaming_usage_fails_a_partial_that_breaks_the_cumulative_rules(
    model_class, fragment
):
    finding = _finding("streaming_usage", _case(model_class()))
    assert finding.status is CheckStatus.FAILED
    assert fragment in finding.detail


class _BilledStreamModel(ConformingFakeModel):
    """Under billed_stream, astream yields text and the usage so far, then fails typed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.stream_failing = False

    @contextlib.contextmanager
    def billed_stream(self):
        self.stream_failing = True
        try:
            yield _BILLED_USAGE
        finally:
            self.stream_failing = False

    def _stream_usage(self) -> Optional[Usage]:
        return _BILLED_USAGE

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        if not self.stream_failing:
            async for chunk in super().astream(messages, **kwargs):
                yield chunk
            return
        self._enforce_model_capability()
        self._record(messages, kwargs)
        await asyncio.sleep(0)
        yield Message(role="assistant", content="par")
        usage = self._stream_usage()
        if usage is not None:
            yield Message(role="assistant", content="", usage=usage)
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.CONNECTION, "the stream broke", provider="fake"
        )


class _DropsStreamUsageModel(_BilledStreamModel):
    """Fails the stream without yielding the usage the provider reported."""

    def _stream_usage(self) -> Optional[Usage]:
        return None


def _billed_stream_case(model: _BilledStreamModel) -> ChatModelConformanceCase:
    return _case(
        model,
        billed_failure_mode=model.billed,
        billed_stream_failure_mode=model.billed_stream,
    )


def test_the_billed_stream_arm_passes_a_stream_charged_the_usage_it_reported():
    finding = _finding(
        "billed_failure_accounting", _billed_stream_case(_BilledStreamModel())
    )
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "a stream that failed after its usage is charged it once" in finding.detail


def test_the_billed_stream_arm_fails_a_stream_that_drops_its_usage():
    finding = _finding(
        "billed_failure_accounting", _billed_stream_case(_DropsStreamUsageModel())
    )
    assert finding.status is CheckStatus.FAILED
    assert "the stream that failed after its usage was charged 0.0 USD" in (
        finding.detail
    )


def test_the_billed_stream_arm_is_named_in_the_detail_without_its_hook():
    model = ConformingFakeModel()
    finding = _finding(
        "billed_failure_accounting", _case(model, billed_failure_mode=model.billed)
    )
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "stream arm not checked: no billed_stream_failure_mode" in finding.detail
