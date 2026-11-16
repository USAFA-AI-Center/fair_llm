# tests/conformance/test_model_adapter_conformance.py
"""The model adapter suite, its two partners, and the one adapter that fails each row.

The narrow partner is ScriptedAdapter as it stands: it declares the least. The
wide partner declares everything and writes a real payload, so the carriage rows
read a provider's body and not a request's repr. Each broken adapter below breaks
one thing on the wide partner and fails the row it names and no other, except where
_BREAKS_MORE says what else it must break and why.
"""

import asyncio
import base64
import dataclasses
import json
import socket
import threading
import time
from dataclasses import dataclass
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import pytest

import fairlib
from fairlib import (
    AbstractModelAdapter,
    ModelAdapterCase,
    ModelScenario,
    check_conformance,
    probe_live_adapter,
)
from fairlib.conformance import CheckStatus, ConformanceReport, model_adapters
from fairlib.conformance._bounded import CallDeadlineError
from fairlib.conformance.model_adapters import SUITE
from fairlib.conformance.partners import ScriptedAdapter, _Step
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.events import AddedNullsRemovedEvent
from fairlib.core.message import (
    DoneReason,
    MediaBlock,
    Message,
    Role,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
)
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    RenderedPrompt,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    UsageDelta,
)
from fairlib.core.types import ModelCapabilities, ModelDescription

_ROWS = tuple(check.name for check in SUITE.checks)
_CREDENTIAL = "sk-wide-partner-credential"
_CONTROL_TEXTS = frozenset({"<|eot|>", "<|bos|>"})
_STREAM_USAGE = Usage(prompt_tokens=3, completion_tokens=2, done_reason=DoneReason.STOP)

_ROWS_THROUGH_PREPARE = {
    "prepare_is_pure",
    "roles_stated",
    "system_carried",
    "turn_order_carried",
    "tool_turn_carried",
    "image_carried",
    "tools_carried",
    "declared_option_carried",
    "stop_carried",
    "output_budget_carried",
    "schema_carried",
    "no_credential_in_payload",
}

_WIDE_CAPABILITIES = ModelCapabilities(
    streaming=True,
    tool_calling=True,
    max_context_window=100000,
    generation_options=frozenset(
        {
            "frequency_penalty",
            "max_tokens",
            "presence_penalty",
            "response_schema",
            "seed",
            "stop",
            "temperature",
            "top_k",
            "top_p",
        }
    ),
    tool_results=True,
    max_stop_sequences=4,
    guaranteed_concurrent_calls=4,
    input_media=frozenset({"image/png"}),
)


def _turn(message: Message) -> Dict[str, Any]:
    """One turn on the wide partner's wire."""
    turn: Dict[str, Any] = {"role": message.role, "text": message.text}
    for block in message.content:
        if isinstance(block, MediaBlock):
            encoded = base64.b64encode(block.data).decode("ascii")
            turn.setdefault("media", []).append(
                {"type": block.media_type, "data": encoded}
            )
        elif isinstance(block, ToolCallBlock):
            turn.setdefault("calls", []).append(
                {"id": block.id, "name": block.name, "args": dict(block.arguments)}
            )
        elif isinstance(block, ToolResultBlock):
            turn["answers"] = block.tool_call_id
    return turn


class _Wide(AbstractModelAdapter):
    """The wide partner: every declaration made, and a provider's body as its payload.

    Its declarations rest on a read settle makes, as a templated local server's do.
    """

    provider_option_names = frozenset({"wide_mode", "wide_budget"})
    provider_option_aliases = {"wide_budget": "max_tokens"}

    def __init__(
        self,
        scenario: ModelScenario = ModelScenario.REPLY,
        *,
        model_name: str = "wide",
    ) -> None:
        self.scenario = scenario
        self.model_name = model_name
        self.transport = self.wired(scenario)
        self._credential = _CREDENTIAL
        self.has_read = False
        self.read_failures = 1 if scenario is ModelScenario.SETTLE_FAILURE else 0

    def wired(self, scenario: ModelScenario) -> ScriptedAdapter:
        return ScriptedAdapter(scenario)

    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        settings = dict(request.options)
        if "stop" in settings:
            settings["stop"] = list(settings["stop"])
        if "max_tokens" in settings:
            settings["wide_budget"] = settings.pop("max_tokens")
        return {
            "model": self.model_name,
            "stream": stream,
            "capture": request.capture,
            "system": [m.text for m in request.messages if m.role == "system"],
            "turns": [_turn(m) for m in request.messages if m.role != "system"],
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "schema": json.dumps(_plain(tool.input_schema)),
                }
                for tool in request.tools
            ],
            "settings": settings,
            "format": None
            if request.response_schema is None
            else json.dumps(_plain(request.response_schema)),
        }

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        rest: Tuple[Role, ...] = tuple(
            m.role for m in request.messages if m.role != "system"
        )
        system = len(rest) != len(request.messages)
        lead: Tuple[Role, ...] = ("system",) if system else ()
        return PreparedRequest(self.body(request, stream=stream), lead + rest)

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if payload["capture"]:
            yield RenderedPrompt(json.dumps(payload["turns"]))
        async for event in self.transport.generate(payload):
            yield event

    def read_failure(self) -> Exception:
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.CONNECTION, "the read failed", provider="wide"
        )

    async def settle(self) -> None:
        await asyncio.sleep(0)
        if self.has_read:
            return
        if self.read_failures:
            self.read_failures -= 1
            raise self.read_failure()
        self.has_read = True

    def get_model_capabilities(self) -> ModelCapabilities:
        if self.has_read:
            return _WIDE_CAPABILITIES
        return dataclasses.replace(_WIDE_CAPABILITIES, tool_results=None)

    def describe_config(self) -> ModelDescription:
        return ModelDescription("_Wide", self.model_name, "wide", {"timeout": 1.0})

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return (("wide.example", 443),)

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    def control_token_texts(self) -> frozenset[str]:
        if not self.has_read:
            raise ConfigurationError("the wide partner has not made its read")
        return _CONTROL_TEXTS

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        if "$ref" in json.dumps(_plain(schema)):
            return "$ref at properties: this dialect has no recursion"
        return None


def _plain(value: Any) -> Any:
    """A read-only mapping or tuple as JSON can write it."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _wide_case(
    make: Callable[[ModelScenario], Optional[AbstractModelAdapter]] = _Wide,
    **changes: Any,
) -> ModelAdapterCase:
    settings: Dict[str, Any] = {
        "expected_control_texts": _CONTROL_TEXTS,
        "credential": _CREDENTIAL,
        "timeout_seconds": 5.0,
    }
    settings.update(changes)
    return ModelAdapterCase(make=make, **settings)  # pyright: ignore[reportArgumentType]


def _check(case: ModelAdapterCase) -> ConformanceReport:
    return asyncio.run(asyncio.wait_for(check_conformance(case), 120))


def _status(report: ConformanceReport, row: str) -> CheckStatus:
    (finding,) = [f for f in report.findings if f.check == row]
    return finding.status


def _detail(report: ConformanceReport, row: str) -> str:
    (finding,) = [f for f in report.findings if f.check == row]
    return finding.detail


def _failing(report: ConformanceReport) -> FrozenSet[str]:
    return frozenset(f.check for f in report.failures)


# The two partners.


def test_the_narrow_partner_conforms_with_every_row_passed_or_not_applicable() -> None:
    report = _check(ModelAdapterCase(make=ScriptedAdapter))
    assert report.ok, report.render()
    assert report.interface == "AbstractModelAdapter"
    assert report.subject == "ScriptedAdapter"
    assert [f.check for f in report.findings] == list(_ROWS)
    for finding in report.findings:
        assert finding.status in (CheckStatus.PASSED, CheckStatus.NOT_APPLICABLE)


def test_the_wide_partner_conforms_with_every_row_passed() -> None:
    report = _check(_wide_case())
    assert report.ok, report.render()
    assert not [f for f in report.findings if f.status is not CheckStatus.PASSED], (
        report.render()
    )


def test_a_pass_names_what_it_saw() -> None:
    for report in (
        _check(ModelAdapterCase(make=ScriptedAdapter)),
        _check(_wide_case()),
    ):
        for finding in report.findings:
            assert finding.detail, finding.check


def test_the_loop_row_names_its_largest_gap_and_member() -> None:
    detail = _detail(_check(_wide_case()), "cooperates_with_the_loop")
    assert detail.startswith("the loop's largest gap was ")
    assert " ms, during " in detail


class _JsonBytesStream(_Wide):
    """A stream with a thought, a tool call and usage from zero, on a JSON bytes payload."""

    def wired(self, scenario: ModelScenario) -> ScriptedAdapter:
        if scenario is not ModelScenario.STREAM:
            return super().wired(scenario)
        return _EveryCall(
            (
                ThinkingDelta("hmm"),
                UsageDelta(Usage(prompt_tokens=5, completion_tokens=0)),
                TextDelta("one "),
                UsageDelta(Usage(prompt_tokens=5, completion_tokens=1)),
                ToolCallDelta("call-1", "a_tool", "{}"),
                TextDelta("two"),
                UsageDelta(Usage(prompt_tokens=5, completion_tokens=3)),
                ModelFinished(
                    Message.assistant(""),
                    Usage(
                        prompt_tokens=5,
                        completion_tokens=3,
                        done_reason=DoneReason.STOP,
                    ),
                ),
            )
        )

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        prepared = super().prepare(request, stream=stream)
        body = json.dumps(prepared.payload, ensure_ascii=True).encode()
        return PreparedRequest(body, prepared.roles)

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        async for event in super().generate(json.loads(payload)):
            yield event


class _Body:
    """A provider's request object, whose repr shows its content."""

    def __init__(self, fields: Dict[str, Any]) -> None:
        self.fields = fields

    def __repr__(self) -> str:
        return f"_Body({self.fields!r})"


class _ObjectPayload(_Wide):
    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        prepared = super().prepare(request, stream=stream)
        assert isinstance(prepared.payload, dict)
        return PreparedRequest(_Body(prepared.payload), prepared.roles)

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        async for event in super().generate(payload.fields):
            yield event


@pytest.mark.parametrize("make", [_JsonBytesStream, _ObjectPayload])
def test_a_conforming_adapter_of_another_shape_passes_every_row(make: Any) -> None:
    report = _check(_wide_case(make))
    assert report.ok, report.render()
    assert not [f for f in report.findings if f.status is not CheckStatus.PASSED], (
        report.render()
    )


# One broken adapter per row.


class _PlainGenerate(_Wide):
    def generate(self, payload: Any) -> Any:
        return _Wide.generate(self, payload)


class _BlankProvider(_Wide):
    def describe_config(self) -> ModelDescription:
        return ModelDescription("_BlankProvider", "wide", "", {})


@dataclass(frozen=True)
class _ForgedRecord(ModelCapabilities):
    """A record subclass, whose own methods a reader would run."""


class _ForgesItsRecord(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        fields = {
            name: getattr(_WIDE_CAPABILITIES, name)
            for name in _WIDE_CAPABILITIES.__dataclass_fields__
        }
        return _ForgedRecord(**fields)


class _NoReadableSignature(type(AbstractModelAdapter)):
    @property
    def __signature__(cls) -> Any:
        raise ValueError("no signature can be read")


class _SignatureRaises(_Wide, metaclass=_NoReadableSignature):
    pass


class _EstimateShrinks(_Wide):
    def estimate_token_count(self, text: str) -> int:
        return 100000 // (len(text) + 1)


class _KeepsTheDefaultDeclaration(_Wide):
    control_token_texts = AbstractModelAdapter.control_token_texts


class _RefusesThePlainSchema(_Wide):
    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        return "this dialect takes nothing"


class _OptionNamesNotAFrozenset(_Wide):
    provider_option_names = {"wide_mode"}  # type: ignore[assignment]
    provider_option_aliases = {}


class _BlankEgress(_Wide):
    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return (("", 443),)


class _ResolvesInItsEgress(_Wide):
    """Looks up a numeric host, which stays on this machine, where no I/O is allowed."""

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        socket.getaddrinfo("127.0.0.1", 80)
        return super().network_egress()


class _CountsItsCalls(_Wide):
    def __init__(self, scenario: ModelScenario = ModelScenario.REPLY) -> None:
        super().__init__(scenario)
        self.count = 0

    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        self.count += 1
        return {**super().body(request, stream=stream), "call": self.count}


class _ChangesItsPayload(_Wide):
    """Writes into the payload, so a resend of it asks for something else."""

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        payload["sent"] = True
        async for event in super().generate(payload):
            yield event


class _RepliesOnceToAPayload(_Wide):
    """Leaves the payload's repr alone and refuses to send the same one twice."""

    def __init__(self, scenario: ModelScenario = ModelScenario.REPLY) -> None:
        super().__init__(scenario)
        self.sent: List[Any] = []

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if any(payload is earlier for earlier in self.sent):
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.UNKNOWN, "already sent", provider="wide"
            )
        self.sent.append(payload)
        async for event in super().generate(payload):
            yield event


class _SharesOneBody(_Wide):
    """Writes every payload into one dict, so a later prepare changes an earlier payload."""

    def __init__(self, scenario: ModelScenario = ModelScenario.REPLY) -> None:
        super().__init__(scenario)
        self.shared: Dict[str, Any] = {}

    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        self.shared.update(super().body(request, stream=stream))
        return self.shared


class _RolesReversed(_Wide):
    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        prepared = super().prepare(request, stream=stream)
        return PreparedRequest(prepared.payload, tuple(reversed(prepared.roles)))


class _DropsField(_Wide):
    """The wide partner with one body field emptied, as a subclass names it."""

    dropped = ""
    emptied: Any = None

    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        return {**super().body(request, stream=stream), self.dropped: self.emptied}


class _DropsSystem(_DropsField):
    dropped, emptied = "system", []


class _DropsTools(_DropsField):
    dropped, emptied = "tools", []


class _DropsSchema(_DropsField):
    dropped = "format"


class _ReversesTurns(_Wide):
    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        body = super().body(request, stream=stream)
        if not any("calls" in turn for turn in body["turns"]):
            body["turns"] = list(reversed(body["turns"]))
        return body


class _DropsTheToolResult(_Wide):
    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        body = super().body(request, stream=stream)
        body["turns"] = [turn for turn in body["turns"] if turn["role"] != "tool"]
        return body


class _DropsMedia(_Wide):
    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        body = super().body(request, stream=stream)
        for turn in body["turns"]:
            turn.pop("media", None)
        return body


class _DropsSetting(_Wide):
    """The wide partner with one neutral option left off its settings."""

    setting = ""

    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        body = super().body(request, stream=stream)
        body["settings"].pop(self.setting, None)
        return body


class _DropsTemperature(_DropsSetting):
    setting = "temperature"


class _DropsStop(_DropsSetting):
    setting = "stop"


class _DropsTheBudget(_DropsSetting):
    setting = "wide_budget"


class _DropsOneOfTwoStops(_Wide):
    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        body = super().body(request, stream=stream)
        if "stop" in body["settings"]:
            body["settings"]["stop"] = body["settings"]["stop"][:1]
        return body


class _ReversesTwoSystems(_Wide):
    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        body = super().body(request, stream=stream)
        body["system"] = list(reversed(body["system"]))
        return body


class _DefaultReprPayload(_Wide):
    """A payload object with no repr of its own, so each one's repr names its address."""

    class Payload:
        def __init__(self, fields: Dict[str, Any]) -> None:
            self.fields = fields

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        prepared = super().prepare(request, stream=stream)
        assert isinstance(prepared.payload, dict)
        return PreparedRequest(self.Payload(prepared.payload), prepared.roles)

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        async for event in super().generate(payload.fields):
            yield event


class _CredentialInThePayload(_Wide):
    def body(self, request: ModelRequest, *, stream: bool) -> Dict[str, Any]:
        return {**super().body(request, stream=stream), "key": self._credential}


class _CredentialInTheDescription(_Wide):
    def describe_config(self) -> ModelDescription:
        return ModelDescription("_Wide", "wide", "wide", {"key": self._credential})


class _ScriptsOneScenario(_Wide):
    """The wide partner, whose script for one scenario is the subclass's own."""

    scenario_wired = ModelScenario.REPLY

    def script(self) -> ScriptedAdapter:
        raise NotImplementedError

    def wired(self, scenario: ModelScenario) -> ScriptedAdapter:
        if scenario is self.scenario_wired:
            return self.script()
        return ScriptedAdapter(scenario)


_Played = Union[_Step, str]


class _EveryCall(ScriptedAdapter):
    """Plays one step on every call, as ScriptedAdapter does for a scenario.

    A step given as a callable is built afresh for each call.
    """

    def __init__(self, step: Union[_Played, Callable[[], _Played]]) -> None:
        super().__init__([])
        self.step = step

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        step = self.step() if callable(self.step) else self.step
        async for event in ScriptedAdapter([step]).generate(payload):
            yield event


class _EmptyReply(_ScriptsOneScenario):
    def script(self) -> ScriptedAdapter:
        return _EveryCall((ModelFinished(Message.assistant(""), _STREAM_USAGE),))


class _StreamsNoText(_ScriptsOneScenario):
    """Its stream holds a space alone, which a run reads as no answer."""

    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        blank = Message.assistant(" ")
        return _EveryCall((TextDelta(" "), ModelFinished(blank, _STREAM_USAGE)))


class _NoUsageOnTheReply(_ScriptsOneScenario):
    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (TextDelta("hello"), ModelFinished(Message.assistant("hello")))
        )


class _ReplyStatesNoDoneReason(_ScriptsOneScenario):
    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                TextDelta("hello"),
                ModelFinished(
                    Message.assistant("hello"),
                    Usage(prompt_tokens=3, completion_tokens=2),
                ),
            )
        )


class _CutOffReadsAsStop(_ScriptsOneScenario):
    scenario_wired = ModelScenario.CUT_OFF

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (TextDelta("One"), ModelFinished(Message.assistant("One"), _STREAM_USAGE))
        )


class _StreamFinishDiffers(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                TextDelta("one two"),
                ModelFinished(Message.assistant("one two three"), _STREAM_USAGE),
            )
        )


class _StreamWithoutDeltas(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall((ModelFinished(Message.assistant("whole"), _STREAM_USAGE),))


class _StreamEndsWithNoUsage(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall((TextDelta("one"), ModelFinished(Message.assistant("one"))))


class _StreamStatesNoDoneReason(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                TextDelta("one"),
                ModelFinished(
                    Message.assistant("one"),
                    Usage(prompt_tokens=3, completion_tokens=2),
                ),
            )
        )


class _StreamUsageGoesDown(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                UsageDelta(Usage(prompt_tokens=3, completion_tokens=2)),
                TextDelta("one"),
                UsageDelta(Usage(prompt_tokens=3, completion_tokens=1)),
                ModelFinished(Message.assistant("one"), _STREAM_USAGE),
            )
        )


class _StreamUsageRepeats(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                UsageDelta(Usage(prompt_tokens=3, completion_tokens=1)),
                TextDelta("one"),
                UsageDelta(Usage(prompt_tokens=3, completion_tokens=1)),
                ModelFinished(Message.assistant("one"), _STREAM_USAGE),
            )
        )


class _FinishBelowItsLastDelta(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                UsageDelta(Usage(prompt_tokens=30, completion_tokens=20)),
                TextDelta("one"),
                ModelFinished(Message.assistant("one"), _STREAM_USAGE),
            )
        )


class _FinishDropsACount(_ScriptsOneScenario):
    scenario_wired = ModelScenario.STREAM

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                UsageDelta(Usage(prompt_tokens=3, completion_tokens=1)),
                TextDelta("one"),
                ModelFinished(
                    Message.assistant("one"),
                    Usage(prompt_tokens=3, done_reason=DoneReason.STOP),
                ),
            )
        )


class _RendersOutOfPlace(_Wide):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if payload["capture"]:
            yield TextDelta("one ")
            yield RenderedPrompt("the prompt")
        async for event in self.transport.generate(payload):
            yield event


class _RendersWithCaptureOff(_Wide):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        yield RenderedPrompt("the prompt")
        async for event in self.transport.generate(payload):
            yield event


class _RawTransientFailure(_ScriptsOneScenario):
    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(lambda: ConnectionError("the provider is down"))


class _TypedButNotAnAdapterError(_ScriptsOneScenario):
    scenario_wired = ModelScenario.AUTH_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(ConfigurationError("no key"))


def _degraded(kind: DegradedResponse.Kind, **changes: Any) -> DegradedResponse:
    settings: Dict[str, Any] = {"provider": "wide"}
    settings.update(changes)
    return DegradedResponse.for_kind(kind, "it failed", **settings)


class _AuthReadsAsRetryable(_ScriptsOneScenario):
    scenario_wired = ModelScenario.AUTH_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(_degraded(DegradedResponse.Kind.RATE_LIMIT))


class _OverflowReadsAsPlain(_ScriptsOneScenario):
    scenario_wired = ModelScenario.CONTEXT_OVERFLOW

    def script(self) -> ScriptedAdapter:
        return _EveryCall(_degraded(DegradedResponse.Kind.BAD_REQUEST))


class _TransientReadsAsFinal(_ScriptsOneScenario):
    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(lambda: _degraded(DegradedResponse.Kind.UNKNOWN))


class _Untagged(_ScriptsOneScenario):
    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            lambda: _degraded(DegradedResponse.Kind.CONNECTION, provider=None)
        )


class _BackOffBelowZero(_ScriptsOneScenario):
    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            lambda: _degraded(DegradedResponse.Kind.RATE_LIMIT, retry_after=-1.0)
        )


class _PlainAdapterError(_ScriptsOneScenario):
    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(lambda: AdapterError("it failed", provider="wide"))


class _KeepsOneFailure(_ScriptsOneScenario):
    """Holds one failure and raises that instance on every call."""

    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(_degraded(DegradedResponse.Kind.CONNECTION))


class _FailsOnceThenReplies(_ScriptsOneScenario):
    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return ScriptedAdapter([_degraded(DegradedResponse.Kind.CONNECTION), "a reply"])


class _RepliesWhenWiredToFail(_ScriptsOneScenario):
    scenario_wired = ModelScenario.TRANSIENT_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall("a reply")


class _HangsWhenWiredToFail(_Wide):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.scenario is ModelScenario.TRANSIENT_FAILURE:
            await asyncio.Event().wait()
        async for event in super().generate(payload):
            yield event


class _BilledRefusalWithNoUsage(_ScriptsOneScenario):
    scenario_wired = ModelScenario.BILLED_REFUSAL

    def script(self) -> ScriptedAdapter:
        return _EveryCall(_degraded(DegradedResponse.Kind.MALFORMED_RESPONSE))


class _BilledReplyIsAnswered(_ScriptsOneScenario):
    scenario_wired = ModelScenario.BILLED_REFUSAL

    def script(self) -> ScriptedAdapter:
        return _EveryCall("a reply")


class _BilledStreamWithNoUsage(_ScriptsOneScenario):
    scenario_wired = ModelScenario.BILLED_STREAM_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (TextDelta("one"), _degraded(DegradedResponse.Kind.CONNECTION))
        )


class _BilledStreamFailureOfAnEmptyUsage(_ScriptsOneScenario):
    scenario_wired = ModelScenario.BILLED_STREAM_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            (
                TextDelta("one"),
                _degraded(DegradedResponse.Kind.CONNECTION, usage=Usage()),
            )
        )


class _BilledStreamEnds(_ScriptsOneScenario):
    scenario_wired = ModelScenario.BILLED_STREAM_FAILURE

    def script(self) -> ScriptedAdapter:
        return _EveryCall("a reply")


class _HoldsTheLoop(_Wide):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        time.sleep(0.3)
        async for event in super().generate(payload):
            yield event


class _CrossesItsCalls(_Wide):
    """Keeps one call's payload on itself, so a later call's prepare overwrites it."""

    def __init__(self, scenario: ModelScenario = ModelScenario.REPLY) -> None:
        super().__init__(scenario)
        self.held: Any = None

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        prepared = super().prepare(request, stream=stream)
        self.held = prepared.payload
        return prepared

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.scenario is not ModelScenario.REPLY:
            async for event in super().generate(payload):
                yield event
            return
        await asyncio.sleep(0)
        text = json.dumps(self.held["turns"])
        yield TextDelta(text)
        yield ModelFinished(Message.assistant(text), _STREAM_USAGE)


class _OneCallAtATimeTyped(_Wide):
    """Refuses a second call in flight, with a type that is not the provider's failure."""

    def __init__(self, scenario: ModelScenario = ModelScenario.REPLY) -> None:
        super().__init__(scenario)
        self.busy = False

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.busy:
            raise ConfigurationError("this adapter serves one call at a time")
        self.busy = True
        await asyncio.sleep(0)
        self.busy = False
        async for event in super().generate(payload):
            yield event


class _HoldsOneLockAcrossItsStream(_Wide):
    """Declares a floor of four, and runs one call at a time."""

    def __init__(self, scenario: ModelScenario = ModelScenario.REPLY) -> None:
        super().__init__(scenario)
        self.lock = asyncio.Lock()

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        async with self.lock:
            async for event in super().generate(payload):
                yield event


class _SettleGivesAValue(_Wide):
    async def settle(self) -> Any:
        await super().settle()
        return True


class _SettleIsNoCoroutine(_Wide):
    def settle(self) -> Any:
        self.has_read = True


class _SettleHoldsTheLoop(_Wide):
    async def settle(self) -> None:
        time.sleep(0.4)
        await super().settle()


class _SecondSettleFails(_Wide):
    async def settle(self) -> None:
        if self.has_read:
            raise self.read_failure()
        await super().settle()


class _RawBeforeTheRead(_Wide):
    def control_token_texts(self) -> frozenset[str]:
        if not self.has_read:
            raise KeyError("vocabulary")
        return _CONTROL_TEXTS


class _RawSchemaVerdictBeforeTheRead(_Wide):
    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        if not self.has_read:
            raise AttributeError("dialect")
        return super().response_schema_refusal(schema)


class _RefusesAfterItsRead(_Wide):
    def control_token_texts(self) -> frozenset[str]:
        raise ConfigurationError("this adapter never reads its vocabulary")


class _FailingReadIsRaw(_Wide):
    def read_failure(self) -> Exception:
        return ConnectionError("the read failed")


class _FailingReadIsCached(_Wide):
    def __init__(self, scenario: ModelScenario = ModelScenario.REPLY) -> None:
        super().__init__(scenario)
        self.read_failures = 1000 if scenario is ModelScenario.SETTLE_FAILURE else 0


class _FailingReadIsSwallowed(_Wide):
    async def settle(self) -> None:
        self.read_failures = 0
        await super().settle()


class _FailingReadReadsAsDone(_Wide):
    """After its failure it answers, and never read what its declarations rest on."""

    async def settle(self) -> None:
        if self.read_failures:
            self.read_failures -= 1
            raise self.read_failure()
        if self.scenario is not ModelScenario.SETTLE_FAILURE:
            self.has_read = True


class _HangsAs(_Wide):
    """Under HANGS the call hangs, and what follows its cancellation is the subclass's."""

    async def on_cancel(self) -> AsyncIterator[ModelEvent]:
        raise NotImplementedError
        yield

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.scenario is not ModelScenario.HANGS or getattr(self, "hung", False):
            async for event in super().generate(payload):
                yield event
            return
        self.hung = True
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            async for event in self.on_cancel():
                yield event


class _SwallowsTheCancellation(_HangsAs):
    async def on_cancel(self) -> AsyncIterator[ModelEvent]:
        yield ModelFinished(Message.assistant("answered anyway"), _STREAM_USAGE)


class _RaisesOnCancellation(_HangsAs):
    async def on_cancel(self) -> AsyncIterator[ModelEvent]:
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.CONNECTION, "the wire was cut", provider="wide"
        )
        yield


class _BlocksOnCancellation(_HangsAs):
    async def on_cancel(self) -> AsyncIterator[ModelEvent]:
        time.sleep(0.6)
        raise asyncio.CancelledError()
        yield


class _KeepsHangingAfterOneCancellation(_HangsAs):
    async def on_cancel(self) -> AsyncIterator[ModelEvent]:
        await asyncio.Event().wait()
        return
        yield


class _BlocksBeforeItHangs(_HangsAs):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.scenario is ModelScenario.HANGS and not getattr(self, "hung", False):
            time.sleep(0.6)
        async for event in super().generate(payload):
            yield event


class _BrokenAfterTheCancellation(_HangsAs):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.scenario is ModelScenario.HANGS and getattr(self, "hung", False):
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.CONNECTION,
                "the client is closed",
                provider="wide",
            )
        async for event in super().generate(payload):
            yield event

    async def on_cancel(self) -> AsyncIterator[ModelEvent]:
        raise asyncio.CancelledError()
        yield


class _AnswersUnderHangs(_Wide):
    def wired(self, scenario: ModelScenario) -> ScriptedAdapter:
        return ScriptedAdapter(ModelScenario.REPLY)


class _HangsOnEveryCall(_HangsAs):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.scenario is ModelScenario.HANGS:
            self.hung = False
        async for event in super().generate(payload):
            yield event

    async def on_cancel(self) -> AsyncIterator[ModelEvent]:
        raise asyncio.CancelledError()
        yield


# The row each broken adapter fails, and the case that holds it to that.
_BROKEN: Dict[str, Tuple[Callable[..., Any], Dict[str, Any]]] = {
    "declared_surface": (_PlainGenerate, {}),
    "describe": (_BlankProvider, {}),
    "capabilities_record": (_ForgesItsRecord, {}),
    "construction_keywords": (_SignatureRaises, {}),
    "token_estimate": (_EstimateShrinks, {}),
    "control_token_texts_declared": (_KeepsTheDefaultDeclaration, {}),
    "control_token_texts_complete": (
        _Wide,
        {"expected_control_texts": frozenset({"<|eot|>", "<|missing|>"})},
    ),
    "response_schema_verdict": (_RefusesThePlainSchema, {}),
    "provider_options_declared": (_OptionNamesNotAFrozenset, {}),
    "network_egress_declared": (_BlankEgress, {}),
    "declarations_open_no_socket": (_ResolvesInItsEgress, {}),
    "settle_answers_at_once_after_it_reads": (_SettleGivesAValue, {}),
    "declarations_around_settle": (_RawBeforeTheRead, {}),
    "settle_failure_reads_again": (_FailingReadIsRaw, {}),
    "prepare_is_pure": (_CountsItsCalls, {}),
    "roles_stated": (_RolesReversed, {}),
    "system_carried": (_DropsSystem, {}),
    "turn_order_carried": (_ReversesTurns, {}),
    "tool_turn_carried": (_DropsTheToolResult, {}),
    "image_carried": (_DropsMedia, {}),
    "tools_carried": (_DropsTools, {}),
    "declared_option_carried": (_DropsTemperature, {}),
    "stop_carried": (_DropsStop, {}),
    "output_budget_carried": (_DropsTheBudget, {}),
    "schema_carried": (_DropsSchema, {}),
    "no_credential_in_payload": (_CredentialInThePayload, {}),
    "reply_is_an_assistant_message": (_EmptyReply, {}),
    "usage_on_the_reply": (_NoUsageOnTheReply, {}),
    "generate_leaves_its_payload": (_ChangesItsPayload, {}),
    "cut_off_maps_to_length": (_CutOffReadsAsStop, {}),
    "stream_joins_to_the_reply": (_StreamFinishDiffers, {}),
    "usage_on_the_last_chunk": (_StreamEndsWithNoUsage, {}),
    "partial_usage_cumulative": (_StreamUsageGoesDown, {}),
    "rendered_prompt_only_under_capture": (_RendersOutOfPlace, {}),
    "failure_is_an_adapter_error": (_RawTransientFailure, {}),
    "failure_classified": (_AuthReadsAsRetryable, {}),
    "failure_is_a_new_instance": (_KeepsOneFailure, {}),
    "billed_refusal_carries_usage": (_BilledRefusalWithNoUsage, {}),
    "billed_stream_failure_carries_usage": (_BilledStreamWithNoUsage, {}),
    "cancelled_generate_stops": (_SwallowsTheCancellation, {}),
    "cooperates_with_the_loop": (_HoldsTheLoop, {}),
    "serves_concurrent_calls": (_CrossesItsCalls, {}),
    "concurrency_floor_honest": (_HoldsOneLockAcrossItsStream, {}),
    "runs_with_partners": (_StreamsNoText, {}),
}

# A row whose member ChatModel's own gate also reads breaks every row through
# ChatModel; here the suite says which row states the defect.
_ROWS_THROUGH_CHAT_MODEL = {
    "reply_is_an_assistant_message",
    "usage_on_the_reply",
    "cut_off_maps_to_length",
    "usage_on_the_last_chunk",
    "cooperates_with_the_loop",
    "serves_concurrent_calls",
    "runs_with_partners",
}
_BREAKS_MORE: Dict[str, FrozenSet[str]] = {
    "describe": frozenset({"runs_with_partners"}),
    "reply_is_an_assistant_message": frozenset({"runs_with_partners"}),
    "control_token_texts_declared": frozenset(
        _ROWS_THROUGH_CHAT_MODEL
        | {
            "control_token_texts_complete",
            "declarations_around_settle",
            "settle_failure_reads_again",
        }
    ),
}


def test_every_row_has_its_broken_adapter() -> None:
    assert set(_BROKEN) == set(_ROWS)


@pytest.mark.parametrize("row", _ROWS)
def test_a_broken_adapter_fails_the_row_it_names_and_no_other(row: str) -> None:
    make, changes = _BROKEN[row]
    report = _check(_wide_case(make, **changes))
    wanted = frozenset({row}) | _BREAKS_MORE.get(row, frozenset())
    assert _failing(report) == wanted, report.render()


@pytest.mark.parametrize(
    ("row", "make"),
    [
        ("prepare_is_pure", _SharesOneBody),
        ("generate_leaves_its_payload", _RepliesOnceToAPayload),
        ("stream_joins_to_the_reply", _StreamWithoutDeltas),
        ("partial_usage_cumulative", _StreamUsageRepeats),
        ("partial_usage_cumulative", _FinishBelowItsLastDelta),
        ("partial_usage_cumulative", _FinishDropsACount),
        ("failure_is_an_adapter_error", _TypedButNotAnAdapterError),
        ("failure_classified", _OverflowReadsAsPlain),
        ("failure_classified", _TransientReadsAsFinal),
        ("failure_classified", _Untagged),
        ("failure_classified", _BackOffBelowZero),
        ("failure_classified", _PlainAdapterError),
        ("billed_refusal_carries_usage", _BilledReplyIsAnswered),
        ("billed_stream_failure_carries_usage", _BilledStreamEnds),
        ("cancelled_generate_stops", _RaisesOnCancellation),
        ("cancelled_generate_stops", _BrokenAfterTheCancellation),
        ("cancelled_generate_stops", _AnswersUnderHangs),
        ("serves_concurrent_calls", _OneCallAtATimeTyped),
        ("no_credential_in_payload", _CredentialInTheDescription),
        ("settle_answers_at_once_after_it_reads", _SettleIsNoCoroutine),
        ("settle_answers_at_once_after_it_reads", _SettleHoldsTheLoop),
        ("settle_answers_at_once_after_it_reads", _SecondSettleFails),
        ("declarations_around_settle", _RawSchemaVerdictBeforeTheRead),
        ("declarations_around_settle", _RefusesAfterItsRead),
        ("settle_failure_reads_again", _FailingReadIsCached),
        ("settle_failure_reads_again", _FailingReadIsSwallowed),
        ("settle_failure_reads_again", _FailingReadReadsAsDone),
    ],
    ids=lambda value: value if isinstance(value, str) else value.__name__,
)
def test_another_way_to_break_a_row_fails_it(row: str, make: Any) -> None:
    report = _check(_wide_case(make))
    assert row in _failing(report), report.render()


@pytest.mark.parametrize(
    ("row", "make", "said"),
    [
        ("stop_carried", _DropsOneOfTwoStops, "2 stop sequence(s) do not all reach"),
        ("system_carried", _ReversesTwoSystems, "does not arrive in order"),
        (
            "billed_stream_failure_carries_usage",
            _BilledStreamFailureOfAnEmptyUsage,
            "neither the failure nor a UsageDelta",
        ),
        ("usage_on_the_reply", _ReplyStatesNoDoneReason, "states no done reason"),
        ("usage_on_the_last_chunk", _StreamStatesNoDoneReason, "states no done reason"),
        ("partial_usage_cumulative", _FinishDropsACount, "falls from the last"),
        ("failure_is_a_new_instance", _KeepsOneFailure, "raised one object"),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else None,
)
def test_an_arm_of_a_row_fails_that_row_and_no_other(
    row: str, make: Any, said: str
) -> None:
    report = _check(_wide_case(make))
    assert _failing(report) == {row}, report.render()
    assert said in _detail(report, row)


def test_a_payload_with_a_default_repr_fails_purity_and_names_the_duty() -> None:
    report = _check(_wide_case(_DefaultReprPayload))
    assert _status(report, "prepare_is_pure") is CheckStatus.FAILED
    assert "the same request gave two payloads" in _detail(report, "prepare_is_pure")
    assert "the payload's repr" in _detail(report, "prepare_is_pure")


@pytest.mark.parametrize(
    "row",
    [
        "system_carried",
        "turn_order_carried",
        "tool_turn_carried",
        "image_carried",
        "tools_carried",
        "declared_option_carried",
        "stop_carried",
        "output_budget_carried",
        "schema_carried",
    ],
)
def test_a_carriage_row_that_finds_nothing_names_the_duty(row: str) -> None:
    report = _check(_wide_case(_DefaultReprPayload))
    assert _status(report, row) is CheckStatus.FAILED
    assert "the payload's repr" in _detail(report, row)


class _OneCallFailsFromTheSdk(_Wide):
    """One concurrent call fails as a real adapter does: classified, from the raw error."""

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if "fairlib-conformance-call-3" in json.dumps(payload["turns"]):
            try:
                raise ConnectionError("the provider is down")
            except ConnectionError as exc:
                raise DegradedResponse.classify(exc, provider="wide") from exc
        async for event in super().generate(payload):
            yield event


def test_a_classified_failure_from_a_raw_cause_passes_the_concurrent_row() -> None:
    report = _check(_wide_case(_OneCallFailsFromTheSdk))
    assert _status(report, "serves_concurrent_calls") is CheckStatus.PASSED
    assert "7 replied, 1 failed typed" in _detail(report, "serves_concurrent_calls")


def test_the_minimal_partner_raises_a_new_instance_for_each_failure() -> None:
    report = _check(ModelAdapterCase(make=ScriptedAdapter))
    assert report.ok, report.render()
    assert _status(report, "failure_is_a_new_instance") is CheckStatus.PASSED
    assert "two DegradedResponse" in _detail(report, "failure_is_a_new_instance")


@pytest.mark.parametrize(
    "make",
    [_FailsOnceThenReplies, _RepliesWhenWiredToFail, _HangsWhenWiredToFail],
    ids=lambda make: make.__name__,
)
def test_two_calls_that_do_not_both_fail_leave_the_new_instance_row_not_observed(
    make: Any,
) -> None:
    """A reply or a blown bound is no failure, and two timeouts are no pass."""
    report = _check(_wide_case(make, timeout_seconds=0.5))
    assert _status(report, "failure_is_a_new_instance") is CheckStatus.NOT_OBSERVED
    assert "TRANSIENT_FAILURE" in _detail(report, "failure_is_a_new_instance")


class _RepeatsItsLabel(_Wide):
    """Each concurrent call's reply is the label its own request asked it to repeat."""

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        label = payload["turns"][-1]["text"].rpartition(" ")[2]
        if not label.startswith("fairlib-conformance-call-"):
            async for event in super().generate(payload):
                yield event
            return
        yield TextDelta(label)
        yield ModelFinished(Message.assistant(label), _STREAM_USAGE)


def test_the_concurrent_row_says_how_many_replies_named_their_own_label() -> None:
    echoed = _detail(_check(_wide_case(_RepeatsItsLabel)), "serves_concurrent_calls")
    assert "8 named their own label" in echoed
    silent = _detail(_check(_wide_case()), "serves_concurrent_calls")
    assert "0 named their own label" in silent


class _PublishesBeforeItsPrompt(_Wide):
    """An event for ChatModel to publish comes before the prompt, and before the finish."""

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        yield AddedNullsRemovedEvent(provider="scripted", paths=("/note",))
        if payload["capture"]:
            yield RenderedPrompt("the prompt")
        async for event in self.transport.generate(payload):
            yield event


class _PublishesAfterItsFinish(_Wide):
    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        async for event in self.transport.generate(payload):
            yield event
        yield AddedNullsRemovedEvent(provider="scripted", paths=("/note",))


def test_an_event_to_publish_is_no_first_event() -> None:
    report = _check(_wide_case(_PublishesBeforeItsPrompt))
    assert "rendered_prompt_only_under_capture" not in _failing(report), report.render()
    assert report.ok, report.render()


def test_an_event_to_publish_after_the_finish_fails_the_stream_row() -> None:
    report = _check(_wide_case(_PublishesAfterItsFinish))
    assert "stream_joins_to_the_reply" in _failing(report), report.render()


def test_a_prompt_rendered_with_capture_off_fails_the_capture_row() -> None:
    """ChatModel refuses it too, so the rows through ChatModel fail with it."""
    report = _check(_wide_case(_RendersWithCaptureOff))
    assert "rendered_prompt_only_under_capture" in _failing(report), report.render()
    assert not _failing(report) & _ROWS_THROUGH_PREPARE


def test_a_declaration_the_gate_refuses_fails_no_prepare_row() -> None:
    report = _check(_wide_case(_KeepsTheDefaultDeclaration))
    assert not _failing(report) & _ROWS_THROUGH_PREPARE


def test_a_raw_connection_error_fails_the_adapter_error_row() -> None:
    report = _check(_wide_case(_RawTransientFailure))
    detail = _detail(report, "failure_is_an_adapter_error")
    assert _status(report, "failure_is_an_adapter_error") is CheckStatus.FAILED
    assert "ConnectionError" in detail
    assert _status(report, "failure_classified") is CheckStatus.NOT_OBSERVED


def test_a_raw_failure_through_chat_model_would_read_as_typed() -> None:
    """Why the failure rows iterate generate: ChatModel types a raw exception itself."""
    adapter = _RawTransientFailure(ModelScenario.TRANSIENT_FAILURE)
    with pytest.raises(DegradedResponse):
        asyncio.run(ChatModel(adapter).ainvoke([Message.user("hello")]))


# Not observed, not applicable, and what a case states.

_SCENARIO_ROWS: Dict[ModelScenario, Tuple[str, ...]] = {
    ModelScenario.STREAM: (
        "stream_joins_to_the_reply",
        "usage_on_the_last_chunk",
        "partial_usage_cumulative",
    ),
    ModelScenario.TRANSIENT_FAILURE: (
        "failure_is_an_adapter_error",
        "failure_classified",
        "failure_is_a_new_instance",
    ),
    ModelScenario.AUTH_FAILURE: ("failure_is_an_adapter_error", "failure_classified"),
    ModelScenario.CONTEXT_OVERFLOW: (
        "failure_is_an_adapter_error",
        "failure_classified",
    ),
    ModelScenario.BILLED_REFUSAL: ("billed_refusal_carries_usage",),
    ModelScenario.BILLED_STREAM_FAILURE: ("billed_stream_failure_carries_usage",),
    ModelScenario.CUT_OFF: ("cut_off_maps_to_length",),
    ModelScenario.GATED: ("concurrency_floor_honest",),
    ModelScenario.SETTLE_FAILURE: ("settle_failure_reads_again",),
    ModelScenario.HANGS: ("cancelled_generate_stops",),
}


def _but(scenario: ModelScenario) -> Callable[[ModelScenario], Optional[_Wide]]:
    def make(asked: ModelScenario) -> Optional[_Wide]:
        return None if asked is scenario else _Wide(asked)

    return make


@pytest.mark.parametrize("scenario", list(_SCENARIO_ROWS), ids=lambda s: s.name)
def test_none_from_make_reads_as_not_observed_and_stops_ok(
    scenario: ModelScenario,
) -> None:
    report = _check(_wide_case(_but(scenario)))
    assert not report.failures, report.render()
    assert not report.ok
    for row in _SCENARIO_ROWS[scenario]:
        assert _status(report, row) is CheckStatus.NOT_OBSERVED, report.render()
        assert scenario.name in _detail(report, row)


@pytest.mark.parametrize(
    "scenario",
    [
        ModelScenario.BILLED_REFUSAL,
        ModelScenario.BILLED_STREAM_FAILURE,
        ModelScenario.CUT_OFF,
        ModelScenario.GATED,
        ModelScenario.SETTLE_FAILURE,
        ModelScenario.HANGS,
    ],
    ids=lambda s: s.name,
)
def test_cannot_happen_reads_as_not_applicable_and_says_the_case_stated_so(
    scenario: ModelScenario,
) -> None:
    report = _check(_wide_case(_but(scenario), cannot_happen=frozenset({scenario})))
    assert report.ok, report.render()
    for row in _SCENARIO_ROWS[scenario]:
        assert _status(report, row) is CheckStatus.NOT_APPLICABLE, report.render()
        assert "the case states" in _detail(report, row)


def test_a_failure_the_provider_has_not_is_named_on_the_rows_that_still_run() -> None:
    gone = ModelScenario.AUTH_FAILURE
    report = _check(_wide_case(_but(gone), cannot_happen=frozenset({gone})))
    assert report.ok, report.render()
    for row in ("failure_is_an_adapter_error", "failure_classified"):
        assert _status(report, row) is CheckStatus.PASSED
        assert "AUTH_FAILURE" in _detail(report, row)


@pytest.mark.parametrize(
    "make",
    [_BlocksOnCancellation, _KeepsHangingAfterOneCancellation, _BlocksBeforeItHangs],
    ids=lambda make: make.__name__,
)
def test_an_adapter_that_blocks_fails_the_cancelled_row_within_its_bound(
    make: Any,
) -> None:
    report = _check(ModelAdapterCase(make=make, timeout_seconds=0.3))
    assert _status(report, "cancelled_generate_stops") is CheckStatus.FAILED
    assert "did not stop" in _detail(report, "cancelled_generate_stops")


def test_the_cancelled_row_says_what_ended_the_call() -> None:
    answered = _check(_wide_case(_SwallowsTheCancellation))
    assert "answered" in _detail(answered, "cancelled_generate_stops")
    raised = _check(_wide_case(_RaisesOnCancellation))
    assert "raised DegradedResponse" in _detail(raised, "cancelled_generate_stops")
    broken = _check(_wide_case(_BrokenAfterTheCancellation))
    assert "the next call raised" in _detail(broken, "cancelled_generate_stops")
    wired_wrong = _check(_wide_case(_AnswersUnderHangs))
    assert "with no cancellation" in _detail(wired_wrong, "cancelled_generate_stops")


def test_a_pass_of_the_cancelled_row_names_the_time_and_the_next_call() -> None:
    report = _check(_wide_case())
    detail = _detail(report, "cancelled_generate_stops")
    assert "stopped in" in detail
    assert "the next call answered" in detail


def test_a_next_call_that_does_not_answer_fails_the_cancelled_row() -> None:
    """HANGS answers a later call, so an adapter that leaks its lock cannot go green."""
    report = _check(_wide_case(_HangsOnEveryCall, timeout_seconds=0.5))
    assert _status(report, "cancelled_generate_stops") is CheckStatus.FAILED, (
        report.render()
    )
    assert "the next call did not answer" in _detail(report, "cancelled_generate_stops")


def test_the_scripted_partner_hangs_its_first_call_and_answers_the_next() -> None:
    adapter = ScriptedAdapter(ModelScenario.HANGS)

    async def run() -> List[object]:
        request = ModelRequest((Message.user("hello"),))
        payload = adapter.prepare(request, stream=False).payload

        async def drain() -> List[object]:
            return [event async for event in adapter.generate(payload)]

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(drain(), 0.05)
        return await asyncio.wait_for(drain(), 5)

    events = asyncio.run(asyncio.wait_for(run(), 10))
    assert isinstance(events[-1], ModelFinished)


def test_an_adapter_that_leaves_the_default_settle_has_nothing_to_read() -> None:
    report = _check(ModelAdapterCase(make=ScriptedAdapter))
    assert _status(report, "settle_failure_reads_again") is CheckStatus.NOT_APPLICABLE
    assert "leaves the default" in _detail(report, "settle_failure_reads_again")
    assert (
        _status(report, "settle_answers_at_once_after_it_reads") is CheckStatus.PASSED
    )
    assert _status(report, "declarations_around_settle") is CheckStatus.PASSED


def test_the_default_settle_needs_no_scenario_wired_for_its_failure() -> None:
    def make(scenario: ModelScenario) -> Optional[ScriptedAdapter]:
        if scenario is ModelScenario.SETTLE_FAILURE:
            return None
        return ScriptedAdapter(scenario)

    report = _check(ModelAdapterCase(make=make))  # pyright: ignore[reportArgumentType]
    assert report.ok, report.render()
    assert _status(report, "settle_failure_reads_again") is CheckStatus.NOT_APPLICABLE


def test_a_pass_of_the_settle_rows_names_what_it_saw() -> None:
    report = _check(_wide_case())
    assert " ms, during settle" in _detail(
        report, "settle_answers_at_once_after_it_reads"
    )
    assert "control_token_texts refused" in _detail(
        report, "declarations_around_settle"
    )
    failure = _detail(report, "settle_failure_reads_again")
    assert "DegradedResponse" in failure
    assert "the next read answered" in failure


def test_a_case_whose_tool_results_wait_on_the_read_is_still_observed() -> None:
    report = _check(_wide_case())
    assert _status(report, "tool_turn_carried") is CheckStatus.PASSED


def test_no_failure_scenario_at_all_is_not_applicable() -> None:
    gone = frozenset(
        {
            ModelScenario.TRANSIENT_FAILURE,
            ModelScenario.AUTH_FAILURE,
            ModelScenario.CONTEXT_OVERFLOW,
        }
    )
    report = _check(_wide_case(cannot_happen=gone))
    assert report.ok, report.render()
    for row in (
        "failure_is_an_adapter_error",
        "failure_classified",
        "failure_is_a_new_instance",
    ):
        assert _status(report, row) is CheckStatus.NOT_APPLICABLE


def test_a_case_with_no_reply_at_all_fails_every_row_with_the_reason() -> None:
    """Every row reads the adapter make gives for REPLY, so with none no row can run."""
    report = _check(ModelAdapterCase(make=lambda scenario: None))  # pyright: ignore[reportArgumentType]
    assert not report.ok
    assert _failing(report) == frozenset(_ROWS)
    assert "NoneType" in _detail(report, "describe")


def test_something_that_is_no_adapter_from_make_fails_the_row() -> None:
    def make(scenario: ModelScenario) -> Any:
        if scenario is ModelScenario.CUT_OFF:
            return "not an adapter"
        return _Wide(scenario)

    report = _check(_wide_case(make))
    assert _failing(report) == frozenset({"cut_off_maps_to_length"}), report.render()
    assert "str" in _detail(report, "cut_off_maps_to_length")


def test_make_may_be_async() -> None:
    async def make(scenario: ModelScenario) -> AbstractModelAdapter:
        return ScriptedAdapter(scenario)

    assert _check(ModelAdapterCase(make=make)).ok


def test_one_adapter_for_every_check_is_refused() -> None:
    only = ScriptedAdapter(ModelScenario.REPLY)
    report = _check(ModelAdapterCase(make=lambda scenario: only))
    assert _failing(report) == frozenset(_ROWS)
    assert "same object twice" in _detail(report, "describe")


@pytest.mark.parametrize("scenario", [ModelScenario.REPLY, ModelScenario.STREAM])
def test_a_case_cannot_state_a_reply_or_a_stream_cannot_happen(
    scenario: ModelScenario,
) -> None:
    with pytest.raises(ConfigurationError, match=scenario.name):
        ModelAdapterCase(make=ScriptedAdapter, cannot_happen=frozenset({scenario}))


@pytest.mark.parametrize(
    "changes",
    [
        {"cannot_happen": {ModelScenario.GATED}},
        {"cannot_happen": frozenset({"GATED"})},
        {"expected_control_texts": {"<|eot|>"}},
        {"expected_control_texts": frozenset({1})},
        {"credential": 1},
        {"credential": ""},
        {"media_samples": [("image/png", b"x")]},
        {"media_samples": {"image/png": "not bytes"}},
    ],
    ids=str,
)
def test_a_case_refuses_a_field_of_the_wrong_shape(changes: Dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError):
        ModelAdapterCase(make=ScriptedAdapter, **changes)


def test_the_case_keeps_its_runner_checks() -> None:
    with pytest.raises(ConfigurationError):
        ModelAdapterCase(make=ScriptedAdapter, timeout_seconds=0)


# What the declarations decide on the partners.


def test_the_narrow_partner_reads_not_applicable_on_what_it_does_not_declare() -> None:
    report = _check(ModelAdapterCase(make=ScriptedAdapter))
    for row in (
        "construction_keywords",
        "control_token_texts_complete",
        "tool_turn_carried",
        "image_carried",
        "tools_carried",
        "declared_option_carried",
        "stop_carried",
        "output_budget_carried",
        "schema_carried",
        "no_credential_in_payload",
        "concurrency_floor_honest",
    ):
        assert _status(report, row) is CheckStatus.NOT_APPLICABLE, report.render()


def test_a_class_the_manager_cannot_load_is_not_applicable_and_says_why() -> None:
    report = _check(ModelAdapterCase(make=ScriptedAdapter))
    assert "ModelManager" in _detail(report, "construction_keywords")


def test_a_class_taking_the_manager_keywords_passes() -> None:
    report = _check(_wide_case())
    assert _status(report, "construction_keywords") is CheckStatus.PASSED


def test_a_declaration_with_no_expected_texts_is_not_observed() -> None:
    report = _check(_wide_case(expected_control_texts=None))
    assert _status(report, "control_token_texts_complete") is CheckStatus.NOT_OBSERVED


def test_stating_no_texts_against_a_declaration_of_some_fails() -> None:
    report = _check(_wide_case(expected_control_texts=frozenset()))
    assert _status(report, "control_token_texts_complete") is CheckStatus.FAILED
    assert "states it has none" in _detail(report, "control_token_texts_complete")


def test_stating_no_texts_against_an_empty_declaration_passes() -> None:
    report = _check(
        ModelAdapterCase(make=ScriptedAdapter, expected_control_texts=frozenset())
    )
    assert _status(report, "control_token_texts_complete") is CheckStatus.PASSED


def test_an_empty_declaration_against_expected_texts_fails() -> None:
    report = _check(
        ModelAdapterCase(
            make=ScriptedAdapter, expected_control_texts=frozenset({"<|eot|>"})
        )
    )
    assert _status(report, "control_token_texts_complete") is CheckStatus.FAILED


class _DeclaresAudio(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _with(input_media=frozenset({"image/png", "audio/wav"}))


class _NamesNoMedia(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _with(input_media=frozenset())


class _ToolResultsNotStated(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _with(tool_results=None)


def _with(**changes: Any) -> ModelCapabilities:
    fields = {
        name: getattr(_WIDE_CAPABILITIES, name)
        for name in _WIDE_CAPABILITIES.__dataclass_fields__
    }
    fields.update(changes)
    return ModelCapabilities(**fields)


def test_a_declared_media_type_with_no_sample_is_not_observed() -> None:
    report = _check(_wide_case(_DeclaresAudio))
    assert _status(report, "image_carried") is CheckStatus.NOT_OBSERVED
    assert "audio/wav" in _detail(report, "image_carried")


def test_a_sample_the_case_gives_is_sent() -> None:
    report = _check(
        _wide_case(_DeclaresAudio, media_samples={"audio/wav": b"RIFF-sample"})
    )
    assert _status(report, "image_carried") is CheckStatus.PASSED


def test_a_record_naming_no_media_has_none_to_carry() -> None:
    report = _check(_wide_case(_NamesNoMedia))
    assert _status(report, "image_carried") is CheckStatus.NOT_APPLICABLE


def test_tool_results_not_yet_stated_is_not_observed() -> None:
    report = _check(_wide_case(_ToolResultsNotStated))
    assert _status(report, "tool_turn_carried") is CheckStatus.NOT_OBSERVED


class _OneStopSequence(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _with(max_stop_sequences=1)


class _HugeFloor(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _with(guaranteed_concurrent_calls=1000)


class _HugeStopLimit(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _with(max_stop_sequences=100000)


def test_stop_sends_one_sequence_to_a_model_that_takes_one() -> None:
    report = _check(_wide_case(_OneStopSequence))
    assert _status(report, "stop_carried") is CheckStatus.PASSED
    assert "1 stop" in _detail(report, "stop_carried")


def test_a_large_stop_limit_is_no_obstacle() -> None:
    report = _check(_wide_case(_HugeStopLimit))
    assert _status(report, "stop_carried") is CheckStatus.PASSED
    assert "2 stop" in _detail(report, "stop_carried")


def test_a_huge_floor_is_proven_at_a_bounded_count() -> None:
    report = _check(_wide_case(_HugeFloor))
    assert _status(report, "concurrency_floor_honest") is CheckStatus.PASSED
    assert "together: 64, of 1000" in _detail(report, "concurrency_floor_honest")


def test_a_floor_not_reached_states_the_peak_the_target_and_the_declaration() -> None:
    report = _check(_wide_case(_HoldsOneLockAcrossItsStream))
    assert _status(report, "concurrency_floor_honest") is CheckStatus.FAILED
    assert "calls in flight together: 1, of 4 wanted and 4 declared" in _detail(
        report, "concurrency_floor_honest"
    )


class _CannotStateItsEgress(_Wide):
    def network_egress(self) -> Sequence[Tuple[str, int]]:
        raise ConfigurationError("the target is read from the environment at call time")


class _EgressRaisesRaw(_Wide):
    def network_egress(self) -> Sequence[Tuple[str, int]]:
        raise OSError("the resolver is gone")


def test_a_typed_refusal_to_state_egress_passes_and_says_so() -> None:
    report = _check(_wide_case(_CannotStateItsEgress))
    assert _status(report, "network_egress_declared") is CheckStatus.PASSED
    assert "ConfigurationError" in _detail(report, "network_egress_declared")


def test_a_raw_failure_to_state_egress_fails() -> None:
    report = _check(_wide_case(_EgressRaisesRaw))
    assert _status(report, "network_egress_declared") is CheckStatus.FAILED


class _ReasonNamesAValue(_Wide):
    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        if "default" in json.dumps(_plain(schema)):
            return f"this dialect refuses {json.dumps(_plain(schema))}"
        return None


class _RefusalIsNotText(_Wide):
    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Any:
        return 7


class _DeclaresNoSchemaAndTakesOne(_Wide):
    def get_model_capabilities(self) -> ModelCapabilities:
        return _with(generation_options=frozenset({"max_tokens"}))

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        return None


@pytest.mark.parametrize(
    "make", [_ReasonNamesAValue, _RefusalIsNotText, _DeclaresNoSchemaAndTakesOne]
)
def test_a_wrong_schema_verdict_fails_its_row(make: Any) -> None:
    report = _check(_wide_case(make))
    assert _status(report, "response_schema_verdict") is CheckStatus.FAILED


class _AliasToNothing(_Wide):
    provider_option_aliases = {"wide_budget": "nothing_neutral"}


class _SynonymNotDeclared(_Wide):
    provider_option_aliases = {"wide_other": "max_tokens"}


class _TransportNameDeclared(_Wide):
    provider_option_names = frozenset({"wide_mode", "wide_budget", "timeout"})


@pytest.mark.parametrize(
    "make", [_AliasToNothing, _SynonymNotDeclared, _TransportNameDeclared]
)
def test_a_wrong_option_declaration_fails_its_row(make: Any) -> None:
    report = _check(_wide_case(make))
    assert _status(report, "provider_options_declared") is CheckStatus.FAILED


class _TextOfOneCharacter(_Wide):
    def control_token_texts(self) -> frozenset[str]:
        return frozenset({"x"})


def test_a_control_text_of_the_wrong_shape_fails_the_declared_row() -> None:
    report = _check(_wide_case(_TextOfOneCharacter, expected_control_texts=None))
    assert _status(report, "control_token_texts_declared") is CheckStatus.FAILED


# What the rows read through ChatModel and what they read past it.


def test_a_cut_off_call_asks_for_one_token_when_the_model_declares_max_tokens() -> None:
    seen: List[Any] = []

    class _Notes(_Wide):
        def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
            if self.scenario is ModelScenario.CUT_OFF:
                seen.append(request.options.get("max_tokens"))
            return super().prepare(request, stream=stream)

    report = _check(_wide_case(_Notes))
    assert report.ok, report.render()
    assert seen == [1]


def test_a_stuck_generate_is_a_finding_and_not_a_hang() -> None:
    class _Stuck(_ScriptsOneScenario):
        scenario_wired = ModelScenario.CUT_OFF

        def script(self) -> ScriptedAdapter:
            return _EveryCall("never read")

        async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
            if self.scenario is ModelScenario.CUT_OFF:
                await asyncio.Event().wait()
            async for event in super().generate(payload):
                yield event

    report = _check(_wide_case(_Stuck, timeout_seconds=0.5))
    assert _status(report, "cut_off_maps_to_length") is CheckStatus.FAILED


class _HangsInCleanup(_Wide):
    """Takes the bound's one cancel in its scenario, and its cleanup then never ends."""

    hangs_on = ModelScenario.BILLED_REFUSAL

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        if self.scenario is not self.hangs_on:
            async for event in super().generate(payload):
                yield event
            return
        try:
            await asyncio.Event().wait()
            yield TextDelta("never")
        finally:
            await asyncio.Event().wait()


class _HangsInCleanupOnACutReply(_HangsInCleanup):
    hangs_on = ModelScenario.CUT_OFF


class _HangsWhenClosed(_Wide):
    """Waits at its first yield, and its close never ends."""

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        try:
            yield TextDelta("one")
        finally:
            await asyncio.Event().wait()


def test_a_generator_that_hangs_in_cleanup_is_a_finding_and_not_a_hang() -> None:
    case = _wide_case(_HangsInCleanup, timeout_seconds=0.5)
    report = asyncio.run(asyncio.wait_for(check_conformance(case), 30))
    assert _status(report, "billed_refusal_carries_usage") is CheckStatus.FAILED
    assert "timeout" in _detail(report, "billed_refusal_carries_usage")


def test_a_row_through_chat_model_whose_cleanup_hangs_is_a_finding_and_not_a_hang() -> (
    None
):
    case = _wide_case(_HangsInCleanupOnACutReply, timeout_seconds=0.5)
    report = asyncio.run(asyncio.wait_for(check_conformance(case), 15))
    assert _status(report, "cut_off_maps_to_length") is CheckStatus.FAILED
    assert "timeout" in _detail(report, "cut_off_maps_to_length")


def test_a_generator_that_hangs_when_closed_is_a_failure_and_not_a_hang() -> None:
    async def stuck() -> None:
        await asyncio.Event().wait()

    failure = asyncio.run(
        asyncio.wait_for(
            model_adapters._generate(
                _wide_case(timeout_seconds=0.2),
                _HangsWhenClosed(),
                ModelRequest((Message.user("hello"),)),
                [],
                stream=False,
                at_first_event=stuck,
            ),
            30,
        )
    )
    assert type(failure) is CallDeadlineError


# The back-off a failure may carry.


class _BackOffOf(_ScriptsOneScenario):
    """Fails transiently with the back-off its subclass names."""

    scenario_wired = ModelScenario.TRANSIENT_FAILURE
    seconds: float = 0.0

    def script(self) -> ScriptedAdapter:
        return _EveryCall(
            lambda: _degraded(
                DegradedResponse.Kind.RATE_LIMIT, retry_after=self.seconds
            )
        )


def test_a_retry_after_of_zero_passes_since_the_header_is_legal() -> None:
    """DegradedResponse.classify reads Retry-After: 0 as 0.0, and a live adapter can hit it."""
    report = _check(_wide_case(_BackOffOf))
    assert _status(report, "failure_classified") is CheckStatus.PASSED
    assert report.ok, report.render()


@pytest.mark.parametrize("seconds", [-1.0, float("inf"), float("nan")])
def test_a_negative_or_endless_retry_after_fails_its_row(seconds: float) -> None:
    class _Broken(_BackOffOf):
        pass

    _Broken.seconds = seconds
    report = _check(_wide_case(_Broken))
    assert _failing(report) == {"failure_classified"}, report.render()


# The live probe, over a scripted transport standing in for a real one.


_CUT_REPLY: Tuple[Any, ...] = (
    TextDelta("One"),
    ModelFinished(
        Message.assistant("One"),
        Usage(prompt_tokens=3, completion_tokens=1, done_reason=DoneReason.LENGTH),
    ),
)
_STREAMED_REPLY: Tuple[Any, ...] = (
    TextDelta("one "),
    TextDelta("two"),
    ModelFinished(Message.assistant("one two"), _STREAM_USAGE),
)
_TAKES_A_LIMIT = _with(generation_options=frozenset({"max_tokens"}))
_PROBE_ROWS = ("reply_and_usage", "stream_joins_to_the_reply", "cut_off_maps_to_length")


class _Probed(ScriptedAdapter):
    """Keeps the options of each call, so a test can read what the probe sent."""

    def __init__(self, steps: Any, capabilities: ModelCapabilities) -> None:
        super().__init__(steps, capabilities=capabilities)
        self.sent: List[Mapping[str, Any]] = []

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        self.sent.append(payload.options)
        async for event in super().generate(payload):
            yield event


def _probe(adapter: Any) -> ConformanceReport:
    return asyncio.run(asyncio.wait_for(probe_live_adapter(adapter), 60))


def test_the_probe_makes_three_calls_and_says_what_each_saw() -> None:
    adapter = _Probed(["a reply", _STREAMED_REPLY, _CUT_REPLY], _TAKES_A_LIMIT)
    report = _probe(adapter)
    assert report.ok, report.render()
    assert tuple(f.check for f in report.findings) == _PROBE_ROWS
    assert all(f.status is CheckStatus.PASSED and f.detail for f in report.findings)
    assert [dict(options) for options in adapter.sent] == [{}, {}, {"max_tokens": 1}]
    assert "prompt/completion tokens" in _detail(report, "reply_and_usage")
    assert "stop" in _detail(report, "stream_joins_to_the_reply")


def test_the_probe_does_not_try_to_cut_a_model_that_takes_no_limit() -> None:
    """With no max_tokens declared no call can be cut, and a call would only read as a stop."""
    adapter = _Probed(
        ["a reply", _STREAMED_REPLY], _with(generation_options=frozenset())
    )
    report = _probe(adapter)
    assert report.ok, report.render()
    assert _status(report, "cut_off_maps_to_length") is CheckStatus.NOT_APPLICABLE
    assert len(adapter.sent) == 2


@pytest.mark.parametrize(
    "steps, row, said",
    [
        (
            [_degraded(DegradedResponse.Kind.CONNECTION), _STREAMED_REPLY, _CUT_REPLY],
            "reply_and_usage",
            "DegradedResponse",
        ),
        (
            [ConnectionError("down"), _STREAMED_REPLY, _CUT_REPLY],
            "reply_and_usage",
            "DegradedResponse",
        ),
        (
            [
                (ModelFinished(Message.assistant(""), _STREAM_USAGE),),
                _STREAMED_REPLY,
                _CUT_REPLY,
            ],
            "reply_and_usage",
            "no text and no tool call",
        ),
        (
            [
                (TextDelta("hello"), ModelFinished(Message.assistant("hello"))),
                _STREAMED_REPLY,
                _CUT_REPLY,
            ],
            "reply_and_usage",
            "the reply carries no Usage",
        ),
        (
            [
                (
                    TextDelta("hello"),
                    ModelFinished(
                        Message.assistant("hello"),
                        Usage(prompt_tokens=3, completion_tokens=2),
                    ),
                ),
                _STREAMED_REPLY,
                _CUT_REPLY,
            ],
            "reply_and_usage",
            "states no done reason",
        ),
        (
            ["a reply", ConnectionError("down"), _CUT_REPLY],
            "stream_joins_to_the_reply",
            "ConnectionError",
        ),
        (
            [
                "a reply",
                (
                    TextDelta("one"),
                    ModelFinished(Message.assistant("two"), _STREAM_USAGE),
                ),
                _CUT_REPLY,
            ],
            "stream_joins_to_the_reply",
            "the deltas join to",
        ),
        (
            [
                "a reply",
                (TextDelta("one"), ModelFinished(Message.assistant("one"))),
                _CUT_REPLY,
            ],
            "stream_joins_to_the_reply",
            "the stream's finish names no done reason",
        ),
        (
            ["a reply", _STREAMED_REPLY, _STREAMED_REPLY],
            "cut_off_maps_to_length",
            "not LENGTH",
        ),
        (
            ["a reply", _STREAMED_REPLY, _degraded(DegradedResponse.Kind.CONNECTION)],
            "cut_off_maps_to_length",
            "DegradedResponse",
        ),
    ],
    ids=[
        "reply_fails_typed",
        "reply_fails_raw",
        "reply_is_empty",
        "reply_has_no_usage",
        "reply_states_no_done_reason",
        "stream_fails",
        "stream_finish_differs",
        "stream_names_no_done_reason",
        "cut_reads_as_stop",
        "cut_fails",
    ],
)
def test_a_broken_arm_of_the_probe_is_a_finding_on_its_row(
    steps: List[Any], row: str, said: str
) -> None:
    report = _probe(_Probed(steps, _TAKES_A_LIMIT))
    assert _failing(report) == {row}, report.render()
    assert not report.ok
    assert said in _detail(report, row)


def test_a_stuck_transport_is_a_finding_of_the_probe_and_not_a_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_adapters, "_LIVE_CALL_SECONDS", 0.2)

    class _Stuck(ScriptedAdapter):
        async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
            await asyncio.Event().wait()
            yield TextDelta("never")

    report = _probe(_Stuck(["a reply"], capabilities=_TAKES_A_LIMIT))
    assert _failing(report) == set(_PROBE_ROWS), report.render()


def test_the_probe_reads_what_is_no_adapter_as_a_finding() -> None:
    report = _probe(object())
    assert not report.ok
    assert all(f.status is CheckStatus.FAILED for f in report.findings)


def test_the_suite_does_not_run_the_probe() -> None:
    """The probe spends a real model's calls, so no suite row and no ok reads it."""
    assert "reply_and_usage" not in _ROWS
    report = _check(ModelAdapterCase(make=ScriptedAdapter))
    assert "reply_and_usage" not in {f.check for f in report.findings}


# The partner's script.


def _run_generate(adapter: ScriptedAdapter) -> Tuple[List[Any], Optional[Exception]]:
    async def run() -> Tuple[List[Any], Optional[Exception]]:
        events: List[Any] = []
        try:
            async for event in adapter.generate(None):
                events.append(event)
        except Exception as exc:
            return events, exc
        return events, None

    return asyncio.run(asyncio.wait_for(run(), 5))


def test_a_script_step_that_is_an_exception_raises_it() -> None:
    down = ConnectionError("down")
    assert _run_generate(ScriptedAdapter([down])) == ([], down)


def test_a_script_step_that_is_a_tuple_plays_in_order_and_may_raise() -> None:
    down = ConnectionError("down")
    usage = UsageDelta(Usage(prompt_tokens=2))
    assert _run_generate(ScriptedAdapter([(usage, TextDelta("one"), down)])) == (
        [usage, TextDelta("one")],
        down,
    )


def test_a_script_step_of_any_other_kind_is_refused() -> None:
    with pytest.raises(ConfigurationError):
        ScriptedAdapter([7])  # type: ignore[list-item]
    with pytest.raises(ConfigurationError):
        ScriptedAdapter([("not an event",)])  # type: ignore[list-item]


def test_a_text_reply_still_splits_into_deltas_with_a_usage() -> None:
    events, failure = _run_generate(ScriptedAdapter(["one two"]))
    assert failure is None
    assert [e.text for e in events[:-1]] == ["one ", "two"]
    assert events[-1].usage.done_reason is DoneReason.STOP


def test_a_list_script_runs_out() -> None:
    adapter = ScriptedAdapter(["one"])
    assert _run_generate(adapter)[1] is None
    assert type(_run_generate(adapter)[1]) is ConfigurationError


@pytest.mark.parametrize(
    "scenario",
    [s for s in ModelScenario if s is not ModelScenario.HANGS],
    ids=lambda s: s.name,
)
def test_the_partner_answers_a_scenario_on_every_call(scenario: ModelScenario) -> None:
    adapter = ScriptedAdapter(scenario)
    first = _run_generate(adapter)
    for _ in range(100):
        events, failure = _run_generate(adapter)
        assert events == first[0]
        assert type(failure) is type(first[1])


@pytest.mark.parametrize(
    "scenario",
    [
        ModelScenario.TRANSIENT_FAILURE,
        ModelScenario.AUTH_FAILURE,
        ModelScenario.CONTEXT_OVERFLOW,
        ModelScenario.BILLED_REFUSAL,
        ModelScenario.BILLED_STREAM_FAILURE,
    ],
    ids=lambda s: s.name,
)
def test_a_failure_scenario_raises_a_fresh_exception_on_each_call(
    scenario: ModelScenario,
) -> None:
    adapter = ScriptedAdapter(scenario)
    assert _run_generate(adapter)[1] is not _run_generate(adapter)[1]


def test_the_names_are_exported_at_the_root() -> None:
    assert fairlib.ModelAdapterCase is ModelAdapterCase
    assert fairlib.ModelScenario is ModelScenario
    assert fairlib.probe_live_adapter is probe_live_adapter
    for name in ("ModelAdapterCase", "ModelScenario", "probe_live_adapter"):
        assert name in fairlib.__all__
        assert name in fairlib.conformance.__all__


def test_the_gate_lives_with_the_suite_and_keeps_its_public_name() -> None:
    from fairlib.conformance import model_adapters

    assert fairlib.ConcurrencyGate is model_adapters.ConcurrencyGate
    assert fairlib.conformance.ConcurrencyGate is model_adapters.ConcurrencyGate


# What declarations_open_no_socket watches, and only that.

_SOCKET_ROW = "declarations_open_no_socket"
_WATCHED_MEMBERS = (
    "prepare",
    "network_egress",
    "get_model_capabilities",
    "describe_config",
    "estimate_token_count",
)


def _resolves_in(member: str) -> Callable[..., Any]:
    def probing(self: Any, *args: Any, **kwargs: Any) -> Any:
        socket.getaddrinfo("127.0.0.1", 80)
        return getattr(_Wide, member)(self, *args, **kwargs)

    return type(f"_ResolvesIn_{member}", (_Wide,), {member: probing})


def _connects_in(member: str) -> Callable[..., Any]:
    def probing(self: Any, *args: Any, **kwargs: Any) -> Any:
        with socket.socket() as probe:
            probe.settimeout(1)
            try:
                probe.connect(("127.0.0.1", 9))
            except OSError:
                pass
        return getattr(_Wide, member)(self, *args, **kwargs)

    return type(f"_ConnectsIn_{member}", (_Wide,), {member: probing})


def _socket_as_found() -> Tuple[object, object]:
    return socket.getaddrinfo, vars(socket.socket).get("connect")


@pytest.mark.parametrize("member", _WATCHED_MEMBERS)
@pytest.mark.parametrize(
    ("broken", "called"),
    [(_resolves_in, "socket.getaddrinfo"), (_connects_in, "socket.connect")],
    ids=["getaddrinfo", "connect"],
)
def test_a_socket_call_in_a_declaration_fails_exactly_the_socket_row(
    member: str, broken: Callable[[str], Callable[..., Any]], called: str
) -> None:
    report = _check(_wide_case(broken(member)))
    assert _failing(report) == {_SOCKET_ROW}, report.render()
    assert member in _detail(report, _SOCKET_ROW)
    assert called in _detail(report, _SOCKET_ROW)


def test_the_socket_row_passes_and_says_it_sees_sockets_not_files() -> None:
    report = _check(_wide_case())
    assert _status(report, _SOCKET_ROW) is CheckStatus.PASSED
    assert "sockets, not files" in _detail(report, _SOCKET_ROW)


def test_settle_may_open_a_socket() -> None:
    class _ReadsInSettle(_Wide):
        async def settle(self) -> None:
            socket.getaddrinfo("127.0.0.1", 80)

    report = _check(_wide_case(_ReadsInSettle))
    assert _status(report, _SOCKET_ROW) is CheckStatus.PASSED


def test_a_connect_on_another_thread_is_not_blamed_on_the_member() -> None:
    answers: List[object] = []

    class _AnotherThreadResolves(_Wide):
        def describe_config(self) -> ModelDescription:
            helper = threading.Thread(
                target=lambda: answers.append(socket.getaddrinfo("127.0.0.1", 80))
            )
            helper.start()
            helper.join(5)
            return super().describe_config()

    report = _check(_wide_case(_AnotherThreadResolves))
    assert _status(report, _SOCKET_ROW) is CheckStatus.PASSED
    assert answers


def test_a_member_that_refuses_is_for_the_other_rows_and_leaves_the_socket_alone() -> (
    None
):
    class _RefusesItsEgress(_Wide):
        def network_egress(self) -> Sequence[Tuple[str, int]]:
            raise ConfigurationError("this adapter cannot state a target")

    found = _socket_as_found()
    report = _check(_wide_case(_RefusesItsEgress))
    assert _status(report, _SOCKET_ROW) is CheckStatus.PASSED
    assert _socket_as_found() == found


def test_the_socket_is_put_back_after_a_finding_and_after_a_clean_pass() -> None:
    found = _socket_as_found()
    _check(_wide_case(_ResolvesInItsEgress))
    assert _socket_as_found() == found
    _check(_wide_case())
    assert _socket_as_found() == found


def test_the_socket_is_put_back_when_a_member_overruns_the_bound() -> None:
    release = threading.Event()

    class _HangsInItsEgress(_Wide):
        def network_egress(self) -> Sequence[Tuple[str, int]]:
            release.wait(5)
            return super().network_egress()

    found = _socket_as_found()
    (row,) = [check for check in SUITE.checks if check.name == _SOCKET_ROW]
    case = _wide_case(_HangsInItsEgress, timeout_seconds=0.1)
    try:
        with pytest.raises((asyncio.TimeoutError, CallDeadlineError)):
            asyncio.run(
                asyncio.wait_for(
                    row.run(case, _HangsInItsEgress(ModelScenario.REPLY)), 30
                )
            )
        assert _socket_as_found() == found
    finally:
        release.set()


def test_overlapping_suites_share_the_watch_and_put_the_socket_back() -> None:
    found = _socket_as_found()

    async def both() -> Tuple[ConformanceReport, ConformanceReport]:
        return await asyncio.gather(
            check_conformance(_wide_case(_ResolvesInItsEgress)),
            check_conformance(_wide_case()),
        )

    broken, clean = asyncio.run(asyncio.wait_for(both(), 120))
    assert _status(broken, _SOCKET_ROW) is CheckStatus.FAILED
    assert _status(clean, _SOCKET_ROW) is CheckStatus.PASSED
    assert _socket_as_found() == found
