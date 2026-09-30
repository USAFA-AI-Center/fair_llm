"""The chat-model (adapter) conformance suite.

Every check is written against the AbstractChatModel contract in
fairlib.core.interfaces.llm, never against a particular provider. A check
never raises: its verdict is a ConformanceFinding, and the findings for one
adapter form a ConformanceReport, so a failing adapter is described rather
than thrown. The suite is pytest-free so it can be imported from any test
runner, a notebook, or a demo.

Static checks read the declared surface: the call methods, the capability
dict, the config description, and the token estimator. Behavioral checks
call the adapter on the sample messages a ChatModelConformanceCase supplies
and are reported as skipped when the case supplies no way to observe them,
so an adapter without a recording transport still gets its declaration
checked. A check that could not observe the property it names reports
skipped, never passed, so a green line is always evidence.

The adapter under test is untrusted: every attribute is read under a
guard, every rendered text is measured as an exact str, and a case may set
timeout_seconds so a call that never returns is a finding instead of a
hang. Every synchronous touch of the model - a surface read, the
attribute lookup that produces a call, the construction of a coroutine or
iterator - runs on its own daemon thread so the bound fires even when the
touch blocks, and an abandoned touch never holds the loop, the report, or
interpreter exit. The case's hooks, the recorded payload's repr, and the
reads of the replies and chunks the model returns are equally under the
model's control, so they run off the loop the same way; an async body
that never yields to the loop cannot be preempted from inside it, and
the loop check reports the shape when it can see it.

Evidence for the wire-level checks (system-message delivery, statelessness,
vision image carriage) comes from the case's recorded_request hook:
whatever object the case's transport recorded for the most recent call,
rendered with repr and searched as text, so the checks stay
provider-agnostic. The vision check sends a sample message carrying image
bytes: a model declaring the vision capability must show each image in the
recorded payload (as base64 text or the raw bytes literal, the two shapes
provider payloads carry), and a model not declaring it must refuse the
message with a FairlibError - images are carried or refused, never
silently dropped.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from dataclasses import dataclass, fields
from enum import Enum
from typing import (
    Any,
    Awaitable,
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
    TypeVar,
    cast,
)

from fairlib.conformance._bounded import CallDeadlineError, bounded_await, off_loop
from fairlib.conformance.tools import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
)
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    AdapterError,
    CapabilityDeniedError,
    ConfigurationError,
    FairlibError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ModelRequestEvent,
)
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
)
from fairlib.core.message import ROLE_VOCABULARY, Message, Usage
from fairlib.core.security_context import security_manager_scope
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

# Wall-clock budget past which a call that never yields to the event loop is
# a blocking body; shorter calls cannot be told apart from a cooperative one.
_BLOCKING_BUDGET_SECONDS = 0.05
_TICK_SECONDS = 0.005
_SNIPPET_CHARS = 80

_T = TypeVar("_T")


def default_sample_messages() -> List[Message]:
    """A two-message sample with a system turn the delivery check can trace."""
    return [
        Message(role="system", content="You are a conformance fixture."),
        Message(role="user", content="Reply with one short word."),
    ]


@dataclass(frozen=True)
class ChatModelConformanceCase:
    """What the suite needs to know about one chat model.

    The behavioral checks call the model up to twenty-eight times per
    report (twenty-five one-shot calls plus one sync and two async streams
    when the case supplies a recorded request, a failure mode, and a vision
    sample, and the model declares streaming; the deny path of
    model_capability_gating is one of the twenty-five and never reaches the
    wire, and generation_option_handling spends one call per name of the
    neutral vocabulary), so the sample must be safe to repeat; a case
    pointed at a paid live endpoint spends real money per report. The
    suite's own tests pin the count.

    Attributes:
        model: The chat model under test, fully constructed.
        sample_messages: The conversation every behavioral check sends.
            None uses default_sample_messages(). The system-message
            delivery check traces the first system turn's content, and
            skips when the sample has no system turn or that turn's
            content is empty.
        recorded_request: Returns the transport-level payload of the most
            recent call, however the case's transport records it. None
            skips the wire-level checks (delivery, statelessness).
        failure_mode: A context manager under which every transport call
            fails with the provider's native error, so the typed-failure
            check can observe the error channel. None skips that check.
        vision_sample: A user Message carrying at least one image, sent
            by the vision image-handling check. A model declaring the
            vision capability must carry the images into its payload; a
            model not declaring it must refuse them on the typed channel.
            None or an image-free sample skips the check. The sample is
            case-author data, like sample_messages.
        deterministic: Whether identical calls produce identical response
            text on this transport. A recording fake is; a live model is
            not, and the parity and streaming-content comparisons skip.
        timeout_seconds: Wall-clock bound on each call of the model; a
            call that overruns it is a failed finding. 0 means unbounded.
        label: A name for the report; the described model_name when None.
    """

    model: AbstractChatModel
    sample_messages: Optional[List[Message]] = None
    recorded_request: Optional[Callable[[], object]] = None
    failure_mode: Optional[Callable[[], ContextManager[None]]] = None
    vision_sample: Optional[Message] = None
    deterministic: bool = True
    timeout_seconds: float = 0
    label: Optional[str] = None

    @property
    def report_name(self) -> str:
        """The report's header: the label, the described model name, or the class."""
        if self.label:
            return self.label
        try:
            described = self.model.describe_config()
            name = described.model_name
        except Exception:
            # describe_config runs arbitrary adapter code; naming the report
            # must never fail, so any error falls back to the class name.
            return type(self.model).__name__
        if exact_isinstance(name, str) and name:
            return exact_str(name)
        return type(self.model).__name__

    @property
    def messages(self) -> List[Message]:
        return (
            list(self.sample_messages)
            if self.sample_messages is not None
            else default_sample_messages()
        )

    async def call(self, awaitable: Awaitable[_T]) -> _T:
        """Await one call of the model within the timeout."""
        return await bounded_await(awaitable, self.timeout_seconds)


_Check = Callable[[ChatModelConformanceCase], Awaitable[ConformanceFinding]]


def _passed(check: str, detail: str = "") -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.PASSED, detail)


def _failed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.FAILED, detail)


def _skipped(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.SKIPPED, detail)


def _failure_text(exc: BaseException) -> str:
    if exact_isinstance(exc, asyncio.TimeoutError) or exact_isinstance(
        exc, CallDeadlineError
    ):
        return "the call exceeded timeout_seconds"
    return f"{exception_type_name(exc)}: {exception_text(exc)}"


def _suite_cancelled() -> bool:
    """Whether the running task itself is being cancelled by its caller."""
    task = asyncio.current_task()
    return task is not None and bool(task.cancelling())


async def _off_loop(case: ChatModelConformanceCase, read: Callable[[], _T]) -> _T:
    """One synchronous touch of the model, off the loop thread, under the case's bound."""
    return await off_loop(read, case.call)


async def _acall(
    case: ChatModelConformanceCase, make: Callable[[], Awaitable[_T]]
) -> _T:
    """One call of a model coroutine method, every stage under the bound.

    The attribute lookup and the coroutine construction run on a worker
    thread; the await runs on the loop, where only a body that yields can
    be preempted.
    """
    return await case.call(await _off_loop(case, make))


def _system_needle(case: ChatModelConformanceCase) -> Optional[str]:
    """The first system turn's content, the delivery check's evidence text."""
    for message in case.messages:
        if exact_str(message.role) == "system" and exact_isinstance(
            message.content, str
        ):
            return exact_str(message.content)
    return None


def _reply_error(reply: object) -> str:
    """Why an object is not the assistant Message the contract requires; empty when it is.

    Reads the reply's attributes, which a Message subclass controls, so
    callers run it inside an _off_loop closure like any other touch.
    """
    if not exact_isinstance(reply, Message):
        return f"returned {type(reply).__name__}, not a Message"
    if not exact_isinstance(reply.content, str):
        return f"reply content is {type(reply.content).__name__}, not a str"
    if exact_str(reply.role) != "assistant":
        return f"reply role is {exact_str(str(reply.role))!r}, not 'assistant'"
    return ""


def _reply_summary(reply: object) -> Tuple[str, str]:
    """The reply's contract error and its content text, as one touch."""
    error = _reply_error(reply)
    if error:
        return error, ""
    return "", exact_str(cast(Message, reply).content)


# The declared contract.


async def _check_declared_surface(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "declared_surface"

    def _scan() -> List[str]:
        missing = []
        for name in (
            "invoke",
            "ainvoke",
            "stream",
            "astream",
            "get_model_capabilities",
            "describe_config",
            "estimate_token_count",
        ):
            member = getattr(case.model, name, None)
            if not callable(member):
                missing.append(name)
        return missing

    missing = await _off_loop(case, _scan)
    if missing:
        return _failed(check, f"missing or not callable: {', '.join(missing)}")
    return _passed(check, "all seven contract methods present")


async def _check_describe_config(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "describe_config"

    # A subclass of the expected type passes exact_isinstance and controls
    # its own attributes and dunders, so validation and the detail's
    # formatting are part of the touch and stay inside the closure.
    def _read() -> Tuple[str, str]:
        described = case.model.describe_config()
        if not exact_isinstance(described, ModelDescription):
            return (
                f"describe_config() returned {type(described).__name__}, "
                "not a ModelDescription",
                "",
            )
        for field in ("adapter", "model_name", "provider"):
            value = getattr(described, field, None)
            if not exact_isinstance(value, str) or not exact_str(value).strip():
                return f"{field} must be a non-empty str", ""
        return (
            "",
            f"{exact_str(described.adapter)} / {exact_str(described.model_name)}",
        )

    error, detail = await _off_loop(case, _read)
    if error:
        return _failed(check, error)
    return _passed(check, detail)


async def _check_capabilities(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "capabilities"

    def _read() -> Tuple[str, str]:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return (
                f"get_model_capabilities() returned {type(capabilities).__name__}, "
                "not a ModelCapabilities",
                "",
            )
        # The names rendered are fairlib's own field names, read off the
        # record class rather than the model's object, and only an exact
        # True counts, so a record subclass or a forged field table never
        # adds a name to the detail and never runs a value's methods here.
        declared = ", ".join(
            field.name
            for field in fields(ModelCapabilities)
            if getattr(capabilities, field.name) is True
        )
        return "", f"declares {declared or 'no flags'}"

    error, detail = await _off_loop(case, _read)
    if error:
        return _failed(check, error)
    return _passed(check, detail)


async def _check_token_estimate(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "token_estimate"

    def _read() -> Tuple[str, str]:
        short = case.model.estimate_token_count("word")
        long = case.model.estimate_token_count("word " * 200)
        for value in (short, long):
            if not exact_isinstance(value, int) or value < 0:
                return (
                    f"estimate_token_count returned {value!r}, not a non-negative int",
                    "",
                )
        if long < short:
            return (
                f"estimate shrank as text grew: {short} for one word, {long} for 200",
                "",
            )
        return "", f"{short} for one word, {long} for 200"

    error, detail = await _off_loop(case, _read)
    if error:
        return _failed(check, error)
    return _passed(check, detail)


# The behavioral contract.


async def _check_ainvoke_reply(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "ainvoke_returns_assistant_message"
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    error, content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return _failed(check, error)
    return _passed(check, f"{len(content)} chars of content")


async def _check_system_delivery(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "system_message_delivery"
    needle = _system_needle(case)
    if needle is None:
        return _skipped(check, "the sample has no system turn to trace")
    if not needle.strip():
        # An empty needle is found in every payload, so searching for it
        # would report delivery that was never observed.
        return _skipped(check, "the sample's system turn has no content to trace")
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    # The hook and the payload's repr are wired to the transport under
    # test, so both run off the loop like any other touch; exact_str
    # normalizes the result to a plain str inside the closure, so a
    # hostile repr() returning a str subclass cannot carry a blocking
    # __contains__ back onto the loop for the membership test below.
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    if needle not in payload:
        return _failed(
            check,
            "the system turn's content does not reach the provider payload; "
            f"looked for {bounded(needle, _SNIPPET_CHARS)!r}",
        )
    return _passed(check, "the system turn's content reaches the provider payload")


async def _check_stateless_calls(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "stateless_calls"
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    # exact_str normalizes each payload's repr to a plain str inside the
    # closure, so a hostile str subclass cannot carry a blocking __eq__ or
    # __ne__ back onto the loop for the comparison below.
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
        first = await _off_loop(case, lambda: exact_str(repr(hook())))
        await _acall(case, lambda: case.model.ainvoke(case.messages))
        second = await _off_loop(case, lambda: exact_str(repr(hook())))
    except Exception as exc:
        return _failed(check, f"a call raised {_failure_text(exc)}")
    if first != second:
        return _failed(
            check,
            "two identical calls sent different payloads; the adapter is "
            "carrying state between calls",
        )
    return _passed(check, "identical calls send identical payloads")


async def _check_vision_handling(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "vision_image_handling"

    def _declares_vision() -> bool:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return False
        # The identity test runs inside this off-loop closure, so a forged
        # value's own truth method never runs, on the loop or at all.
        return capabilities.vision is True

    sample = case.vision_sample
    if sample is None:
        return _skipped(check, "no vision sample to send")
    # The sample is case-author data; its images are read on the loop the
    # way sample_messages are. An image with no bytes would match every
    # payload, so an image-free sample skips rather than passes.
    images = tuple(image for image in sample.images if image)
    if not images:
        return _skipped(check, "the vision sample carries no image bytes")
    if not await _off_loop(case, _declares_vision):
        # A model that does not declare vision must refuse the images on
        # the typed channel; accepting them means the bytes were silently
        # dropped somewhere, which no fairlib adapter is allowed to do.
        caught: Optional[BaseException] = None
        try:
            await _acall(case, lambda: case.model.ainvoke([sample]))
        except BaseException as exc:
            caught = exc
        if caught is None:
            return _failed(
                check,
                "the model accepted a message carrying images without "
                "declaring the vision capability; images must be carried "
                "or refused, never dropped",
            )
        if exact_isinstance(caught, ConfigurationError):
            return _passed(
                check,
                "images the model cannot carry are refused on the typed "
                f"channel ({exception_type_name(caught)})",
            )
        if exact_isinstance(caught, FairlibError):
            return _failed(
                check,
                f"the refusal surfaced as {exception_type_name(caught)}; a "
                "model that does not declare vision refuses images with a "
                "ConfigurationError, never a provider degradation",
            )
        if exact_isinstance(caught, Exception):
            return _failed(
                check,
                f"the refusal escaped as {_failure_text(caught)}; the "
                "contract is a ConfigurationError",
            )
        raise caught
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    try:
        await _acall(case, lambda: case.model.ainvoke([sample]))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    for image in images:
        # Provider payloads carry an image as base64 text (an HTTP JSON
        # body) or as the raw bytes an SDK accepts; either is evidence.
        encoded = base64.b64encode(image).decode("ascii")
        if encoded not in payload and repr(image) not in payload:
            return _failed(
                check,
                "the sample's image bytes do not reach the provider payload; "
                f"looked for base64 {bounded(encoded, _SNIPPET_CHARS)!r}",
            )
    return _passed(check, "every sample image reaches the provider payload")


# A distinctive value per option name, so a match in the recorded payload
# is this check's own value and not an unrelated field.
_OPTION_SENTINELS: Dict[str, Any] = {
    "frequency_penalty": 0.4242,
    "max_tokens": 4242,
    "presence_penalty": 0.4242,
    "seed": 424242,
    "stop": ["fairlib-conformance-stop"],
    "temperature": 0.4242,
    "top_k": 4242,
    "top_p": 0.9242,
}


def _sentinel_reaches(payload: str, sentinel: Any) -> bool:
    """Whether the option's value shows in the payload, however it is rendered.

    A provider payload renders a sequence its own way (a pydantic repr
    breaks it across lines), so a sequence is looked for element by
    element rather than as one literal.
    """
    if isinstance(sentinel, (list, tuple)):
        return all(str(item) in payload for item in sentinel)
    return str(sentinel) in payload or repr(sentinel) in payload


async def _check_generation_option_handling(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin the generation-option contract: carried or refused, never dropped.

    A model declares the provider-neutral generation options it carries
    in the generation_options field of its capabilities. A declared
    name must reach the request; an undeclared one must be refused on the
    typed channel. Silently accepting a name the provider has no field
    for is the failure this check exists to catch.
    """
    check = "generation_option_handling"

    def _declared() -> Tuple[str, Set[str]]:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return (
                "get_model_capabilities() did not return a ModelCapabilities, so "
                "the generation options it carries are unknown",
                set(),
            )
        entries = capabilities.generation_options
        # The container and each entry are classified by exact type inside
        # this off-loop closure, so a forged declaration never runs its own
        # methods; only str entries in the neutral vocabulary count as
        # carried, as the interface reads them, which also bounds the detail
        # below to that vocabulary.
        if type(entries) is not frozenset:
            return (
                "the declared generation_options is not a frozenset, so the "
                "generation options it carries are unknown",
                set(),
            )
        return "", {
            name
            for name in entries
            if type(name) is str and name in GENERATION_OPTION_NAMES
        }

    error, carried = await _off_loop(case, _declared)
    if error:
        return _failed(check, error)

    hook = case.recorded_request
    for name in sorted(GENERATION_OPTION_NAMES):
        sentinel = _OPTION_SENTINELS[name]
        caught: Optional[BaseException] = None

        def _call(n: str = name, v: Any = sentinel) -> Awaitable[Message]:
            return case.model.ainvoke(case.messages, **{n: v})

        try:
            await _acall(case, _call)
        except BaseException as exc:  # noqa: BLE001 - classified below
            caught = exc
        if name in carried:
            if caught is not None:
                if exact_isinstance(caught, Exception):
                    return _failed(
                        check,
                        f"{name} is declared but the call raised "
                        f"{_failure_text(caught)}",
                    )
                raise caught
            if hook is None:
                continue
            payload = await _off_loop(case, lambda: exact_str(repr(hook())))
            if not _sentinel_reaches(payload, sentinel):
                return _failed(
                    check,
                    f"{name} is declared but {sentinel!r} does not reach the "
                    "request payload; a declared option is carried, aliased "
                    "onto the provider's own name where it differs",
                )
            continue
        if caught is None:
            return _failed(
                check,
                f"{name} is not declared but the call accepted it; an option "
                "the provider has no field for is refused, never dropped",
            )
        if exact_isinstance(caught, FairlibError):
            continue
        if exact_isinstance(caught, Exception):
            return _failed(
                check,
                f"the refusal of {name} escaped as {_failure_text(caught)}; "
                "the contract is a FairlibError subclass",
            )
        raise caught
    return _passed(
        check,
        f"carries {', '.join(sorted(carried)) or 'none'}; "
        "every other neutral option is refused typed",
    )


async def _check_sync_async_parity(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    check = "sync_async_parity"
    try:
        sync_reply = await _off_loop(case, lambda: case.model.invoke(case.messages))
        async_reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"a call raised {_failure_text(exc)}")
    sync_error, sync_content = await _off_loop(case, lambda: _reply_summary(sync_reply))
    if sync_error:
        return _failed(check, f"invoke {sync_error}")
    async_error, async_content = await _off_loop(
        case, lambda: _reply_summary(async_reply)
    )
    if async_error:
        return _failed(check, f"ainvoke {async_error}")
    if not case.deterministic:
        return _skipped(check, "responses are not deterministic on this transport")
    if sync_content != async_content:
        return _failed(check, "invoke and ainvoke return different content")
    return _passed(check, "invoke and ainvoke agree")


async def _check_streaming(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "streaming_consistency"

    def _drain_sync() -> List[Message]:
        return list(case.model.stream(case.messages))

    async def _drain_async() -> List[Message]:
        chunks: List[Message] = []
        stream = await _off_loop(case, lambda: case.model.astream(case.messages))
        async for chunk in stream:
            chunks.append(chunk)
        return chunks

    try:
        sync_chunks = await _off_loop(case, _drain_sync)
        async_chunks = await case.call(_drain_async())
    except Exception as exc:
        return _failed(check, f"streaming raised {_failure_text(exc)}")
    for chunks, name in ((sync_chunks, "stream"), (async_chunks, "astream")):
        if not chunks:
            return _failed(check, f"{name} yielded no chunks")
        for chunk in chunks:
            if not exact_isinstance(chunk, Message):
                return _failed(
                    check,
                    f"{name} yielded {type(chunk).__name__}, not a Message",
                )
    if not case.deterministic:
        return _skipped(check, "responses are not deterministic on this transport")
    joined = await _off_loop(
        case, lambda: "".join(exact_str(chunk.content) for chunk in async_chunks)
    )
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    error, content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return _failed(check, f"ainvoke {error}")
    if joined != content:
        return _failed(
            check,
            "astream chunks do not concatenate to ainvoke's content: "
            f"{bounded(joined, _SNIPPET_CHARS)!r} vs "
            f"{bounded(content, _SNIPPET_CHARS)!r}",
        )
    return _passed(
        check,
        f"{len(sync_chunks)} sync / {len(async_chunks)} async chunk(s), "
        "concatenating to ainvoke's content",
    )


async def _check_typed_failure(case: ChatModelConformanceCase) -> ConformanceFinding:
    check = "typed_failure"
    hook = case.failure_mode
    if hook is None:
        return _skipped(check, "no failure_mode hook to observe the error channel")
    # The hook is wired to the transport under test, so each stage of its
    # context-manager protocol is a touch and runs off the loop like one.
    cm = await _off_loop(case, hook)
    await _off_loop(case, lambda: cm.__enter__())
    caught: Optional[BaseException] = None
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages))
    except BaseException as exc:
        caught = exc
    handled = await _off_loop(
        case,
        lambda: bool(
            cm.__exit__(
                type(caught) if caught is not None else None,
                caught,
                caught.__traceback__ if caught is not None else None,
            )
        ),
    )
    if caught is None or handled:
        return _failed(
            check, "the failing transport produced a reply instead of a typed error"
        )
    if exact_isinstance(caught, AdapterError):
        # Any AdapterError subclass, DegradedResponse included, travels on
        # the typed channel the load balancer fails over on.
        kind = getattr(caught, "kind", None)
        if exact_isinstance(kind, Enum):
            kind = kind.value
        detail = f"{exception_type_name(caught)}"
        if kind is not None:
            detail = f"{detail} kind={exact_str(str(kind))}"
        return _passed(check, detail)
    if exact_isinstance(caught, Exception):
        return _failed(
            check,
            "a transport failure escaped as "
            f"{_failure_text(caught)}; the contract is a provider-tagged "
            "AdapterError (DegradedResponse carries the recovery policy)",
        )
    raise caught


async def _check_model_capability_gating(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin AbstractChatModel._enforce_model_capability on every adapter."""
    check = "model_capability_gating"

    def _describe() -> ModelDescription:
        return case.model.describe_config()

    try:
        described = await _off_loop(case, _describe)
    except Exception as exc:
        return _failed(check, f"describe_config raised {_failure_text(exc)}")
    if not exact_isinstance(described, ModelDescription):
        return _failed(
            check,
            f"describe_config returned {type(described).__name__}, "
            "not a ModelDescription",
        )

    def _model_name() -> str:
        return exact_str(described.model_name)

    try:
        model_name = await _off_loop(case, _model_name)
    except Exception as exc:
        return _failed(check, f"model_name read raised {_failure_text(exc)}")
    if not model_name:
        return _failed(check, "describe_config().model_name is empty")

    deny_sm = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(
            models=["__fairlib_conformance_denied_model__"]
        )
    )
    allow_sm = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(models=[model_name])
    )

    hook = case.recorded_request
    before: Optional[str] = None
    if hook is not None:
        before = await _off_loop(case, lambda: exact_str(repr(hook())))

    caught: Optional[BaseException] = None
    with security_manager_scope(deny_sm):
        try:
            await _acall(case, lambda: case.model.ainvoke(case.messages))
        except CapabilityDeniedError as exc:
            caught = exc
        except Exception as exc:
            return _failed(
                check,
                "deny path raised "
                f"{_failure_text(exc)}; expected CapabilityDeniedError "
                "before transport",
            )
    if caught is None:
        return _failed(
            check,
            "deny path returned a reply instead of CapabilityDeniedError",
        )
    if hook is not None:
        after = await _off_loop(case, lambda: exact_str(repr(hook())))
        if after != before:
            return _failed(
                check,
                "deny path reached the transport before CapabilityDeniedError",
            )

    with security_manager_scope(allow_sm):
        try:
            reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(
                check,
                f"allow path raised {_failure_text(exc)} for granted model "
                f"{model_name!r}",
            )
    error, _content = await _off_loop(case, lambda: _reply_summary(reply))
    if error:
        return _failed(check, f"allow path {error}")
    return _passed(
        check,
        f"denied foreign model; allowed {bounded(model_name, _SNIPPET_CHARS)!r}",
    )


async def _check_cooperates_with_loop(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    check = "ainvoke_cooperates_with_the_loop"
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(_TICK_SECONDS)
            ticks += 1

    # The coroutine is constructed off the loop first, so the ticker times
    # only the await itself.
    awaitable = await _off_loop(case, lambda: case.model.ainvoke(case.messages))
    task = asyncio.create_task(ticker())
    started = time.perf_counter()
    try:
        await case.call(awaitable)
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    finally:
        elapsed = time.perf_counter() - started
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    if ticks == 0 and elapsed >= _BLOCKING_BUDGET_SECONDS:
        return _failed(
            check,
            f"ainvoke held the event loop for {elapsed * 1000:.0f} ms; "
            "hand blocking work to a thread",
        )
    if ticks == 0:
        return _skipped(
            check,
            f"{elapsed * 1000:.0f} ms is too fast to tell a blocking body "
            "from a cooperative one",
        )
    return _passed(
        check, f"{elapsed * 1000:.0f} ms, {ticks} loop tick(s) during the call"
    )


async def _check_output_budget(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the output-budget contract: max_tokens reaches the request.

    max_tokens is the one provider-neutral name for the output budget.
    An implementation aliases it onto whatever its own provider calls the
    field, so the check looks for the value in the recorded payload rather
    than for a name, and stays provider-agnostic. An implementation that
    drops the budget silently breaks the agent's length-retry policy.
    """
    check = "output_budget_accepted"
    hook = case.recorded_request
    if hook is None:
        return _skipped(check, "no recorded_request hook to observe the payload")
    # An unusual value so a match in the payload is the budget and not
    # some unrelated field that happens to carry a round number.
    budget = 4242
    try:
        await _acall(case, lambda: case.model.ainvoke(case.messages, max_tokens=budget))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")
    payload = await _off_loop(case, lambda: exact_str(repr(hook())))
    if str(budget) not in payload:
        return _failed(
            check,
            f"max_tokens={budget} did not reach the request; every "
            "implementation honors the output budget under that one "
            "name, aliasing it onto its own request",
        )
    return _passed(check, f"max_tokens={budget} reaches the request")


async def _check_usage_reporting(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin the usage contract: every one-shot reply carries the provider's Usage."""
    check = "usage_reporting"
    try:
        reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
    except Exception as exc:
        return _failed(check, f"ainvoke raised {_failure_text(exc)}")

    def _probe() -> Tuple[bool, bool, str]:
        # Reading the reply's attributes runs a Message subclass's code,
        # so it happens off the loop like every other reply touch.
        if not exact_isinstance(reply, Message):
            return (False, False, "")
        usage = reply.usage
        if usage is None:
            return (True, True, "")
        parts = []
        if usage.prompt_tokens is not None:
            parts.append(f"prompt_tokens={usage.prompt_tokens}")
        if usage.completion_tokens is not None:
            parts.append(f"completion_tokens={usage.completion_tokens}")
        if usage.done_reason is not None:
            parts.append(f"done_reason={exact_str(usage.done_reason.value)}")
        return (True, False, ", ".join(parts))

    is_message, usage_absent, described = await _off_loop(case, _probe)
    if not is_message:
        return _failed(check, "ainvoke did not return a Message")
    if usage_absent:
        return _failed(
            check,
            "the returned message carries no Usage; every adapter surfaces "
            "the provider's usage record (a local runtime measures its own)",
        )
    if not described:
        return _failed(check, "the returned Usage carries no provider-reported field")
    return _passed(check, f"usage surfaced on the reply ({described})")


async def _check_model_invocation_event(
    case: ChatModelConformanceCase,
) -> ConformanceFinding:
    """Pin one ModelInvocationEvent per one-shot call on every adapter.

    The bus bound for the check stays bound afterwards when the model had
    none before (it has no subscribers once the check returns); a bus the
    case bound beforehand is re-bound.
    """
    check = "model_invocation_event"
    bus = AgentEventBus()
    seen: List[ModelInvocationEvent] = []
    bus.subscribe(ModelInvocationEvent, seen.append)
    try:
        previous = await _off_loop(
            case, lambda: getattr(case.model, "_event_bus", None)
        )
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    except Exception as exc:
        return _failed(check, f"bind_event_bus raised {_failure_text(exc)}")
    try:
        try:
            reply = await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(check, f"ainvoke raised {_failure_text(exc)}")
        if len(seen) != 1:
            return _failed(
                check,
                f"ainvoke emitted {len(seen)} ModelInvocationEvent(s); exactly "
                "one per one-shot call is the contract",
            )
        event = seen[0]

        def _probe() -> Tuple[bool, bool, bool, str]:
            # The reply is the model's own object; a usage read that raises
            # counts as no usage, which is what the event must then carry.
            try:
                observed_usage = (
                    reply.usage if exact_isinstance(reply, Message) else None
                )
            except Exception:  # noqa: BLE001 - the reply is adapter data
                observed_usage = None
            usage_matches = (
                exact_isinstance(event.usage, Usage) or event.usage is None
            ) and event.usage == observed_usage
            return (
                event.outcome is ModelInvocationOutcome.COMPLETED,
                usage_matches,
                event.message_count == len(case.messages),
                f"{exact_str(event.provider)}/{exact_str(event.model_name)}",
            )

        completed, usage_matches, count_matches, identity = await _off_loop(
            case, _probe
        )
        if not completed:
            return _failed(check, "the event of a successful call is not COMPLETED")
        if not usage_matches:
            return _failed(check, "the event's usage differs from the reply's usage")
        if not count_matches:
            return _failed(check, "the event's message_count is not the request size")
        if case.failure_mode is not None:
            seen.clear()
            # The failure is the point; the event it leaves behind is checked.
            with contextlib.suppress(Exception), case.failure_mode():
                await _acall(case, lambda: case.model.ainvoke(case.messages))
            if len(seen) != 1 or seen[0].outcome is not ModelInvocationOutcome.FAILED:
                return _failed(
                    check,
                    f"a failing call emitted {len(seen)} event(s); exactly one "
                    "FAILED ModelInvocationEvent is the contract",
                )
            error_type = seen[0].error_type
            if not exact_isinstance(error_type, str) or not error_type:
                return _failed(check, "the FAILED event names no error_type")
        return _passed(
            check, f"one event per call for {bounded(identity, _SNIPPET_CHARS)}"
        )
    finally:
        if previous is not None:
            await _off_loop(case, lambda: case.model.bind_event_bus(previous))


def _request_event_problem(request: ModelRequestEvent, captures: bool) -> Optional[str]:
    """What is wrong with one published request event, or None when it conforms."""
    roles = request.roles
    if not exact_isinstance(roles, tuple) or not roles:
        return "the request event's roles are not a non-empty tuple"
    foreign = [
        role
        for role in roles
        if not exact_isinstance(role, str) or role not in ROLE_VOCABULARY
    ]
    if foreign:
        return (
            f"roles {foreign!r} are not in fairlib's Role vocabulary "
            f"({', '.join(sorted(ROLE_VOCABULARY))}); map the provider's "
            "names back"
        )
    rendered = request.rendered
    if rendered is not None and not captures:
        return (
            "the request event carries rendered text while the model's "
            "capture_rendered_prompt is off; rendered text is published only "
            "under that opt-in (publish through AbstractChatModel._emit_request)"
        )
    if rendered is not None and not exact_isinstance(rendered, str):
        return "the request event's rendered text is not a str"
    return None


def _count_problem(name: str, count: int) -> str:
    """The detail for a call that published other than one request event."""
    detail = (
        f"{name} published {count} ModelRequestEvent(s); exactly one per call "
        "is the contract (AbstractChatModel._emit_request)"
    )
    if count == 0:
        detail += (
            "; the roles passed to _emit_request may have been outside "
            "fairlib's Role vocabulary, which it refuses to publish (see the "
            "warning log)"
        )
    return detail


async def _check_request_event(case: ChatModelConformanceCase) -> ConformanceFinding:
    """Pin one ModelRequestEvent per call, joined to its ModelInvocationEvent.

    One ainvoke must publish exactly one request event whose request_digest,
    model_name and provider equal the invocation event's, whose roles are a
    non-empty tuple drawn from fairlib's Role vocabulary, and whose rendered
    text is None unless the model's capture_rendered_prompt is True (a str
    when it is). When the model declares streaming, one astream over the
    same messages must publish exactly one request event held to the same
    roles and rendered rules; a stream has no invocation event, so there is
    no digest join. The bus is restored as in model_invocation_event.
    """
    check = "request_event"
    bus = AgentEventBus()
    requests: List[ModelRequestEvent] = []
    invocations: List[ModelInvocationEvent] = []
    bus.subscribe(ModelRequestEvent, requests.append)
    bus.subscribe(ModelInvocationEvent, invocations.append)

    def _captures() -> bool:
        return getattr(case.model, "capture_rendered_prompt", False) is True

    def _declares_streaming() -> bool:
        capabilities = case.model.get_model_capabilities()
        if not exact_isinstance(capabilities, ModelCapabilities):
            return False
        return capabilities.streaming is True

    async def _drain_async() -> None:
        stream = await _off_loop(case, lambda: case.model.astream(case.messages))
        async for _chunk in stream:
            pass

    try:
        previous = await _off_loop(
            case, lambda: getattr(case.model, "_event_bus", None)
        )
        await _off_loop(case, lambda: case.model.bind_event_bus(bus))
    except Exception as exc:
        return _failed(check, f"bind_event_bus raised {_failure_text(exc)}")
    try:
        try:
            captures = await _off_loop(case, _captures)
        except Exception as exc:
            return _failed(
                check, f"reading capture_rendered_prompt raised {_failure_text(exc)}"
            )
        try:
            await _acall(case, lambda: case.model.ainvoke(case.messages))
        except Exception as exc:
            return _failed(check, f"ainvoke raised {_failure_text(exc)}")
        if len(requests) != 1:
            return _failed(check, _count_problem("ainvoke", len(requests)))
        request = requests[0]
        if len(invocations) != 1:
            # The join is unobservable; model_invocation_event reports the
            # missing or doubled accounting event.
            return _skipped(
                check,
                f"the call emitted {len(invocations)} ModelInvocationEvent(s), so "
                "the request event has nothing to join",
            )
        invocation = invocations[0]
        if request.request_digest != invocation.request_digest:
            return _failed(
                check,
                "the request event's request_digest differs from the invocation "
                "event's; pass the call's own messages to _emit_request",
            )
        if (request.model_name, request.provider) != (
            invocation.model_name,
            invocation.provider,
        ):
            return _failed(check, "the request event names another model")
        problem = _request_event_problem(request, captures)
        if problem is not None:
            return _failed(check, problem)
        detail = f"roles {', '.join(request.roles)}"
        try:
            streams = await _off_loop(case, _declares_streaming)
        except Exception as exc:
            return _failed(
                check, f"get_model_capabilities() raised {_failure_text(exc)}"
            )
        if not streams:
            return _passed(
                check, f"{detail}; the model declares no streaming, so no astream"
            )
        requests.clear()
        try:
            await case.call(_drain_async())
        except Exception as exc:
            return _failed(check, f"astream raised {_failure_text(exc)}")
        if len(requests) != 1:
            return _failed(check, _count_problem("astream", len(requests)))
        problem = _request_event_problem(requests[0], captures)
        if problem is not None:
            return _failed(check, f"astream: {problem}")
        return _passed(check, f"{detail}; astream publishes one event too")
    finally:
        if previous is not None:
            await _off_loop(case, lambda: case.model.bind_event_bus(previous))


_CHECKS: Tuple[Tuple[str, _Check], ...] = (
    ("declared_surface", _check_declared_surface),
    ("describe_config", _check_describe_config),
    ("capabilities", _check_capabilities),
    ("token_estimate", _check_token_estimate),
    ("ainvoke_returns_assistant_message", _check_ainvoke_reply),
    ("system_message_delivery", _check_system_delivery),
    ("stateless_calls", _check_stateless_calls),
    ("vision_image_handling", _check_vision_handling),
    ("usage_reporting", _check_usage_reporting),
    ("output_budget_accepted", _check_output_budget),
    ("generation_option_handling", _check_generation_option_handling),
    ("model_invocation_event", _check_model_invocation_event),
    ("request_event", _check_request_event),
    ("sync_async_parity", _check_sync_async_parity),
    ("streaming_consistency", _check_streaming),
    ("typed_failure", _check_typed_failure),
    ("model_capability_gating", _check_model_capability_gating),
    ("ainvoke_cooperates_with_the_loop", _check_cooperates_with_loop),
)

CHAT_MODEL_CHECKS: Tuple[str, ...] = tuple(name for name, _ in _CHECKS)
"""The check names, in the order a report lists them."""


async def acheck_chat_model_conformance(
    case: ChatModelConformanceCase,
) -> ConformanceReport:
    """Run every check over the case and return the report.

    Nothing the adapter throws escapes, whatever its base class; only the
    caller's own interrupts (KeyboardInterrupt, SystemExit, a cancellation
    of the suite's task) propagate.
    """
    findings: List[ConformanceFinding] = []
    for name, check in _CHECKS:
        try:
            findings.append(await check(case))
        except (KeyboardInterrupt, SystemExit):
            raise
        except asyncio.CancelledError:
            if _suite_cancelled():
                # The suite's own task is being cancelled; that is the caller's.
                raise
            findings.append(
                _failed(
                    name,
                    "the adapter let a cancellation escape that was not the suite's",
                )
            )
        except BaseException as exc:
            findings.append(_failed(name, f"check raised {_failure_text(exc)}"))
    try:
        # The name read touches describe_config on an untrusted model, so it
        # runs off the loop thread under the same bound as every other read.
        subject = await _off_loop(case, lambda: case.report_name)
    except (KeyboardInterrupt, SystemExit):
        raise
    except asyncio.CancelledError:
        if _suite_cancelled():
            raise
        subject = type(case.model).__name__
    except BaseException:
        subject = type(case.model).__name__
    return ConformanceReport(subject, tuple(findings))


def check_chat_model_conformance(case: ChatModelConformanceCase) -> ConformanceReport:
    """Synchronous form of acheck_chat_model_conformance for a caller with no event loop.

    Raises:
        ConfigurationError: when called from inside a running event loop;
            await acheck_chat_model_conformance there instead.
    """
    from fairlib.core.errors import ConfigurationError

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(acheck_chat_model_conformance(case))
    raise ConfigurationError(
        "check_chat_model_conformance was called inside a running event loop; "
        "await acheck_chat_model_conformance instead."
    )
