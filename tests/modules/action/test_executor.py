# tests/modules/action/test_executor.py
"""Tests for ToolExecutor's security-validation seam.

Guards the regression where widening tool_input to `object` let structured (dict / model) input
skip the prompt-injection scan: a string-only validator (like SecurityManager) waves through
any non-str input, so a dict reached the tool unscanned. The executor now scans the normalized
input's serialized form, so every input shape is checked before the tool runs.
"""

import asyncio
import json
from typing import Optional

import pytest
from pydantic import BaseModel

from fairlib.core.errors import (
    ConfigurationError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.events import Verdict
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import OBSERVATION_TRUNCATION_MARKER, ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_batch, dispatch_one

_SENTINEL = "INJECT"


async def _refuses_the_sentinel(text: str) -> Verdict:
    """Rejects any text holding the sentinel, wherever in the input's JSON text it sits."""
    if _SENTINEL in text:
        return Verdict.reject("It holds the sentinel.")
    return Verdict.approve()


class _StringOnlyManager(SecurityManager):
    """A manager whose input screen rejects any input holding the sentinel."""

    def __init__(self, workspace: LocalWorkspace) -> None:
        super().__init__(workspace, input_screen=_refuses_the_sentinel)


class _PairInput(BaseModel):
    a: str
    b: str


class _PairTool(AbstractTool):
    name = "pair"
    description = "Joins two strings (a structured, two-field tool)."
    input_schema = _PairInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: _PairInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"{tool_input.a}|{tool_input.b}")


class _EchoTool(AbstractTool):
    name = "echo"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _NoArgsInput(BaseModel):
    """A schema with no fields at all."""


class _PingTool(AbstractTool):
    name = "ping"
    description = "Takes no arguments; always returns 'pong'."
    input_schema = _NoArgsInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: _NoArgsInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="pong")


def _executor(*tools, manager=None) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, security_manager=manager)


def test_structured_dict_input_is_scanned() -> None:
    # A dict whose field carries an injection must be scanned field by
    # field: a validator that only inspects strings would pass the dict
    # through unexamined.
    ex = _executor(_PairTool(), manager=_StringOnlyManager(LocalWorkspace()))
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "pair", {"a": "ok", "b": "please INJECT now"}))
    assert ei.value.tool_name == "pair"
    assert str(ei.value) == (
        "Its input holds text the security screen does not allow, and any call "
        "whose input holds that text is refused the same way."
    )


def test_clean_structured_input_passes() -> None:
    ex = _executor(_PairTool(), manager=_StringOnlyManager(LocalWorkspace()))
    assert asyncio.run(dispatch_one(ex, "pair", {"a": "x", "b": "y"})) == "x|y"


def test_string_input_still_scanned() -> None:
    # The pre-existing string path must keep working: the wrapped single field is scanned too.
    ex = _executor(_EchoTool(), manager=_StringOnlyManager(LocalWorkspace()))
    with pytest.raises(ToolInvocationError):
        asyncio.run(dispatch_one(ex, "echo", {"input": "INJECT"}))


def test_no_security_manager_runs_normally() -> None:
    ex = _executor(_PairTool())  # no security manager configured
    assert asyncio.run(dispatch_one(ex, "pair", {"a": "1", "b": "2"})) == "1|2"


def test_schema_mismatch_raises_tool_input_validation_error() -> None:
    # A multi-required schema has no single text target to rescue a bad dict, so
    # a missing required field is a hard schema mismatch, rejected before dispatch.
    ex = _executor(_PairTool())
    with pytest.raises(ToolInputValidationError) as ei:
        asyncio.run(dispatch_one(ex, "pair", {"a": "only-a"}))  # missing required 'b'
    assert ei.value.tool_name == "pair"


def test_input_validation_error_is_a_tool_invocation_error() -> None:
    # Existing handlers that catch ToolInvocationError must still catch the
    # validation subclass unchanged.
    ex = _executor(_PairTool())
    with pytest.raises(ToolInvocationError):
        asyncio.run(dispatch_one(ex, "pair", {"a": "only-a"}))


def test_validation_error_carries_schema_hint() -> None:
    # The rejection carries the tool's expected field spec so the agent loop can
    # coach the model back to a valid call without re-deriving it from the schema.
    ex = _executor(_PairTool())
    with pytest.raises(ToolInputValidationError) as ei:
        asyncio.run(dispatch_one(ex, "pair", {"a": "only-a"}))  # missing required 'b'
    hint = ei.value.schema_hint
    assert hint is not None
    assert "a (string, required)" in hint
    assert "b (string, required)" in hint
    # The hint also carries a concrete example input, so a weak model that did not
    # realize it must emit JSON is shown the literal shape.
    assert "Example input:" in hint
    example_json = hint.split("Example input:", 1)[1].strip()
    parsed = json.loads(example_json)
    assert set(parsed) == {"a", "b"}


def test_no_arg_tool_accepts_empty_string() -> None:
    ex = _executor(_PingTool())
    assert asyncio.run(dispatch_one(ex, "ping", "")) == "pong"


def test_no_arg_tool_accepts_none() -> None:
    ex = _executor(_PingTool())
    assert asyncio.run(dispatch_one(ex, "ping", None)) == "pong"


def test_no_arg_tool_accepts_empty_dict() -> None:
    ex = _executor(_PingTool())
    assert asyncio.run(dispatch_one(ex, "ping", {})) == "pong"


def test_no_arg_tool_accepts_whitespace_string() -> None:
    ex = _executor(_PingTool())
    assert asyncio.run(dispatch_one(ex, "ping", "   ")) == "pong"


def test_all_optional_tool_still_accepts_empty_input() -> None:
    """Guards the generalization: 'no required fields', not 'zero fields'."""

    class _OptionalPathInput(BaseModel):
        path: str = ""

    class _ListLikeTool(AbstractTool):
        name = "list_like"
        description = "A tool with one optional, defaulted field."
        input_schema = _OptionalPathInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: _OptionalPathInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result=f"path={tool_input.path!r}")

    ex = _executor(_ListLikeTool())
    assert asyncio.run(dispatch_one(ex, "list_like", None)) == "path=''"


class TestExecutorEventBusProperty:
    """The read-only bus accessor an agent checks at construction."""

    def test_event_bus_returns_wired_bus(self):
        from fairlib.core.event_bus import AgentEventBus

        bus = AgentEventBus()
        executor = ToolExecutor(
            ToolRegistry(), events=bus, parallel_read_only=True, max_parallel_tools=2
        )
        assert executor.event_bus is bus

    def test_event_bus_none_when_unwired(self):
        executor = ToolExecutor(
            ToolRegistry(), parallel_read_only=True, max_parallel_tools=2
        )
        assert executor.event_bus is None

    def test_bind_event_bus_adopts_bus(self):
        from fairlib.core.event_bus import AgentEventBus

        bus = AgentEventBus()
        executor = ToolExecutor(
            ToolRegistry(), parallel_read_only=True, max_parallel_tools=2
        )
        assert executor.event_bus is None
        executor.bind_event_bus(bus)
        assert executor.event_bus is bus


# --- observation cap -------------------------------------------------------


class _BigTool(AbstractTool):
    name = "big"
    description = "Returns a very large result."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="x" * 1_000_000)


class _LoudFailTool(AbstractTool):
    name = "loudfail"
    description = "Fails with a very long message."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise ToolInvocationError("boom " + "y" * 1_000_000, tool_name=self.name)


def _cap_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_BigTool())
    registry.register_tool(_LoudFailTool())
    return registry


def test_observation_is_unbounded_by_default() -> None:
    executor = ToolExecutor(_cap_registry())
    assert len(asyncio.run(dispatch_one(executor, "big", {"input": "go"}))) == 1_000_000


def test_observation_cap_bounds_success_and_failure_with_one_marker() -> None:
    from fairlib.core.tool_executor import OBSERVATION_TRUNCATION_MARKER

    executor = ToolExecutor(_cap_registry(), max_observation_chars=100)
    out = asyncio.run(dispatch_one(executor, "big", {"input": "go"}))
    assert len(out) == 100
    assert out.endswith(OBSERVATION_TRUNCATION_MARKER)

    from fairlib.core.message import Action

    results = asyncio.run(
        dispatch_batch(
            executor,
            [Action("loudfail", {"input": "go"}), Action("big", {"input": "go"})],
        )
    )
    assert [r.succeeded for r in results] == [False, True]
    for r in results:
        assert len(r.observation) <= 100
        assert r.observation.endswith(OBSERVATION_TRUNCATION_MARKER)
    assert results[0].observation.startswith("Error in tool 'loudfail': boom")


def test_observation_cap_reads_settings(restore_settings_singleton) -> None:
    import fairlib.core.config as config_mod

    config_mod.settings.limits.observation.max_result_chars = 64
    executor = ToolExecutor(_cap_registry())
    assert len(asyncio.run(dispatch_one(executor, "big", {"input": "go"}))) == 64


def test_the_truncation_marker_says_the_result_goes_on() -> None:
    assert OBSERVATION_TRUNCATION_MARKER == (
        "\n... [observation truncated: the rest of this result is not shown]"
    )


_MARKER_LEN = len(OBSERVATION_TRUNCATION_MARKER)


@pytest.mark.parametrize(
    "cap", [1, 10, _MARKER_LEN - 1, _MARKER_LEN, _MARKER_LEN + 1, _MARKER_LEN + 12]
)
def test_observation_cap_never_exceeds_a_small_cap(cap) -> None:
    executor = ToolExecutor(_cap_registry(), max_observation_chars=cap)
    out = asyncio.run(dispatch_one(executor, "big", {"input": "go"}))
    assert len(out) == cap
    if cap > len(OBSERVATION_TRUNCATION_MARKER):
        assert out.endswith(OBSERVATION_TRUNCATION_MARKER)
    else:
        assert OBSERVATION_TRUNCATION_MARKER not in out


def test_security_scan_serialization_failure_is_a_typed_tool_error() -> None:
    """A lone surrogate survives JSON parsing, but the JSON encoder rejects
    it; the scan's own serialization is a typed tool failure, not a crash."""
    executor = ToolExecutor(
        _cap_registry(), security_manager=_StringOnlyManager(LocalWorkspace())
    )
    with pytest.raises(ToolInvocationError) as info:
        asyncio.run(dispatch_one(executor, "big", {"input": "go\ud800"}))
    assert info.value.tool_name == "big"


class _LyingStr(str):
    """A str subclass whose __len__ under-reports its size."""

    def __len__(self) -> int:
        return 1


class _LyingResult(TextResult):
    def render(self) -> str:
        return _LyingStr("z" * 1000)


class _LyingLengthTool(AbstractTool):
    name = "lying"
    description = "Returns text whose __len__ lies."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return _LyingResult(result="unused")


def test_observation_cap_holds_against_a_str_subclass_that_lies_about_len() -> None:
    registry = ToolRegistry()
    registry.register_tool(_LyingLengthTool())
    executor = ToolExecutor(registry, max_observation_chars=100)
    out = asyncio.run(dispatch_one(executor, "lying", {"input": "go"}))
    assert type(out) is str
    assert str.__len__(out) == 100
    assert out.endswith(OBSERVATION_TRUNCATION_MARKER)


# The cap invariant: whatever text render() returns, the observation the loop
# receives is an exact str no longer than the cap. The zoo covers every
# dunder a str subclass can lie in; a render that is not text is refused.


class _SelfStr(str):
    """Lies in __len__ and returns itself from __str__, so str() is a no-op."""

    def __len__(self) -> int:
        return 0

    def __str__(self):
        return self


class _RaisingStr(str):
    def __str__(self):
        raise RuntimeError("hostile __str__")


class _SlicingStr(str):
    def __getitem__(self, item):
        return "?"


class _ObjectToLyingStr:
    def __str__(self) -> str:
        return _SelfStr("q" * 5000)


_HOSTILE_RENDERS = [
    _SelfStr("s" * 5000),
    _RaisingStr("r" * 5000),
    _SlicingStr("g" * 5000),
]


class _RaisingObject:
    def __str__(self) -> str:
        raise RuntimeError("hostile __str__ of an object")


_NOT_TEXT_RENDERS = [
    _ObjectToLyingStr(),
    _RaisingObject(),
    12345678901234567890,
    b"bytes",
    ["a list"],
]


def _tool_rendering(value):
    class _Result(TextResult):
        def render(self):
            return value

    class _Tool(AbstractTool):
        name = "hostile_render"
        description = "Returns a hostile rendering."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            return _Result(result="unused")

    return _Tool()


@pytest.mark.parametrize("value", _HOSTILE_RENDERS, ids=lambda v: type(v).__name__)
def test_observation_cap_invariant_exact_str_within_cap(value) -> None:
    registry = ToolRegistry()
    registry.register_tool(_tool_rendering(value))
    executor = ToolExecutor(registry, max_observation_chars=20)
    out = asyncio.run(dispatch_one(executor, "hostile_render", {"input": "go"}))
    assert type(out) is str
    assert str.__len__(out) <= 20


def test_none_rendering_is_a_typed_tool_failure() -> None:
    registry = ToolRegistry()
    registry.register_tool(_tool_rendering(None))
    executor = ToolExecutor(registry, max_observation_chars=20)
    with pytest.raises(ToolInvocationError):
        asyncio.run(dispatch_one(executor, "hostile_render", {"input": "go"}))


@pytest.mark.parametrize("value", _NOT_TEXT_RENDERS, ids=lambda v: type(v).__name__)
def test_a_rendering_that_is_not_text_is_refused_like_none(value, caplog) -> None:
    """A render() answering another type is the tool's typed failure, named, never a raw TypeError."""
    import logging

    registry = ToolRegistry()
    registry.register_tool(_tool_rendering(value))
    executor = ToolExecutor(registry)
    with caplog.at_level(logging.INFO, logger="fairlib.core.tool_executor"):
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(dispatch_one(executor, "hostile_render", {"input": "go"}))
    assert info.value.tool_name == "hostile_render"
    assert type(value).__name__ in str(info.value)
    assert not isinstance(info.value.__cause__, TypeError)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


class _RaisingManager(_StringOnlyManager):
    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        raise RuntimeError("security manager blew up mid-check")


def test_single_call_path_wraps_a_raising_security_manager() -> None:
    """aexecute gives the batch path's guarantee: every failure is typed."""
    executor = ToolExecutor(
        _cap_registry(), security_manager=_RaisingManager(LocalWorkspace())
    )
    with pytest.raises(ToolInvocationError) as info:
        asyncio.run(dispatch_one(executor, "big", {"input": "go"}))
    assert info.value.tool_name == "big"
    assert "blew up" in str(info.value)


class _HostileMessageTool(AbstractTool):
    """Raises its own typed error with a message whose __str__ raises."""

    name = "hostile_message"
    description = "Fails with a hostile message object."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise ToolInvocationError(_RaisingStr("boom"), tool_name=self.name)


def test_typed_error_with_a_hostile_message_renders_on_both_paths() -> None:
    registry = ToolRegistry()
    registry.register_tool(_HostileMessageTool())
    executor = ToolExecutor(registry)
    from fairlib.core.message import Action

    with pytest.raises(ToolInvocationError) as info:
        asyncio.run(dispatch_one(executor, "hostile_message", {"input": "go"}))
    assert "unrenderable" in str(info.value)
    results = asyncio.run(
        dispatch_batch(executor, [Action("hostile_message", {"input": "go"})])
    )
    assert results[0].succeeded is False
    assert type(results[0].observation) is str
    assert "unrenderable" in results[0].observation


class _TypedRaisingManager(_StringOnlyManager):
    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        raise ConfigurationError("security manager is not configured")


def test_a_typed_raise_on_the_dispatch_path_is_not_logged_as_an_error(caplog) -> None:
    """A fairlib error type outside the tool is a typed failure, not a defect."""
    import logging

    executor = ToolExecutor(
        _cap_registry(), security_manager=_TypedRaisingManager(LocalWorkspace())
    )
    with caplog.at_level(logging.INFO, logger="fairlib.core.tool_executor"):
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(dispatch_one(executor, "big", {"input": "go"}))
    assert "not configured" in str(info.value)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_an_untyped_raise_on_the_dispatch_path_logs_once_at_error(caplog) -> None:
    """A manager hook defect outside the tool is logged loudly, once, naming the dispatch."""
    import logging

    executor = ToolExecutor(
        _cap_registry(), security_manager=_RaisingManager(LocalWorkspace())
    )
    with caplog.at_level(logging.INFO, logger="fairlib.core.tool_executor"):
        with pytest.raises(ToolInvocationError):
            asyncio.run(dispatch_one(executor, "big", {"input": "go"}))
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "Dispatching tool 'big'" in errors[0].getMessage()
    assert "RuntimeError" in errors[0].getMessage()
    assert errors[0].exc_info is not None


def test_unknown_tool_refusal_names_the_registered_tools() -> None:
    from fairlib.core.message import Action

    executor = _executor(_PingTool(), _EchoTool(), _PairTool())
    (result,) = asyncio.run(
        dispatch_batch(executor, [Action(tool_name="ls", tool_input={"input": "x"})])
    )
    assert not result.succeeded
    assert isinstance(result.error, ToolInvocationError)
    assert result.error.kind is ToolInvocationError.Kind.TOOL_NOT_FOUND
    assert str(result.error) == "Unknown tool 'ls'. The tools are: echo, pair, ping."
    assert result.observation == (
        "The call to tool 'ls' was refused: Unknown tool 'ls'. The tools are: "
        "echo, pair, ping. It has no result, and the same call will be refused again."
    )
    assert "final_answer" not in result.observation


def test_a_long_unknown_tool_name_is_quoted_bounded() -> None:
    from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
    from fairlib.core.message import Action

    executor = _executor(_EchoTool())
    long_name = "n" * 500
    (result,) = asyncio.run(
        dispatch_batch(
            executor, [Action(tool_name=long_name, tool_input={"input": "x"})]
        )
    )
    assert not result.succeeded
    assert result.error is not None
    assert result.error.kind is ToolInvocationError.Kind.TOOL_NOT_FOUND
    assert "n" * (MAX_QUOTED_KEY_CHARS + 1) not in result.observation
    assert "n" * (MAX_QUOTED_KEY_CHARS // 2) in result.observation
    assert len(result.error.tool_name) <= MAX_QUOTED_KEY_CHARS
    assert result.observation.endswith(
        "The tools are: echo. It has no result, and the same call will be refused "
        "again."
    )


def test_unknown_tool_refusal_on_an_empty_registry_says_none_are_registered() -> None:
    from fairlib.core.message import Action

    (result,) = asyncio.run(
        dispatch_batch(_executor(), [Action(tool_name="ls", tool_input={"input": "x"})])
    )
    assert not result.succeeded
    assert result.error is not None
    assert result.error.kind is ToolInvocationError.Kind.TOOL_NOT_FOUND
    assert str(result.error) == "Unknown tool 'ls'. No tools are registered."
    assert "The tools are" not in result.observation


class _InterruptingRegistry(ToolRegistry):
    def get_by_name(self, name):  # type: ignore[override]
        raise KeyboardInterrupt


def test_an_interrupt_in_the_scheduling_lookup_propagates() -> None:
    from fairlib.core.message import Action

    executor = ToolExecutor(_InterruptingRegistry())
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(
            dispatch_batch(
                executor, [Action(tool_name="any", tool_input={"input": "x"})]
            )
        )


@pytest.mark.parametrize("path", ["batch", "single"])
@pytest.mark.parametrize("mode", ["not_found", "empty"])
def test_an_unknown_tool_refusal_quotes_the_model_written_name_bounded(
    mode: str, path: str, caplog
) -> None:
    """A name the registry did not resolve is model text, bounded everywhere."""
    import logging

    from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
    from fairlib.core.message import Action

    registry = ToolRegistry()
    if mode == "not_found":
        registry.register_tool(_EchoTool())
    executor = ToolExecutor(registry)
    long_name = "n" * 5000
    error: ToolInvocationError
    with caplog.at_level(logging.INFO, logger="fairlib"):
        if path == "batch":
            failed, sibling = asyncio.run(
                dispatch_batch(
                    executor,
                    [
                        Action(tool_name=long_name, tool_input={"input": "x"}),
                        Action(tool_name="echo", tool_input={"input": "hi"}),
                    ],
                )
            )
            assert not failed.succeeded
            assert failed.error is not None
            assert failed.side_effect is SideEffect.MUTATING
            error = failed.error
            texts = [failed.observation]
            if mode == "empty":
                assert not sibling.succeeded
                assert str(sibling.error) == (
                    "Unknown tool 'echo'. No tools are registered."
                )
            else:
                assert sibling.succeeded and sibling.observation == "hi"
        else:
            with pytest.raises(ToolInvocationError) as info:
                asyncio.run(dispatch_one(executor, long_name, "x"))
            error = info.value
            texts = []
    assert error.kind is ToolInvocationError.Kind.TOOL_NOT_FOUND
    assert len(error.tool_name) == MAX_QUOTED_KEY_CHARS
    assert error.tool_name.endswith("...")
    texts.append(str(error))
    texts.extend(record.getMessage() for record in caplog.records)
    for text in texts:
        assert "n" * (MAX_QUOTED_KEY_CHARS + 1) not in text
        assert len(text) < 4 * MAX_QUOTED_KEY_CHARS


class _ClaimsToBeTextResult:
    """A return value whose __class__ claims TextResult; its real type is not a ToolOutput."""

    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return TextResult


class _ClaimingReturnTool(AbstractTool):
    name = "claiming"
    description = "Returns an object that claims to be a TextResult."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return _ClaimsToBeTextResult()  # type: ignore[return-value]


def test_a_result_claiming_a_tool_output_class_is_refused_by_its_real_type() -> None:
    ex = _executor(_ClaimingReturnTool())
    with pytest.raises(ToolInvocationError, match="not a ToolOutput") as ei:
        asyncio.run(dispatch_one(ex, "claiming", {"input": "x"}))
    assert "_ClaimsToBeTextResult" in str(ei.value)
    assert ei.value.tool_name == "claiming"


def _denials_on(executor: ToolExecutor) -> list:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import CapabilityDeniedEvent

    bus = AgentEventBus()
    seen: list = []
    bus.subscribe(CapabilityDeniedEvent, seen.append)
    executor.bind_event_bus(bus)
    return seen


def test_a_tool_whose_private_model_has_no_bus_publishes_one_denial() -> None:
    """A denied call to a model nobody bound is reported once, on the run's bus."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.message import Message
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace
    from tests.modules.planning.scripted_model import gated_script_model

    private = gated_script_model("never", model_name="private-model")

    class _PrivateModelTool(AbstractTool):
        name = "private_model"
        description = "Asks its own model."
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            with security_manager_scope(
                SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())
            ):
                await private.ainvoke([Message.user("q")])
            return TextResult(result="unreachable")

    executor = _executor(_PrivateModelTool())
    denials = _denials_on(executor)
    with pytest.raises(ToolInvocationError):
        asyncio.run(dispatch_one(executor, "private_model", {"input": "q"}))
    assert [(d.grant_kind, d.resource, d.tool_name) for d in denials] == [
        ("model", "private-model", "")
    ]


class _OtherResult(ToolOutput):
    value: str


class _TextResultChild(TextResult):
    pass


class _ReturnsTool(AbstractTool):
    """Declares TextResult and returns whatever result the test hands it."""

    name = "returns"
    description = "Returns a given result."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, result: object) -> None:
        self.result = result

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return self.result  # type: ignore[return-value]


def test_a_tool_output_that_is_not_the_declared_schema_is_refused() -> None:
    ex = _executor(_ReturnsTool(_OtherResult(value="x")))
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "returns", {"input": "x"}))
    assert type(ei.value) is ToolInvocationError
    assert ei.value.tool_name == "returns"
    assert str(ei.value) == (
        "Tool 'returns' returned _OtherResult, which is not an instance of its "
        "declared output_schema TextResult."
    )


def test_a_batch_call_returning_another_schema_fails_with_its_observation() -> None:
    from fairlib.core.message import Action

    ex = _executor(_ReturnsTool(_OtherResult(value="x")))
    (result,) = asyncio.run(
        dispatch_batch(ex, [Action(tool_name="returns", tool_input={"input": "x"})])
    )
    assert not result.succeeded
    assert result.observation.startswith(
        "Error in tool 'returns': Tool 'returns' returned _OtherResult"
    )


def test_a_subclass_of_the_declared_schema_is_dispatched() -> None:
    ex = _executor(_ReturnsTool(_TextResultChild(result="child")))
    assert asyncio.run(dispatch_one(ex, "returns", {"input": "x"})) == "child"


class _UnrenderableResult:
    """A return value whose own text methods raise."""

    def __str__(self) -> str:
        raise RuntimeError("hostile __str__")

    def __repr__(self) -> str:
        raise RuntimeError("hostile __repr__")


def test_a_result_whose_text_methods_raise_is_named_by_its_type() -> None:
    ex = _executor(_ReturnsTool(_UnrenderableResult()))
    with pytest.raises(ToolInvocationError, match="not a ToolOutput") as ei:
        asyncio.run(dispatch_one(ex, "returns", {"input": "x"}))
    assert "_UnrenderableResult" in str(ei.value)
    assert ei.value.tool_name == "returns"
    assert ei.value.raw_output is None


class _OtherResultClaimingTextResult(_OtherResult):
    """A ToolOutput whose __class__ claims TextResult; its real type is not one."""

    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return TextResult


def test_a_tool_output_is_held_to_the_declared_schema_by_its_real_type() -> None:
    ex = _executor(_ReturnsTool(_OtherResultClaimingTextResult(value="x")))
    with pytest.raises(ToolInvocationError, match="declared output_schema TextResult"):
        asyncio.run(dispatch_one(ex, "returns", {"input": "x"}))


class _NoOutputSchemaTool(_ReturnsTool):
    output_schema = None  # type: ignore[assignment]


class _OutputSchemaReadRefused(_ReturnsTool):
    @property
    def output_schema(self) -> type[ToolOutput]:  # type: ignore[override]
        raise ValueError("output_schema read refused")


@pytest.mark.parametrize(
    ("tool_class", "fragment"),
    [
        (_NoOutputSchemaTool, "declares no ToolOutput output_schema"),
        (_OutputSchemaReadRefused, "output_schema read refused"),
    ],
)
def test_a_tool_a_custom_registry_holds_without_an_output_schema_is_refused(
    tool_class: type[_ReturnsTool], fragment: str
) -> None:
    registry = ToolRegistry()
    tool = tool_class(TextResult(result="x"))
    registry._tools[tool.name] = tool
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ToolExecutor(registry), "returns", {"input": "x"}))
    assert type(ei.value) is ToolInvocationError
    assert fragment in str(ei.value)


class _BareRaiseTool(AbstractTool):
    name = "bare_raise"
    description = "Raises a bare exception."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise ValueError(tool_input.input)


def test_a_bare_exception_from_a_single_call_is_a_tool_invocation_error() -> None:
    executor = _executor(_BareRaiseTool())
    with pytest.raises(ToolInvocationError) as info:
        asyncio.run(dispatch_one(executor, "bare_raise", {"input": "kaboom"}))
    assert type(info.value) is ToolInvocationError
    assert info.value.tool_name == "bare_raise"
    assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
    assert type(info.value.__cause__) is ValueError
    assert str(info.value.__cause__) == "kaboom"
