# tests/core/test_tool_invocation_error.py
"""ToolInvocationError classify/retryable policy."""

import asyncio

import pytest
from pydantic import BaseModel, ValidationError

from fairlib.core.errors import (
    NetworkEgressDeniedError,
    ToolInputValidationError,
    ToolInvocationError,
)


def test_classify_timeout_is_retryable() -> None:
    err = ToolInvocationError.classify(TimeoutError("timed out"), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.TIMEOUT
    assert err.retryable is True


def test_classify_connection_is_retryable() -> None:
    err = ToolInvocationError.classify(ConnectionError("refused"), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.CONNECTION
    assert err.retryable is True


def test_classify_validation_not_retryable() -> None:
    class _NeedsStr(BaseModel):
        x: str

    validation = ValidationError.from_exception_data(
        "NeedsStr",
        [{"type": "missing", "loc": ("x",), "input": {}}],
    )
    err = ToolInvocationError.classify(validation, tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.VALIDATION
    assert err.retryable is False


def test_wrap_preserves_existing_tool_invocation_error() -> None:
    original = ToolInvocationError(
        "fail", tool_name="t", kind=ToolInvocationError.Kind.UNKNOWN
    )
    wrapped = ToolInvocationError.wrap("t", original)
    assert wrapped is original


def test_wrap_relabels_tool_name_on_inner_tool_invocation_error() -> None:
    inner = ToolInvocationError(
        "inner fail",
        tool_name="inner_tool",
        kind=ToolInvocationError.Kind.TIMEOUT,
        retryable=True,
        retry_after=1.5,
    )
    wrapped = ToolInvocationError.wrap("outer_tool", inner)
    assert wrapped is not inner
    assert wrapped.tool_name == "outer_tool"
    assert wrapped.kind is ToolInvocationError.Kind.TIMEOUT
    assert wrapped.retryable is True
    assert wrapped.retry_after == 1.5


def test_wrap_preserves_network_egress_denied_subclass() -> None:
    inner = NetworkEgressDeniedError(
        "denied",
        host="plc.local",
        port=502,
        tool_name="inner_tool",
    )
    wrapped = ToolInvocationError.wrap("outer_tool", inner)
    assert isinstance(wrapped, NetworkEgressDeniedError)
    assert wrapped.tool_name == "outer_tool"
    assert wrapped.host == "plc.local"
    assert wrapped.port == 502


def test_wrap_preserves_validation_subclass_schema_hint() -> None:
    inner = ToolInputValidationError(
        "bad",
        tool_name="inner_tool",
        schema_hint="x: str",
    )
    wrapped = ToolInvocationError.wrap("outer_tool", inner)
    assert isinstance(wrapped, ToolInputValidationError)
    assert wrapped.tool_name == "outer_tool"
    assert wrapped.schema_hint == "x: str"


def test_network_egress_denied_classify_does_not_raise() -> None:
    err = NetworkEgressDeniedError.classify(ValueError("x"), tool_name="probe")
    assert isinstance(err, ToolInvocationError)
    assert err.tool_name == "probe"


def test_validation_error_classify_delegates_to_base() -> None:
    err = ToolInputValidationError.classify(
        TimeoutError("timed out"), tool_name="probe"
    )
    assert type(err) is ToolInvocationError
    assert not isinstance(err, ToolInputValidationError)
    assert err.kind is ToolInvocationError.Kind.TIMEOUT
    assert err.retryable is True


def test_egress_policy_denied_classifies_as_egress_denied() -> None:
    from fairlib.core.errors import EgressPolicyDeniedError

    err = ToolInvocationError.classify(
        EgressPolicyDeniedError("denied", host="plc.local", port=502),
        tool_name="probe",
    )
    assert isinstance(err, NetworkEgressDeniedError)
    assert err.kind is ToolInvocationError.Kind.EGRESS_DENIED
    assert err.host == "plc.local"
    assert err.port == 502


def test_classify_file_not_found_not_retryable() -> None:
    err = ToolInvocationError.classify(FileNotFoundError("missing"), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.UNKNOWN
    assert err.retryable is False


def test_classify_relabels_existing_tool_invocation_error() -> None:
    inner = ToolInvocationError(
        "fail", tool_name="inner", kind=ToolInvocationError.Kind.UNKNOWN
    )
    relabeled = ToolInvocationError.classify(inner, tool_name="outer")
    assert relabeled.tool_name == "outer"


def test_classify_httpx_429_is_rate_limit_with_retry_after() -> None:
    import httpx

    request = httpx.Request("GET", "https://api.example.com")
    response = httpx.Response(429, request=request, headers={"Retry-After": "7"})
    err = ToolInvocationError.classify(
        httpx.HTTPStatusError("rate limited", request=request, response=response),
        tool_name="probe",
    )
    assert err.kind is ToolInvocationError.Kind.RATE_LIMIT
    assert err.retryable is True
    assert err.retry_after == 7.0


def test_asyncio_timeout_classified() -> None:
    err = ToolInvocationError.classify(asyncio.TimeoutError(), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.TIMEOUT


def test_classify_httpx_timeout_is_retryable() -> None:
    import httpx

    err = ToolInvocationError.classify(
        httpx.TimeoutException("timed out"), tool_name="probe"
    )
    assert err.kind is ToolInvocationError.Kind.TIMEOUT
    assert err.retryable is True


def test_classify_httpx_transport_is_retryable() -> None:
    import httpx

    err = ToolInvocationError.classify(httpx.ConnectError("refused"), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.CONNECTION
    assert err.retryable is True


def test_resource_exhausted_kind_value_and_policy() -> None:
    kind = ToolInvocationError.Kind.RESOURCE_EXHAUSTED
    assert kind.value == "resource_exhausted"
    assert kind not in ToolInvocationError._RETRYABLE_KINDS
    err = ToolInvocationError("stopped", tool_name="probe", kind=kind)
    assert err.retryable is False


def test_resource_bound_exceeded_carries_the_bound_and_the_limit() -> None:
    from fairlib.core.errors import FairlibError, ResourceBoundExceededError
    from fairlib.core.sandbox import Bound

    err = ResourceBoundExceededError(
        "wall clock bound of 10.0 seconds reached", bound=Bound.WALL, limit=10.0
    )
    assert isinstance(err, FairlibError)
    assert not isinstance(err, ToolInvocationError)
    assert err.bound is Bound.WALL
    assert err.limit == 10.0
    assert "10.0 seconds" in str(err)


def test_resource_bound_exceeded_classifies_as_resource_exhausted() -> None:
    from fairlib.core.errors import ResourceBoundExceededError, ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    err = ToolInvocationError.classify(
        ResourceBoundExceededError(
            "address space bound of 1024 bytes reached", bound=Bound.MEMORY, limit=1024
        ),
        tool_name="advanced_calculus_tool",
    )
    assert type(err) is ResourceExhaustedError
    assert err.bound is Bound.MEMORY
    assert err.tool_name == "advanced_calculus_tool"
    assert err.kind is ToolInvocationError.Kind.RESOURCE_EXHAUSTED
    assert err.retryable is False
    assert err.retry_after is None
    assert "address space bound of 1024 bytes reached" in str(err)


def test_wrap_maps_a_resource_bound_to_the_tool_side_error() -> None:
    from fairlib.core.errors import ResourceBoundExceededError, ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    err = ToolInvocationError.wrap(
        "probe", ResourceBoundExceededError("cpu", bound=Bound.CPU, limit=8.0)
    )
    assert type(err) is ResourceExhaustedError
    assert err.bound is Bound.CPU
    assert err.tool_name == "probe"


def test_a_wall_overrun_is_resource_exhausted_not_a_timeout() -> None:
    from fairlib.core.errors import ResourceBoundExceededError
    from fairlib.core.sandbox import Bound

    err = ToolInvocationError.classify(
        ResourceBoundExceededError("wall", bound=Bound.WALL, limit=1.0),
        tool_name="probe",
    )
    assert err.kind is not ToolInvocationError.Kind.TIMEOUT
    assert err.retryable is False


def test_resource_exhausted_is_fixed_to_its_kind_and_not_retryable() -> None:
    from fairlib.core.errors import ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    err = ResourceExhaustedError("stopped", bound=Bound.OUTPUT)
    assert isinstance(err, ToolInvocationError)
    assert err.tool_name == ""
    assert err.kind is ToolInvocationError.Kind.RESOURCE_EXHAUSTED
    assert err.retryable is False


def test_wrap_preserves_resource_exhausted_subclass_and_bound() -> None:
    from fairlib.core.errors import ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    inner = ResourceExhaustedError("stopped", bound=Bound.CPU, tool_name="inner_tool")
    assert inner.with_tool_name("inner_tool") is inner
    wrapped = ToolInvocationError.wrap("outer_tool", inner)
    assert type(wrapped) is ResourceExhaustedError
    assert wrapped.tool_name == "outer_tool"
    assert wrapped.bound is Bound.CPU
    assert wrapped.kind is ToolInvocationError.Kind.RESOURCE_EXHAUSTED
    assert wrapped.retryable is False
    assert str(wrapped) == "stopped"


def test_resource_exhausted_classify_and_wrap_delegate_to_the_base() -> None:
    from fairlib.core.errors import ResourceExhaustedError

    err = ResourceExhaustedError.classify(TimeoutError("timed out"), tool_name="probe")
    assert type(err) is ToolInvocationError
    assert err.kind is ToolInvocationError.Kind.TIMEOUT
    wrapped = ResourceExhaustedError.wrap("probe", ConnectionError("refused"))
    assert type(wrapped) is ToolInvocationError
    assert wrapped.kind is ToolInvocationError.Kind.CONNECTION


def test_resource_exhausted_observation_names_the_bound() -> None:
    from fairlib.core.errors import ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    for bound in Bound:
        err = ResourceExhaustedError(
            "the run was stopped", bound=bound, tool_name="advanced_calculus_tool"
        )
        text = err.failure_text()
        assert text.startswith(
            "Error in tool 'advanced_calculus_tool': the run was stopped"
        )
        assert f"'{bound.value}'" in text.splitlines()[-1]
        assert "resource bound" in text.splitlines()[-1]


def test_sandbox_unavailable_carries_required_and_available() -> None:
    from fairlib.core.errors import ConfigurationError, SandboxUnavailableError
    from fairlib.core.sandbox import IsolationLevel

    err = SandboxUnavailableError(
        "isolation is not available on this platform",
        required=IsolationLevel.ISOLATED,
        available=[IsolationLevel.BOUNDED],
    )
    assert isinstance(err, ConfigurationError)
    assert err.required is IsolationLevel.ISOLATED
    assert err.available == frozenset({IsolationLevel.BOUNDED})
    assert type(err.available) is frozenset
    nothing = SandboxUnavailableError("no child", required=IsolationLevel.BOUNDED)
    assert nothing.available == frozenset()


def test_a_sandbox_worker_error_classifies_as_a_failed_sandbox() -> None:
    from fairlib.core.errors import FairlibError, SandboxWorkerError

    inner = SandboxWorkerError("the worker sent no reply")
    assert isinstance(inner, FairlibError)
    err = ToolInvocationError.classify(inner, tool_name="probe")
    assert type(err) is ToolInvocationError
    assert err.kind is ToolInvocationError.Kind.SANDBOX_FAILED
    assert err.retryable is False


@pytest.mark.parametrize("bound", ["wall", None, 1, ("wall",)])
def test_a_bound_that_is_no_bound_member_is_refused_at_construction(bound) -> None:
    from fairlib.core.errors import (
        ConfigurationError,
        ResourceBoundExceededError,
        ResourceExhaustedError,
    )

    with pytest.raises(ConfigurationError, match="Bound member"):
        ResourceBoundExceededError("stopped", bound=bound, limit=1.0)
    with pytest.raises(ConfigurationError, match="Bound member"):
        ResourceExhaustedError("stopped", bound=bound)


def test_resource_exhausted_limit_defaults_to_zero() -> None:
    from fairlib.core.errors import ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    err = ResourceExhaustedError("stopped", bound=Bound.WALL)
    assert err.limit == 0.0
    assert ResourceExhaustedError("stopped", bound=Bound.WALL, limit=2.5).limit == 2.5


def test_classify_forwards_the_limit_from_the_manager_side_error() -> None:
    from fairlib.core.errors import ResourceBoundExceededError, ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    err = ToolInvocationError.classify(
        ResourceBoundExceededError("memory", bound=Bound.MEMORY, limit=1 << 28),
        tool_name="probe",
    )
    assert type(err) is ResourceExhaustedError
    assert err.bound is Bound.MEMORY
    assert err.limit == 1 << 28
    wrapped = ToolInvocationError.wrap(
        "probe", ResourceBoundExceededError("wall", bound=Bound.WALL, limit=3.0)
    )
    assert type(wrapped) is ResourceExhaustedError
    assert wrapped.limit == 3.0


def test_with_tool_name_keeps_the_limit() -> None:
    from fairlib.core.errors import ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    inner = ResourceExhaustedError(
        "stopped", bound=Bound.CPU, limit=8.0, tool_name="inner_tool"
    )
    relabeled = inner.with_tool_name("outer_tool")
    assert relabeled is not inner
    assert relabeled.tool_name == "outer_tool"
    assert relabeled.bound is Bound.CPU
    assert relabeled.limit == 8.0
    wrapped = ToolInvocationError.wrap("outer_tool", inner)
    assert isinstance(wrapped, ResourceExhaustedError)
    assert wrapped.limit == 8.0


def test_sandbox_errors_are_exported_from_the_package() -> None:
    import fairlib
    import fairlib.core.errors as errors_mod

    for name in (
        "ResourceBoundExceededError",
        "ResourceExhaustedError",
        "SandboxUnavailableError",
        "SandboxWorkerError",
    ):
        assert name in fairlib.__all__
        assert name in errors_mod.__all__
        assert getattr(fairlib, name) is getattr(errors_mod, name)


def test_classify_keeps_a_model_failure_kind_the_tool_kinds_name() -> None:
    """Four model kinds keep their name; every other one is UNKNOWN, each with its own retryability."""
    from fairlib.core.errors import DegradedResponse

    named = {
        DegradedResponse.Kind.RATE_LIMIT: ToolInvocationError.Kind.RATE_LIMIT,
        DegradedResponse.Kind.TIMEOUT: ToolInvocationError.Kind.TIMEOUT,
        DegradedResponse.Kind.CONNECTION: ToolInvocationError.Kind.CONNECTION,
        DegradedResponse.Kind.RESOURCE_EXHAUSTED: (
            ToolInvocationError.Kind.RESOURCE_EXHAUSTED
        ),
    }
    for model_kind in DegradedResponse.Kind:
        degraded = DegradedResponse.for_kind(model_kind, "model failed")
        err = ToolInvocationError.classify(degraded, tool_name="grader")
        expected = named.get(model_kind, ToolInvocationError.Kind.UNKNOWN)
        assert type(err) is ToolInvocationError, model_kind
        assert err.kind is expected, model_kind
        assert err.retryable is degraded.retryable, model_kind
        assert err.tool_name == "grader"
    server = ToolInvocationError.classify(
        DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "5xx"),
        tool_name="grader",
    )
    assert (server.kind, server.retryable) == (ToolInvocationError.Kind.UNKNOWN, True)


def test_wrap_copies_a_degraded_response_back_off() -> None:
    from fairlib.core.errors import DegradedResponse

    degraded = DegradedResponse.for_kind(
        DegradedResponse.Kind.TIMEOUT, "slow", retry_after=2.5
    )

    err = ToolInvocationError.wrap("grader", degraded)

    assert (err.kind, err.retryable, err.retry_after) == (
        ToolInvocationError.Kind.TIMEOUT,
        True,
        2.5,
    )
    assert err.raw_output == "slow"


def test_classify_carries_the_partial_output_and_never_into_the_text():
    from fairlib.core.errors import ResourceBoundExceededError, ResourceExhaustedError
    from fairlib.core.sandbox import Bound

    class _Loud(str):
        def __str__(self) -> str:
            return "loud"

    tripped = ResourceBoundExceededError(
        "the wall", bound=Bound.WALL, limit=1.0, stdout=_Loud("out"), stderr=None
    )
    assert type(tripped.stdout) is str and tripped.stdout == "out"
    assert tripped.stderr is None
    classified = ToolInvocationError.classify(tripped, tool_name="t")
    assert type(classified) is ResourceExhaustedError
    assert (classified.stdout, classified.stderr) == ("out", None)
    assert "out" not in str(classified)
    renamed = classified.with_tool_name("u")
    assert (renamed.stdout, renamed.stderr) == ("out", None)
    wide = ResourceBoundExceededError(
        "the output", bound=Bound.OUTPUT, limit=8.0, stdout="y" * 64, output_bytes=8
    )
    assert wide.stdout == "yyyyy..."


def test_a_partial_output_whose_str_raises_reads_as_a_fixed_word() -> None:
    from fairlib.core.errors import ResourceBoundExceededError
    from fairlib.core.sandbox import Bound

    class _Hostile:
        def __str__(self) -> str:
            raise RuntimeError("str refused")

        __repr__ = __str__

    err = ResourceBoundExceededError(
        "cpu",
        bound=Bound.CPU,
        limit=1.0,
        stdout=_Hostile(),  # pyright: ignore[reportArgumentType]
        stderr="tail",
    )
    assert err.stdout == "<unrenderable _Hostile>"
    assert err.stderr == "tail"
