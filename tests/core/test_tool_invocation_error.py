"""ToolInvocationError classify/retryable policy."""

import asyncio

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
