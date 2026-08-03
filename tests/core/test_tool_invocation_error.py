"""ToolInvocationError classify/retryable policy."""

import asyncio

from pydantic import BaseModel, ValidationError

from fairlib.core.errors import ToolInvocationError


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
    original = ToolInvocationError("fail", tool_name="t", kind=ToolInvocationError.Kind.UNKNOWN)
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


def test_classify_file_not_found_not_retryable() -> None:
    err = ToolInvocationError.classify(FileNotFoundError("missing"), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.UNKNOWN
    assert err.retryable is False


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

    err = ToolInvocationError.classify(
        httpx.ConnectError("refused"), tool_name="probe"
    )
    assert err.kind is ToolInvocationError.Kind.CONNECTION
    assert err.retryable is True
