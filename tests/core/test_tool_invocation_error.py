"""ToolInvocationError classify/retryable policy (capstone #5)."""

import asyncio

from fairlib.core.errors import ToolInputValidationError, ToolInvocationError


def test_classify_timeout_is_retryable() -> None:
    err = ToolInvocationError.classify(TimeoutError("timed out"), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.TIMEOUT
    assert err.retryable is True


def test_classify_connection_is_retryable() -> None:
    err = ToolInvocationError.classify(ConnectionError("refused"), tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.CONNECTION
    assert err.retryable is True


def test_classify_validation_not_retryable() -> None:
    validation = ToolInputValidationError(
        "bad input",
        tool_name="probe",
        schema_hint="x: str",
    )
    err = ToolInvocationError.classify(validation, tool_name="probe")
    assert err.kind is ToolInvocationError.Kind.VALIDATION
    assert err.retryable is False


def test_wrap_preserves_existing_tool_invocation_error() -> None:
    original = ToolInvocationError("fail", tool_name="t", kind=ToolInvocationError.Kind.UNKNOWN)
    wrapped = ToolInvocationError.wrap("t", original)
    assert wrapped is original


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
