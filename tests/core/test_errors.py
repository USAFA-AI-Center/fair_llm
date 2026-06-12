"""Tests for the typed error hierarchy in fairlib.core.errors."""

import pytest

from fairlib import (
    AdapterError,
    EventBusError,
    FairlibError,
    MaxStepsExceeded,
    PlannerParseError,
    ToolInvocationError,
    ValidatorError,
    ValidatorRejectedError,
)


class TestErrorHierarchy:
    def test_all_inherit_from_fairliberror(self):
        for cls in (AdapterError, ToolInvocationError, MaxStepsExceeded, EventBusError):
            assert issubclass(cls, FairlibError)

    def test_planner_parse_error_is_fairliberror_not_value_error(self):
        # Clean taxonomy: typed errors are FairlibError only. The v0.3.x
        # ValueError mixin (legacy "except ValueError" compat) was removed.
        assert issubclass(PlannerParseError, FairlibError)
        assert not issubclass(PlannerParseError, ValueError)

    def test_fairliberror_is_catchable(self):
        try:
            raise AdapterError("boom")
        except FairlibError:
            pass
        try:
            raise ToolInvocationError("boom", tool_name="t")
        except FairlibError:
            pass
        try:
            raise MaxStepsExceeded(5)
        except FairlibError:
            pass


class TestPlannerParseErrorRawOutput:
    def test_raw_output_defaults_to_none(self):
        e = PlannerParseError("oops")
        assert e.raw_output is None

    def test_raw_output_is_preserved(self):
        e = PlannerParseError("oops", raw_output="the raw LLM text")
        assert e.raw_output == "the raw LLM text"


class TestAdapterError:
    def test_attributes(self):
        e = AdapterError("fail", raw_output="junk", provider="openai")
        assert str(e) == "fail"
        assert e.raw_output == "junk"
        assert e.provider == "openai"

    def test_provider_and_raw_optional(self):
        e = AdapterError("fail")
        assert e.raw_output is None
        assert e.provider is None

    def test_from_cause(self):
        try:
            try:
                raise RuntimeError("root")
            except RuntimeError as rc:
                raise AdapterError("wrap", provider="p") from rc
        except AdapterError as e:
            assert isinstance(e.__cause__, RuntimeError)


class TestToolInvocationError:
    def test_required_tool_name(self):
        e = ToolInvocationError("fail", tool_name="safe_calculator")
        assert e.tool_name == "safe_calculator"
        assert e.raw_output is None

    def test_raw_output_preserved(self):
        e = ToolInvocationError("fail", tool_name="t", raw_output="trace")
        assert e.raw_output == "trace"


class TestMaxStepsExceeded:
    def test_default_message_mentions_max_steps(self):
        e = MaxStepsExceeded(7)
        assert "7" in str(e)
        assert e.max_steps == 7
        assert e.partial_history is None

    def test_partial_history_preserved(self):
        history = [1, 2, 3]
        e = MaxStepsExceeded(3, partial_history=history)
        assert e.partial_history is history


class TestValidatorRejectedError:
    """Raised when arun(validator=) exhausts max_retries with all
    attempts rejected. Carries diagnostic context so callers can drive a
    fallback informed by the actual final attempt.
    """

    def test_attributes_preserved(self):
        e = ValidatorRejectedError(
            last_response="the third attempt response",
            last_feedback="still contains the answer",
            attempt_count=3,
        )
        assert e.last_response == "the third attempt response"
        assert e.last_feedback == "still contains the answer"
        assert e.attempt_count == 3

    def test_message_carries_attempt_count_and_feedback(self):
        e = ValidatorRejectedError(
            last_response="r",
            last_feedback="bad reason",
            attempt_count=2,
        )
        assert "2" in str(e)
        assert "bad reason" in str(e)

    def test_inherits_from_fairlib_error(self):
        assert issubclass(ValidatorRejectedError, FairlibError)

    def test_catchable_as_fairliberror(self):
        with pytest.raises(FairlibError):
            raise ValidatorRejectedError(
                last_response="r",
                last_feedback="f",
                attempt_count=1,
            )

    def test_does_not_subclass_value_error(self):
        # MaxStepsExceeded does not subclass ValueError; ValidatorRejectedError
        # follows the same precedent (the dual-inheritance pattern is reserved
        # for taxonomy migration cases like PlannerParseError).
        assert not issubclass(ValidatorRejectedError, ValueError)


class TestValidatorError:
    """Raised when the consumer-supplied validator itself raises.

    The original cause is preserved on __cause__ via raise-from. The
    framework aborts the retry loop without further attempts.
    """

    def test_inherits_from_fairlib_error(self):
        assert issubclass(ValidatorError, FairlibError)

    def test_catchable_as_fairliberror(self):
        with pytest.raises(FairlibError):
            raise ValidatorError("validator raised", attempt=1)

    def test_preserves_cause_via_raise_from(self):
        try:
            try:
                raise RuntimeError("inner explosion")
            except RuntimeError as inner:
                raise ValidatorError("validator failed", attempt=2) from inner
        except ValidatorError as e:
            assert isinstance(e.__cause__, RuntimeError)
            assert str(e.__cause__) == "inner explosion"

    def test_does_not_subclass_value_error(self):
        assert not issubclass(ValidatorError, ValueError)

    def test_carries_attempt_attribute(self):
        err = ValidatorError("validator raised on retry 2", attempt=2)
        assert err.attempt == 2

    def test_attempt_is_keyword_only(self):
        with pytest.raises(TypeError):
            ValidatorError("validator raised", 1)  # type: ignore[misc]
