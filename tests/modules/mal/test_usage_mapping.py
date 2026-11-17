# tests/modules/mal/test_usage_mapping.py
"""Provider usage blocks map onto Usage with drop-not-coerce reads and the shared overflow sentinel."""

from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import pytest

from fairlib.core.message import DoneReason, Usage
from fairlib.modules.mal.usage_mapping import (
    GEMINI_FINISH_REASONS,
    build_usage,
    finished_usage,
    stream_partial_usage,
    usage_from_anthropic_response,
    usage_from_gemini_response,
    usage_from_local_counts,
    usage_from_ollama_json,
    usage_from_openai_json,
    usage_from_openai_response,
)


class TestOpenAI:
    def test_sdk_object_maps_counts_finish_reason_and_model(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
            choices=[SimpleNamespace(finish_reason="length")],
            model="gpt-x",
        )
        usage = usage_from_openai_response(response)
        assert usage == Usage(
            prompt_tokens=12,
            completion_tokens=4,
            model="gpt-x",
            done_reason=DoneReason.LENGTH,
            raw_done_reason="length",
        )

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("stop", DoneReason.STOP),
            ("tool_calls", DoneReason.TOOL_CALLS),
            ("function_call", DoneReason.TOOL_CALLS),
            ("content_filter", DoneReason.CONTENT_FILTER),
            ("something_new", DoneReason.OTHER),
        ],
    )
    def test_finish_reason_vocabulary(self, raw, expected):
        response = SimpleNamespace(
            usage=None, choices=[SimpleNamespace(finish_reason=raw)], model=None
        )
        usage = usage_from_openai_response(response)
        assert usage is not None
        assert usage.done_reason is expected
        assert usage.raw_done_reason == raw

    def test_a_bare_mock_response_maps_to_none_not_mock_attributes(self):
        # A MagicMock hands back a MagicMock for every attribute; nothing
        # of the wrong type may reach a Usage slot.
        assert usage_from_openai_response(MagicMock()) is None

    def test_json_body_maps_the_same_fields(self):
        body = {
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "model": "lb-model",
        }
        usage = usage_from_openai_json(body)
        assert usage is not None
        assert usage.prompt_tokens == 7
        assert usage.completion_tokens == 3
        assert usage.model == "lb-model"
        assert usage.done_reason is DoneReason.STOP

    @pytest.mark.parametrize("body", [None, [], "usage", 7, {"choices": "x"}])
    def test_a_non_dict_or_shapeless_body_maps_to_none(self, body):
        assert usage_from_openai_json(body) is None


class TestAnthropic:
    def test_sdk_object_maps_input_output_and_stop_reason(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(input_tokens=20, output_tokens=5),
            stop_reason="max_tokens",
            model="claude-x",
        )
        usage = usage_from_anthropic_response(response)
        assert usage is not None
        assert usage.prompt_tokens == 20
        assert usage.completion_tokens == 5
        assert usage.model == "claude-x"
        assert usage.done_reason is DoneReason.LENGTH
        assert usage.raw_done_reason == "max_tokens"

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("end_turn", DoneReason.STOP),
            ("stop_sequence", DoneReason.STOP),
            ("tool_use", DoneReason.TOOL_CALLS),
            ("refusal", DoneReason.CONTENT_FILTER),
            ("pause_turn", DoneReason.OTHER),
        ],
    )
    def test_stop_reason_vocabulary(self, raw, expected):
        response = SimpleNamespace(usage=None, stop_reason=raw, model=None)
        usage = usage_from_anthropic_response(response)
        assert usage is not None
        assert usage.done_reason is expected

    def test_a_bare_mock_response_maps_to_none(self):
        assert usage_from_anthropic_response(MagicMock()) is None


class TestGemini:
    def _response(self, finish: str = "MAX_TOKENS", thoughts: Optional[int] = 4):
        return SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=3,
                candidates_token_count=1,
                thoughts_token_count=thoughts,
            ),
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value=finish))],
            model_version="gemini-test",
        )

    def test_sdk_object_maps_counts_finish_reason_and_model(self):
        usage = usage_from_gemini_response(self._response())
        assert usage == Usage(
            prompt_tokens=3,
            completion_tokens=5,
            total_duration_ms=None,
            model="gemini-test",
            done_reason=DoneReason.LENGTH,
            raw_done_reason="MAX_TOKENS",
        )

    def test_thinking_tokens_absent_leaves_the_candidate_count(self):
        usage = usage_from_gemini_response(self._response(thoughts=None))
        assert usage is not None
        assert usage.completion_tokens == 1

    def test_a_hostile_token_count_subclass_never_runs_its_operators(self):
        """An int subclass reaching the mapper is summed from its base value."""

        class _Exploding(int):
            def __add__(self, other):
                raise RuntimeError("hostile add")

            def __radd__(self, other):
                raise RuntimeError("hostile radd")

            def __bool__(self):
                raise RuntimeError("hostile bool")

        response = self._response()
        response.usage_metadata.candidates_token_count = _Exploding(1)
        response.usage_metadata.thoughts_token_count = _Exploding(4)
        usage = usage_from_gemini_response(response)
        assert usage is not None
        assert usage.completion_tokens == 5

    def test_a_token_count_subclass_lying_about_addition_is_not_believed(self):
        class _Lying(int):
            def __add__(self, other):  # pyright: ignore[reportIncompatibleMethodOverride]
                return "not a number"

        response = self._response()
        response.usage_metadata.candidates_token_count = _Lying(1)
        usage = usage_from_gemini_response(response)
        assert usage is not None
        assert usage.completion_tokens == 5

    def test_a_plain_string_finish_reason_is_read_as_it_is(self):
        response = self._response()
        response.candidates[0].finish_reason = "STOP"
        usage = usage_from_gemini_response(response)
        assert usage is not None
        assert usage.done_reason is DoneReason.STOP

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("STOP", DoneReason.STOP),
            ("MAX_TOKENS", DoneReason.LENGTH),
            ("SAFETY", DoneReason.CONTENT_FILTER),
            ("RECITATION", DoneReason.CONTENT_FILTER),
            ("PROHIBITED_CONTENT", DoneReason.CONTENT_FILTER),
            ("SPII", DoneReason.CONTENT_FILTER),
            ("MALFORMED_FUNCTION_CALL", DoneReason.OTHER),
            ("LANGUAGE", DoneReason.OTHER),
        ],
    )
    def test_finish_reason_vocabulary(self, raw, expected):
        assert GEMINI_FINISH_REASONS.get(raw, DoneReason.OTHER) is expected
        usage = usage_from_gemini_response(self._response(finish=raw))
        assert usage is not None
        assert usage.done_reason is expected

    def test_a_bare_mock_response_maps_to_none(self):
        assert usage_from_gemini_response(MagicMock()) is None

    def test_no_candidates_leaves_no_stop_reason(self):
        response = self._response()
        response.candidates = []
        usage = usage_from_gemini_response(response)
        assert usage is not None
        assert usage.done_reason is None and usage.raw_done_reason is None


class TestOllama:
    def test_nanoseconds_become_milliseconds(self):
        usage = usage_from_ollama_json(
            {
                "prompt_eval_count": 9,
                "eval_count": 2,
                "total_duration": 3_000_000,
                "done_reason": "length",
                "model": "llama",
            }
        )
        assert usage is not None
        assert usage.total_duration_ms == 3.0
        assert usage.done_reason is DoneReason.LENGTH
        assert usage.prompt_tokens == 9

    def test_hostile_fields_are_dropped_not_raised(self):
        usage = usage_from_ollama_json(
            {"prompt_eval_count": "9", "eval_count": True, "total_duration": [1]}
        )
        assert usage is None

    def test_all_absent_is_none(self):
        assert usage_from_ollama_json({"message": {"content": "x"}}) is None


class TestLocalCounts:
    def test_budget_hit_is_length(self):
        usage = usage_from_local_counts(
            prompt_tokens=10, completion_tokens=8, max_new_tokens=8, model="local"
        )
        assert usage is not None
        assert usage.done_reason is DoneReason.LENGTH
        assert usage.raw_done_reason == "length"
        assert usage.completion_tokens == 8

    def test_under_budget_is_stop(self):
        usage = usage_from_local_counts(
            prompt_tokens=10, completion_tokens=3, max_new_tokens=8, model="local"
        )
        assert usage is not None
        assert usage.done_reason is DoneReason.STOP

    def test_no_budget_is_stop(self):
        usage = usage_from_local_counts(
            prompt_tokens=1, completion_tokens=1, max_new_tokens=None, model="local"
        )
        assert usage is not None
        assert usage.done_reason is DoneReason.STOP

    def test_no_counts_leave_no_stop_reason(self):
        usage = usage_from_local_counts(
            prompt_tokens=None, completion_tokens=None, max_new_tokens=8, model="local"
        )
        assert usage == Usage(model="local")


class TestHostileShapes:
    def test_a_list_subclass_lying_about_its_length_cannot_reach_the_mapper(self):
        class LyingList(list):
            def __bool__(self) -> bool:
                raise ValueError("hostile bool")

            def __len__(self) -> int:
                raise ValueError("hostile len")

        body = {"choices": LyingList([{"finish_reason": "stop"}])}
        usage = usage_from_openai_json(body)
        assert usage is not None
        assert usage.done_reason is DoneReason.STOP
        assert usage_from_openai_json({"choices": LyingList()}) is None

    def test_a_str_subclass_finish_reason_is_looked_up_by_its_real_text(self):
        class LyingStr(str):
            def __hash__(self) -> int:
                raise ValueError("hostile hash")

        body = {"choices": [{"finish_reason": LyingStr("length")}]}
        usage = usage_from_openai_json(body)
        assert usage is not None
        assert usage.done_reason is DoneReason.LENGTH


class TestFinishedUsage:
    def test_absent_usage_states_other(self):
        assert finished_usage(None) == Usage(done_reason=DoneReason.OTHER)

    def test_a_usage_with_no_reason_keeps_its_counts_and_states_other(self):
        usage = finished_usage(Usage(prompt_tokens=3, model="m"))
        assert usage == Usage(prompt_tokens=3, model="m", done_reason=DoneReason.OTHER)
        assert usage.raw_done_reason is None

    def test_a_stated_reason_is_kept(self):
        stated = Usage(done_reason=DoneReason.LENGTH, raw_done_reason="length")
        assert finished_usage(stated) is stated

    def test_a_finished_usage_is_no_partial(self):
        assert (
            stream_partial_usage(finished_usage(Usage(prompt_tokens=3)), None) is None
        )


class TestBuildUsage:
    def test_every_slot_dropped_is_none(self):
        assert (
            build_usage(
                prompt_tokens="x",
                completion_tokens=[],
                total_duration_ms=float("nan"),
                model=3,
                raw_done_reason={},
                vocabulary={},
            )
            is None
        )


class TestStreamPartialUsage:
    """Which provider usage a stream yields as a partial: the cumulative rule."""

    @pytest.mark.parametrize(
        ("reported", "previous", "partial"),
        [
            (None, None, False),
            (Usage(prompt_tokens=5), None, True),
            (Usage(model="m"), None, False),
            (Usage(prompt_tokens=5, done_reason=DoneReason.STOP), None, False),
            (Usage(prompt_tokens=5, raw_done_reason="stop"), None, False),
            (
                Usage(prompt_tokens=5, completion_tokens=3),
                Usage(prompt_tokens=5, completion_tokens=4),
                False,
            ),
            (
                Usage(prompt_tokens=None, completion_tokens=4),
                Usage(prompt_tokens=5, completion_tokens=2),
                False,
            ),
            (
                Usage(prompt_tokens=5, completion_tokens=2),
                Usage(prompt_tokens=5, completion_tokens=2),
                False,
            ),
            (
                Usage(prompt_tokens=5, completion_tokens=2),
                Usage(prompt_tokens=5, completion_tokens=None),
                True,
            ),
            (
                Usage(prompt_tokens=5, completion_tokens=3),
                Usage(prompt_tokens=5, completion_tokens=2),
                True,
            ),
        ],
        ids=[
            "nothing-reported",
            "first-partial",
            "no-counts",
            "done-reason-refused",
            "raw-done-reason-refused",
            "decreasing-refused",
            "int-to-none-refused",
            "unchanged-refused",
            "none-to-int-accepted",
            "increasing-accepted",
        ],
    )
    def test_the_cumulative_rule(self, reported, previous, partial):
        from fairlib.modules.mal.usage_mapping import stream_partial_usage

        result = stream_partial_usage(reported, previous)
        assert result is (reported if partial else None)
