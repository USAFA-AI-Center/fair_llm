# <NOT_REVIEWED>
# tests/core/test_context_window_warning.py
"""The context-window warning a call logs when its messages fill the window."""

import logging

from fairlib.core._model_gates import check_context_window_usage
from fairlib.core.message import Message
from tests.fake_adapter import FakeAdapter, fake_capabilities


def _windowed(window):
    return FakeAdapter(capabilities=fake_capabilities(max_context_window=window))


class TestCheckContextWindowUsage:
    def test_no_warning_below_threshold(self, caplog):
        model = _windowed(1000)
        # 80 chars -> ~20 tokens -> 2% of 1000
        messages = [Message.user("a" * 80)]
        with caplog.at_level(logging.WARNING):
            check_context_window_usage(model, messages)
        assert not caplog.records

    def test_warning_above_threshold(self, caplog):
        model = _windowed(100)
        # 240 chars -> ~60 tokens -> 60% of 100
        messages = [Message.user("a" * 240)]
        with caplog.at_level(logging.WARNING):
            check_context_window_usage(model, messages)
        assert len(caplog.records) == 1
        assert "60.0%" in caplog.records[0].message

    def test_graceful_skip_no_max_context(self, caplog):
        model = _windowed(None)
        messages = [Message.user("a" * 10000)]
        with caplog.at_level(logging.WARNING):
            check_context_window_usage(model, messages)
        assert not caplog.records

    def test_system_prompt_callout(self, caplog):
        model = _windowed(100)
        messages = [
            Message.system("s" * 200),  # ~50 tokens
            Message.user("u" * 80),  # ~20 tokens -> total ~70
        ]
        with caplog.at_level(logging.WARNING):
            check_context_window_usage(model, messages)
        assert len(caplog.records) == 1
        record = caplog.records[0].message
        assert "System prompt" in record
        assert "50.0%" in record

    def test_no_system_prompt_callout_when_absent(self, caplog):
        model = _windowed(100)
        # 240 chars -> ~60 tokens -> 60%
        messages = [Message.user("a" * 240)]
        with caplog.at_level(logging.WARNING):
            check_context_window_usage(model, messages)
        assert len(caplog.records) == 1
        assert "System prompt" not in caplog.records[0].message

    def test_empty_messages_no_warning(self, caplog):
        model = _windowed(100)
        with caplog.at_level(logging.WARNING):
            check_context_window_usage(model, [])
        assert not caplog.records
