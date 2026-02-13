"""
Regression tests for the Ollama (local LLaMA) adapter.

TODO: Implement real regression tests that connect to a running Ollama server
and verify end-to-end behavior.  These tests will require:
  - A running Ollama instance (ollama serve)
  - At least one model pulled (e.g. ollama pull tinyllama)
  - Network access to localhost:11434 (default Ollama port)

The test structure mirrors test_hf_regression.py — see that file for the
pattern to follow when implementing these tests.
"""

import pytest

pytestmark = pytest.mark.skip(reason="Ollama regression tests not yet implemented (requires running Ollama server)")


class TestInvoke:
    def test_returns_message_object(self):
        pass

    def test_non_empty_response(self):
        pass

    def test_no_error_prefix(self):
        pass


class TestSystemMessages:
    def test_system_plus_user(self):
        pass


class TestMultiTurn:
    def test_two_turn_conversation(self):
        pass


class TestStreaming:
    def test_stream_yields_messages(self):
        pass

    def test_stream_combined_content_non_empty(self):
        pass


class TestPromptFormatting:
    def test_prepare_messages_clean_dicts(self):
        pass


class TestModelCapabilities:
    def test_returns_dict(self):
        pass

    def test_expected_keys(self):
        pass


class TestEdgeCases:
    def test_empty_content_message(self):
        pass

    def test_special_characters(self):
        pass

    def test_unicode_input(self):
        pass
