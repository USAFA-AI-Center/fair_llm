"""Tests for config_manager's tool-registry builder.

Guards the regression where the new duplicate-name guard on ToolRegistry.register_tool made a
config that lists the same tool twice hard-fail agent construction. The builder dedups the
config-level list with a warning instead, while the registry keeps rejecting genuine duplicates.
"""

import logging

from fairlib.utils.config_manager import _build_tool_registry


def test_duplicate_tool_entry_is_deduped_not_fatal(caplog) -> None:
    caplog.set_level(logging.WARNING)
    registry = _build_tool_registry({"tools": ["SafeCalculatorTool", "SafeCalculatorTool"]})
    # Registered once, and no ConfigurationError was raised.
    assert len(registry.get_all_tools()) == 1
    assert any("Duplicate tool" in r.message for r in caplog.records)


def test_unknown_tool_is_skipped(caplog) -> None:
    caplog.set_level(logging.WARNING)
    registry = _build_tool_registry({"tools": ["NoSuchTool"]})
    assert registry.get_all_tools() == {}
    assert any("Unknown tool" in r.message for r in caplog.records)


def test_known_tool_is_registered() -> None:
    registry = _build_tool_registry({"tools": ["SafeCalculatorTool"]})
    assert len(registry.get_all_tools()) == 1


def test_empty_spec_builds_empty_registry() -> None:
    assert _build_tool_registry({}).get_all_tools() == {}
