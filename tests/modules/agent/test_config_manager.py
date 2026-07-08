"""Tests for config_manager's tool-registry builder.

Guards the regression where the new duplicate-name guard on ToolRegistry.register_tool made a
config that lists the same tool twice hard-fail agent construction. The builder dedups the
config-level list with a warning instead, while the registry keeps rejecting genuine duplicates.
"""

import logging

from fairlib.modules.agent.config_manager import _build_tool_registry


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


def test_load_prompts_into_agent_reaches_model_after_first_plan(tmp_path) -> None:
    """Hot-reload contract: prompts loaded AFTER the agent has planned must
    appear in the next built prompt. apply_prompts mutates the builder in
    place, which the prepared-prompt cache cannot see, so
    load_prompts_into_agent must invalidate the cache itself."""
    import json

    from fairlib.core.message import Message
    from fairlib.modules.action.tools.registry import ToolRegistry
    from fairlib.modules.planning.react_planner import ReActPlanner
    from fairlib.modules.agent.config_manager import load_prompts_into_agent

    class _Agent:
        def __init__(self, planner):
            self.planner = planner

    planner = ReActPlanner(llm=None, tool_registry=ToolRegistry())
    agent = _Agent(planner)
    history = [Message(role="user", content="hi")]
    planner._prepare_and_build_messages(history, "go")  # primes the cache

    config = tmp_path / "prompts.json"
    config.write_text(json.dumps(
        {"prompts": {"role_definition": "Hot-reloaded optimizer role."}}
    ))
    load_prompts_into_agent(str(config), agent)

    prompt = planner._prepare_and_build_messages(history, "go")[0].content
    assert "Hot-reloaded optimizer role." in prompt
