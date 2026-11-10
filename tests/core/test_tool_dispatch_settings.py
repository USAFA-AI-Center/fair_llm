# <NOT_REVIEWED>
# tests/core/test_tool_dispatch_settings.py
"""Tests for ToolDispatchSettings - the centralized batch-scheduling config.

The scheduling knobs (whether read-only calls run in parallel, and the
concurrency ceiling) live in the Pydantic schema so they flow through settings
rather than ad-hoc call sites. These guard the defaults and the lower bound.
"""

import pytest
from pydantic import ValidationError

from fairlib.core.config_schemas import ToolDispatchSettings


def test_defaults():
    settings = ToolDispatchSettings()
    assert settings.parallel_read_only is True
    assert settings.max_parallel_tools == 8


def test_explicit_values_are_kept():
    settings = ToolDispatchSettings(parallel_read_only=False, max_parallel_tools=3)
    assert settings.parallel_read_only is False
    assert settings.max_parallel_tools == 3


def test_max_parallel_tools_must_be_at_least_one():
    with pytest.raises(ValidationError):
        ToolDispatchSettings(max_parallel_tools=0)


def test_app_settings_provides_tool_dispatch_by_default():
    # AppSettings nests tool_dispatch via default_factory, so a config file with
    # no tool_dispatch block still yields working defaults.
    from fairlib.core.config import settings

    assert settings.tool_dispatch.max_parallel_tools >= 1


def test_max_actions_per_turn_default():
    assert ToolDispatchSettings().max_actions_per_turn == 16


def test_max_actions_per_turn_must_be_at_least_one():
    with pytest.raises(ValidationError):
        ToolDispatchSettings(max_actions_per_turn=0)


def test_resolve_setting_prefers_explicit_over_settings():
    from fairlib.core.config import resolve_setting

    assert resolve_setting(5, "tool_dispatch", "max_actions_per_turn") == 5


def test_resolve_setting_falls_back_to_settings_default():
    from fairlib.core.config import resolve_setting, settings

    assert (
        resolve_setting(None, "tool_dispatch", "max_actions_per_turn")
        == settings.tool_dispatch.max_actions_per_turn
    )


def test_resolve_setting_required_missing_raises_configuration_error(monkeypatch):
    from types import SimpleNamespace

    import fairlib.core.config as config_module
    from fairlib.core.config import resolve_setting
    from fairlib.core.errors import ConfigurationError

    # A required setting resolving to None is a typed misconfiguration, not a
    # silent None flowing on to a downstream int()/bool().
    fake = SimpleNamespace(tool_dispatch=SimpleNamespace(max_actions_per_turn=None))
    monkeypatch.setattr(config_module, "settings", fake)
    with pytest.raises(ConfigurationError, match="Required setting"):
        resolve_setting(None, "tool_dispatch", "max_actions_per_turn", required=True)


@pytest.mark.parametrize("value", [True, "4"], ids=repr)
def test_max_actions_per_turn_is_an_exact_int(value):
    with pytest.raises(ValidationError):
        ToolDispatchSettings(max_actions_per_turn=value)


def test_the_agent_ceiling_limit_is_unlimited_by_default():
    from fairlib.core.config import settings
    from fairlib.core.config_schemas import AgentLimits

    assert AgentLimits().max_actions_per_turn_ceiling == 0
    assert settings.limits.agent.max_actions_per_turn_ceiling == 0


@pytest.mark.parametrize("value", [-1, True], ids=repr)
def test_the_agent_ceiling_limit_is_an_exact_non_negative_int(value):
    from fairlib.core.config_schemas import AgentLimits

    with pytest.raises(ValidationError):
        AgentLimits(max_actions_per_turn_ceiling=value)


def _load_with(tmp_path, count, ceiling):
    """Load the packaged settings with the two per-turn counts set."""
    from pathlib import Path

    import yaml

    import fairlib
    from fairlib.core.config import load_settings

    packaged = Path(fairlib.__file__).parent / "config" / "settings.yml"
    data = yaml.safe_load(packaged.read_text(encoding="utf-8"))
    data["tool_dispatch"]["max_actions_per_turn"] = count
    data["limits"]["agent"]["max_actions_per_turn_ceiling"] = ceiling
    path = tmp_path / "settings.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_settings(path)


def test_a_batch_count_above_a_set_agent_ceiling_is_refused_at_load(tmp_path):
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError) as caught:
        _load_with(tmp_path, 16, 8)
    message = str(caught.value)
    assert "'tool_dispatch.max_actions_per_turn' is 16" in message
    assert "'limits.agent.max_actions_per_turn_ceiling' is 8" in message


@pytest.mark.parametrize(("count", "ceiling"), [(8, 8), (16, 0), (4, 8)])
def test_a_batch_count_within_the_agent_ceiling_loads(tmp_path, count, ceiling):
    loaded = _load_with(tmp_path, count, ceiling)
    assert loaded.tool_dispatch.max_actions_per_turn == count
    assert loaded.limits.agent.max_actions_per_turn_ceiling == ceiling
