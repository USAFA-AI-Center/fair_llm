"""Grid conditions are named settings overlays applied and restored around a run."""

from __future__ import annotations

import pytest

import fairlib.core.config as config_mod
from fairlib.core.errors import ConfigurationError
from fairlib.evaluation.conditions import (
    CONDITIONS,
    Condition,
    applied,
    condition_by_name,
)


def test_c0_is_the_baseline_with_no_overlay() -> None:
    c0 = condition_by_name("C0")
    assert c0.overlay == {}
    assert CONDITIONS[0] is c0


def test_c0_changes_no_setting(restore_settings_singleton) -> None:
    before = config_mod.settings.model_dump()
    with applied(condition_by_name("C0")):
        assert config_mod.settings.model_dump() == before
    assert config_mod.settings.model_dump() == before


def test_an_overlay_is_applied_inside_and_restored_after(
    restore_settings_singleton,
) -> None:
    original = config_mod.settings.llm.timeout
    condition = Condition("X", "test", {"llm.timeout": original + 7})
    with applied(condition):
        assert config_mod.settings.llm.timeout == original + 7
    assert config_mod.settings.llm.timeout == original


def test_the_overlay_is_restored_when_the_block_raises(
    restore_settings_singleton,
) -> None:
    original = config_mod.settings.llm.timeout
    condition = Condition("X", "test", {"llm.timeout": original + 7})
    with pytest.raises(RuntimeError):
        with applied(condition):
            raise RuntimeError("boom")
    assert config_mod.settings.llm.timeout == original


@pytest.mark.parametrize(
    "overlay",
    [
        {"nope.timeout": 30},
        {"llm": 30},
        {"llm.not_a_field": 1},
        {"llm.timeout": "not a number"},
        {"llm.timeout": 1},
    ],
)
def test_a_bad_overlay_is_a_configuration_error_and_changes_nothing(
    overlay, restore_settings_singleton
) -> None:
    before = config_mod.settings.model_dump()
    with pytest.raises(ConfigurationError):
        with applied(Condition("X", "test", overlay)):
            pass
    assert config_mod.settings.model_dump() == before


def test_an_unknown_condition_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="C9"):
        condition_by_name("C9")


def test_a_condition_overlay_cannot_be_mutated_after_construction() -> None:
    condition = Condition("X", "test", {"llm.timeout": 30})
    with pytest.raises(TypeError):
        condition.overlay["llm.timeout"] = 60  # type: ignore[index]
    assert hash(condition) == hash(Condition("X", "test", {"llm.timeout": 99}))


def test_the_prompt_features_condition_turns_the_time_line_on(
    restore_settings_singleton,
) -> None:
    from fairlib.core.prompts import PromptBuilder

    condition = condition_by_name("C0P")
    assert PromptBuilder().render_temporal_context() is None
    with applied(condition):
        assert config_mod.settings.prompts.temporal_context is True
        assert "# --- Current Time ---" in PromptBuilder().build_system_prompt_string()
    assert config_mod.settings.prompts.temporal_context is False
    assert config_mod.settings.prompts.temporal_context_time is None
    assert PromptBuilder().render_temporal_context() is None


def test_the_feature_condition_pins_the_instant(restore_settings_singleton) -> None:
    from fairlib.core.prompts import PromptBuilder

    condition = condition_by_name("C0P")
    with applied(condition):
        first = PromptBuilder().render_temporal_context()
        second = PromptBuilder().render_temporal_context()
    assert first == "Current time: 2026-09-29T00:45:10-06:00 (Tuesday)"
    assert second == first


def test_c0_stays_first_and_the_decoding_conditions_follow() -> None:
    assert [condition.name for condition in CONDITIONS] == [
        "C0",
        "C0P",
        "C1",
        "C2",
        "C3",
    ]
    features = {
        "prompts.temporal_context": True,
        "prompts.temporal_context_time": "2026-09-29T00:45:10-06:00",
    }
    assert condition_by_name("C0").overlay == {}
    assert dict(condition_by_name("C0P").overlay) == features
    assert dict(condition_by_name("C1").overlay) == {
        **features,
        "planner.constrained_decoding": False,
        "planner.tool_input_mode": "lenient",
    }
    assert dict(condition_by_name("C2").overlay) == {
        **features,
        "planner.constrained_decoding": False,
        "planner.tool_input_mode": "strict",
    }
    assert dict(condition_by_name("C3").overlay) == {
        **features,
        "planner.constrained_decoding": True,
        "planner.tool_input_mode": "lenient",
    }


@pytest.mark.parametrize(
    ("name", "constrained", "mode"),
    [("C1", False, "lenient"), ("C2", False, "strict"), ("C3", True, "lenient")],
)
def test_a_decoding_condition_sets_both_switches_and_every_prompt_feature(
    name, constrained, mode, restore_settings_singleton
) -> None:
    before = config_mod.settings.model_dump()
    with applied(condition_by_name(name)):
        planner = config_mod.settings.planner
        assert planner.constrained_decoding is constrained
        assert planner.tool_input_mode == mode
        assert config_mod.settings.prompts.temporal_context is True
        assert config_mod.settings.prompts.temporal_context_time is not None
    assert config_mod.settings.model_dump() == before


def test_two_conditions_with_one_name_are_refused():
    from fairlib.core.errors import ConfigurationError
    from fairlib.evaluation import conditions

    first = conditions.condition_by_name("C1")
    with pytest.raises(ConfigurationError, match="named 'C1'"):
        conditions._by_name((first, first))
    assert list(conditions._by_name(conditions.CONDITIONS)) == [
        condition.name for condition in conditions.CONDITIONS
    ]
