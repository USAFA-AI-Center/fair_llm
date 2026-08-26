"""Tests for the prompt store (fairlib.core.prompts.store).

Covers the round-trip pair and the typed-error contract on the hand-edit
path: a user editing a prompt file by hand gets a ConfigurationError naming
the problem, never a raw JSONDecodeError, KeyError, or AttributeError.
"""

import json

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts import (
    PromptBuilder,
    apply_prompts,
    extract_prompts,
)
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    WorkerInstruction,
)
from fairlib.core.prompts.store import (
    extract_rendered_prompt_document,
    deterministic_view,
    load_builder,
    parse_prompts_text,
    save_builder,
)


def _sample_builder() -> PromptBuilder:
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition("A test role.")
    builder.worker_instructions.append(WorkerInstruction("a_worker", "Researches."))
    builder.format_instructions.append(FormatInstruction("Rule one."))
    builder.examples.append(Example("user: hi\nassistant: hello"))
    return builder


def test_round_trip_preserves_content():
    original = extract_prompts(_sample_builder())
    rebuilt = apply_prompts(dict(original), PromptBuilder())
    assert extract_prompts(rebuilt) == original


def test_save_and_load_builder_file_round_trip(tmp_path):
    path = tmp_path / "prompts.json"
    saved = save_builder(_sample_builder(), path)
    loaded = load_builder(path)
    assert extract_prompts(loaded) == saved


def test_file_to_builder_to_file_round_trip(tmp_path):
    text = json.dumps(
        {
            "fairlib_version": "9.9.9",
            "role_definition": "An externally authored role.",
            "worker_instructions": [
                {"name": "a_worker", "role_description": "Researches."}
            ],
            "format_instructions": ["Rule one.", "Rule two."],
            "examples": ["user: hi\nassistant: hello"],
        },
        indent=2,
    )
    original = json.loads(text)
    original.pop("fairlib_version")
    out_path = tmp_path / "authored.json"
    save_builder(parse_prompts_text(text, "authored.json"), out_path)
    assert json.loads(out_path.read_text(encoding="utf-8")) == original


def test_round_trip_renders_identical_prompt(tmp_path):
    original = _sample_builder()
    path = tmp_path / "prompts.json"
    save_builder(original, path)
    reloaded = load_builder(path)

    from fairlib.core.prompts.store import strip_date_context

    original_render = strip_date_context(original.build_system_prompt_string())
    reloaded_render = strip_date_context(reloaded.build_system_prompt_string())
    assert original_render == reloaded_render


def test_unknown_keys_are_ignored():
    prompts = extract_prompts(_sample_builder())
    prompts["fairlib_version"] = "9.9.9"
    rebuilt = apply_prompts(prompts, PromptBuilder())
    assert rebuilt.role_definition.text == "A test role."


def test_load_builder_invalid_json_raises_typed(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"role_definition": "x",}', encoding="utf-8")
    with pytest.raises(ConfigurationError) as excinfo:
        load_builder(path)
    assert "broken.json" in str(excinfo.value)


def test_apply_prompts_non_object_root_raises_typed():
    with pytest.raises(ConfigurationError):
        apply_prompts(["not", "an", "object"], PromptBuilder())


def test_apply_prompts_rejects_hand_written_tool_instructions():
    prompts = {"tool_instructions": [{"name": "lonely", "description": "x"}]}
    with pytest.raises(ConfigurationError) as excinfo:
        apply_prompts(prompts, PromptBuilder())
    assert "tool registry" in str(excinfo.value)


def test_apply_prompts_rejects_empty_tool_instructions_key():
    with pytest.raises(ConfigurationError, match="tool_instructions"):
        apply_prompts({"tool_instructions": []}, PromptBuilder())


def test_apply_prompts_missing_worker_field_raises_typed():
    prompts = {"worker_instructions": [{"role_description": "no name"}]}
    with pytest.raises(ConfigurationError) as excinfo:
        apply_prompts(prompts, PromptBuilder())
    assert "name" in str(excinfo.value)


def test_apply_prompts_null_sections_read_as_empty():
    b = apply_prompts({"examples": None}, _sample_builder())
    assert b.examples == []


def test_apply_prompts_string_section_raises_typed():
    with pytest.raises(ConfigurationError) as excinfo:
        apply_prompts({"format_instructions": "Be terse"}, PromptBuilder())
    assert "list" in str(excinfo.value)


def test_apply_prompts_dict_entry_in_string_section_raises_typed():
    with pytest.raises(ConfigurationError):
        apply_prompts({"format_instructions": [{"text": "x"}]}, PromptBuilder())


def test_apply_prompts_non_string_role_raises_typed():
    with pytest.raises(ConfigurationError):
        apply_prompts({"role_definition": {"text": "x"}}, PromptBuilder())


def test_apply_prompts_failure_leaves_builder_untouched():
    builder = _sample_builder()
    before = extract_prompts(builder)
    bad = {
        "role_definition": "NEW ROLE",
        "worker_instructions": [{"role_description": "missing name"}],
    }
    with pytest.raises(ConfigurationError):
        apply_prompts(bad, builder)
    assert extract_prompts(builder) == before


def test_apply_prompts_null_role_clears_existing_role():
    for prompts in ({}, {"role_definition": None}, {"role_definition": ""}):
        builder = _sample_builder()
        apply_prompts(prompts, builder)
        assert builder.role_definition is None


def test_deterministic_view_yaml_anchor_cycle_raises_configuration_error():
    config = {
        "version": "1.0",
        "type": "agent",
        "workers": {"w": {}},
    }
    config["workers"]["w"] = config
    with pytest.raises(ConfigurationError, match="[Cc]ycle|recursion"):
        deterministic_view(config)


def test_deterministic_view_deep_tree_raises_configuration_error():
    node: dict = {"prompts": {}, "agent": {"tools": []}}
    for _ in range(1000):
        node = {
            "prompts": {},
            "agent": {"tools": []},
            "workers": {"w": node},
        }
    with pytest.raises(ConfigurationError, match="recursion limit"):
        deterministic_view(node)


def test_extract_rendered_prompt_document_incomplete_capture_raises_typed():
    class _BadPlanner:
        def capture_prompt_configuration(self):
            return {"tool_instructions": "x"}

    with pytest.raises(ConfigurationError):
        extract_rendered_prompt_document(_BadPlanner())


def test_extract_rendered_prompt_document_rejects_invalid_mandatory_instructions():
    class _BadPlanner:
        def capture_prompt_configuration(self):
            return {
                "content": {},
                "mandatory_instructions": "not a list",
            }

    with pytest.raises(ConfigurationError, match="mandatory_instructions"):
        extract_rendered_prompt_document(_BadPlanner())
