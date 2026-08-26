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
    load_builder,
    save_builder,
)
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    ToolInstruction,
    WorkerInstruction,
)
from fairlib.core.prompts.store import (
    extract_rendered_prompt_document,
    deterministic_view,
    max_config_nesting_depth_limit,
    parse_prompts_text,
)


def _sample_builder() -> PromptBuilder:
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition("A test role.")
    builder.tool_instructions.append(ToolInstruction("a_tool", "Does a thing."))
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
    # The other direction, starting AT the file: an externally authored
    # prompt file, loaded into a builder and saved back out, reproduces the
    # file's content exactly. The fairlib_version stamp is provenance
    # metadata the loader ignores and extract does not emit, so it is the
    # one key excluded from the comparison.
    text = json.dumps(
        {
            "fairlib_version": "9.9.9",
            "role_definition": "An externally authored role.",
            "tool_instructions": [{"name": "a_tool", "description": "Does a thing."}],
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
    # Field equality is necessary but the real contract is stronger: a
    # round-tripped builder must RENDER the same system prompt. Everything
    # before the date-context section (a fresh timestamp each render) must
    # match byte for byte.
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


def test_apply_prompts_missing_tool_field_raises_typed():
    prompts = {"tool_instructions": [{"name": "lonely"}]}
    with pytest.raises(ConfigurationError) as excinfo:
        apply_prompts(prompts, PromptBuilder())
    assert "description" in str(excinfo.value)


def test_apply_prompts_missing_worker_field_raises_typed():
    prompts = {"worker_instructions": [{"role_description": "no name"}]}
    with pytest.raises(ConfigurationError) as excinfo:
        apply_prompts(prompts, PromptBuilder())
    assert "name" in str(excinfo.value)


def test_apply_prompts_null_sections_read_as_empty():
    b = apply_prompts({"tool_instructions": None, "examples": None}, _sample_builder())
    assert b.tool_instructions == [] and b.examples == []


def test_apply_prompts_string_section_raises_typed():
    # A string where a list belongs must not explode into per-character items.
    with pytest.raises(ConfigurationError) as excinfo:
        apply_prompts({"format_instructions": "Be terse"}, PromptBuilder())
    assert "array" in str(excinfo.value)


def test_apply_prompts_dict_entry_in_string_section_raises_typed():
    with pytest.raises(ConfigurationError):
        apply_prompts({"format_instructions": [{"text": "x"}]}, PromptBuilder())


def test_apply_prompts_non_string_role_raises_typed():
    with pytest.raises(ConfigurationError):
        apply_prompts({"role_definition": {"text": "x"}}, PromptBuilder())


def test_apply_prompts_failure_leaves_builder_untouched():
    # Two-phase apply: a malformed later section must not half-mutate the
    # builder (validated before any assignment).
    builder = _sample_builder()
    before = extract_prompts(builder)
    bad = {
        "role_definition": "NEW ROLE",
        "tool_instructions": [{"name": "t", "description": "d"}],
        "worker_instructions": [{"role_description": "missing name"}],
    }
    with pytest.raises(ConfigurationError):
        apply_prompts(bad, builder)
    assert extract_prompts(builder) == before


def test_apply_prompts_null_role_clears_existing_role():
    # Replace semantics are path-independent: a file without a role must
    # clear an existing role on in-place apply (the hot-reload path), not
    # silently keep it - the fresh-builder load path already reads it as
    # None, and the two must agree.
    for prompts in ({}, {"role_definition": None}, {"role_definition": ""}):
        builder = _sample_builder()
        apply_prompts(prompts, builder)
        assert builder.role_definition is None


def test_extract_prompts_rejects_unserializable_entry():
    builder = _sample_builder()
    builder.tool_instructions.append({"name": "raw-dict"})
    with pytest.raises(ConfigurationError):
        extract_prompts(builder)


def test_deterministic_view_deep_manager_raises_configuration_error(monkeypatch):
    import fairlib.core.config as config_mod

    monkeypatch.setattr(config_mod.settings.multi_agent, "max_config_nesting_depth", 64)
    limit = max_config_nesting_depth_limit()
    node = {"prompts": {}, "agent": {"tools": []}}
    for _ in range(limit + 2):
        node = {"manager": node, "prompts": {}, "agent": {"tools": []}}
    with pytest.raises(ConfigurationError, match="maximum depth"):
        deterministic_view(node)


def test_deterministic_view_yaml_anchor_cycle_raises_configuration_error(monkeypatch):
    import yaml

    import fairlib.core.config as config_mod

    monkeypatch.setattr(config_mod.settings.multi_agent, "max_config_nesting_depth", 64)
    text = "manager: &a\n  workers:\n    b: *a\n"
    config = yaml.safe_load(text)
    with pytest.raises(ConfigurationError, match="[Cc]ycle"):
        deterministic_view(config)


def test_deterministic_view_yaml_anchor_cycle_default_knob_raises_configuration_error():
    import yaml

    text = "manager: &a\n  workers:\n    b: *a\n"
    config = yaml.safe_load(text)
    with pytest.raises(ConfigurationError, match="[Cc]ycle"):
        deterministic_view(config)


def test_deterministic_view_deep_tree_default_knob_raises_configuration_error():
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
            return {"application_content": {}}

    with pytest.raises(ConfigurationError, match="missing required key"):
        extract_rendered_prompt_document(_BadPlanner())
