"""Tests for the prompt store (fairlib.core.prompts.store).

Covers the round-trip pair and the typed-error contract on the hand-edit
path: a user editing a prompt file by hand gets a ConfigurationError naming
the problem, never a raw JSONDecodeError, KeyError, or AttributeError.
"""

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts import (
    PromptBuilder,
    apply_prompts,
    extract_prompts,
    load_builder,
    save_builder,
)
from fairlib.core.prompts.items import Example, FormatInstruction, RoleDefinition


def _sample_builder() -> PromptBuilder:
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition("A test role.")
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


def test_load_shipped_builder_invalid_json_raises_typed(monkeypatch):
    # The shipped-defaults path every planner hits at construction reports a
    # corrupted prompt file as a typed ConfigurationError, mirroring
    # load_builder's contract for user files.
    import fairlib.modules.planning.base_react_planner as brp

    class _BadFile:
        def joinpath(self, *parts):
            return self

        def read_text(self, encoding="utf-8"):
            return '{"role_definition": "x",}'

    monkeypatch.setattr(brp.resources, "files", lambda pkg: _BadFile())
    with pytest.raises(ConfigurationError) as excinfo:
        brp.load_shipped_builder("react_planner.json")
    assert "react_planner.json" in str(excinfo.value)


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


def test_extract_prompts_rejects_unserializable_entry():
    builder = _sample_builder()
    builder.tool_instructions.append({"name": "raw-dict"})
    with pytest.raises(ConfigurationError):
        extract_prompts(builder)
