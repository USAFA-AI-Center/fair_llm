"""Tests for prompt run snapshots (fairlib.core.prompt_snapshot)."""

import json

import pytest
import yaml

from fairlib.core.errors import ConfigurationError
from fairlib.core.prompt_snapshot import (
    DATE_CONTEXT_MARKER,
    PROMPT_SNAPSHOT_VERSION,
    PromptRunSnapshot,
    build_prompt_run_snapshot,
    extract_prompt_relevant_settings,
)


def _sample_snapshot() -> PromptRunSnapshot:
    return build_prompt_run_snapshot(
        planner_info={
            "class": "SimpleReActPlanner",
            "provider": "mal",
            "sanitizer_enabled": False,
            "stream_enabled": False,
        },
        application_content={
            "role_definition": "You are helpful.",
            "tool_instructions": [{"name": "lookup", "description": "Find data."}],
            "worker_instructions": [],
            "format_instructions": ["Be concise."],
            "examples": ["user: hi\nassistant: hello"],
        },
        mandatory_instructions=["Respond in JSON."],
        rendered_tool_catalog="lookup: Find data.",
        rendered_system_prompt=(
            f"# --- Role ---\nYou are helpful.\n{DATE_CONTEXT_MARKER}\n2026-01-01"
        ),
        model_overlay={"adapter": "MagicMock", "model_name": "demo"},
        resolved_settings={
            "sanitizer": {"enabled": False},
            "streaming": {"enabled": False},
        },
        metadata={"demo": True},
        snapshot_id="fixed-snapshot-id",
        exported_at="2026-01-01T00:00:00+00:00",
    )


def test_to_dict_contains_versioned_sections():
    data = _sample_snapshot().to_dict()
    assert data["version"] == PROMPT_SNAPSHOT_VERSION
    assert data["application_content"]["role_definition"] == "You are helpful."
    assert data["mandatory_instructions"] == ["Respond in JSON."]
    assert data["metadata"]["demo"] is True


def test_deterministic_dict_strips_metadata_and_date_context():
    snapshot = _sample_snapshot()
    deterministic = snapshot.deterministic_dict()
    assert "snapshot_id" not in deterministic
    assert "exported_at" not in deterministic
    assert "metadata" not in deterministic
    assert DATE_CONTEXT_MARKER not in deterministic["rendered_system_prompt"]


def test_deterministic_dict_ignores_caller_metadata_for_equality():
    """Identical prompt surfaces must compare equal despite different run metadata."""
    base_kwargs = dict(
        planner_info={"class": "SimpleReActPlanner", "provider": "mal"},
        application_content={
            "role_definition": "Role",
            "tool_instructions": [],
            "worker_instructions": [],
            "format_instructions": [],
            "examples": [],
        },
        mandatory_instructions=("Rule.",),
        rendered_tool_catalog="lookup: x",
        rendered_system_prompt="prompt",
        model_overlay={"adapter": "MagicMock"},
        resolved_settings={"sanitizer": {"enabled": False}},
    )
    left = build_prompt_run_snapshot(
        **base_kwargs,
        metadata={"run": "left", "demo": True},
        snapshot_id="id-left",
        exported_at="2026-01-01T00:00:00+00:00",
    )
    right = build_prompt_run_snapshot(
        **base_kwargs,
        metadata={"run": "right"},
        snapshot_id="id-right",
        exported_at="2026-01-02T00:00:00+00:00",
    )
    assert left.deterministic_dict() == right.deterministic_dict()
    # to_dict still retains caller metadata for audit artifacts
    assert left.to_dict()["metadata"]["run"] == "left"
    assert right.to_dict()["metadata"]["run"] == "right"


def test_deterministic_dict_strips_nested_worker_metadata():
    snapshot = build_prompt_run_snapshot(
        planner_info={"class": "SimpleReActPlanner", "provider": "mal"},
        application_content={
            "role_definition": "Role",
            "tool_instructions": [],
            "worker_instructions": [],
            "format_instructions": [],
            "examples": [],
        },
        mandatory_instructions=(),
        rendered_tool_catalog="",
        rendered_system_prompt="prompt",
        model_overlay={},
        workers={
            "alpha": {
                "version": 1,
                "snapshot_id": "worker-id",
                "exported_at": "2026-01-01T00:00:00+00:00",
                "planner": {"class": "SimpleReActPlanner"},
                "application_content": {},
                "rendered_system_prompt": f"worker{DATE_CONTEXT_MARKER}2026",
            }
        },
        snapshot_id="root-id",
        exported_at="2026-01-02T00:00:00+00:00",
    )
    worker = snapshot.deterministic_dict()["workers"]["alpha"]
    assert "snapshot_id" not in worker
    assert "exported_at" not in worker
    assert DATE_CONTEXT_MARKER not in worker["rendered_system_prompt"]


def test_json_round_trip(tmp_path):
    path = tmp_path / "snapshot.json"
    original = _sample_snapshot()
    original.save(path)
    loaded = PromptRunSnapshot.load(path)
    assert loaded.deterministic_dict() == original.deterministic_dict()


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "snapshot.yaml"
    original = _sample_snapshot()
    original.save(path, format="yaml")
    loaded = PromptRunSnapshot.load(path)
    assert loaded.deterministic_dict() == original.deterministic_dict()


def test_save_json_sort_keys(tmp_path):
    path = tmp_path / "sorted.json"
    _sample_snapshot().save(path)
    text = path.read_text(encoding="utf-8")
    assert '"application_content"' in text
    reloaded = json.loads(text)
    keys = list(reloaded.keys())
    assert keys == sorted(keys)


def test_load_invalid_json_raises_typed(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigurationError) as excinfo:
        PromptRunSnapshot.load(path)
    assert "broken.json" in str(excinfo.value)


def test_load_invalid_yaml_raises_typed(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("application_content: [", encoding="utf-8")
    with pytest.raises(ConfigurationError) as excinfo:
        PromptRunSnapshot.load(path)
    assert "broken.yaml" in str(excinfo.value)


def test_from_dict_wrong_version_raises():
    data = _sample_snapshot().to_dict()
    data["version"] = 99
    with pytest.raises(ConfigurationError) as excinfo:
        PromptRunSnapshot.from_dict(data)
    assert "version" in str(excinfo.value)


def test_from_dict_invalid_mandatory_instructions_raises():
    data = _sample_snapshot().to_dict()
    data["mandatory_instructions"] = [{"text": "bad"}]
    with pytest.raises(ConfigurationError):
        PromptRunSnapshot.from_dict(data)


def test_load_non_object_root_raises_typed(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigurationError) as excinfo:
        PromptRunSnapshot.load(path)
    assert "object" in str(excinfo.value)


def test_load_yaml_without_yaml_extension(tmp_path):
    path = tmp_path / "snapshot.txt"
    original = _sample_snapshot()
    original.save(path, format="yaml")
    loaded = PromptRunSnapshot.load(path)
    assert loaded.deterministic_dict() == original.deterministic_dict()


def test_from_dict_invalid_version_raises():
    data = _sample_snapshot().to_dict()
    data["version"] = "not-a-version"
    with pytest.raises(ConfigurationError) as excinfo:
        PromptRunSnapshot.from_dict(data)
    assert "version" in str(excinfo.value)


def test_unicode_content_round_trip():
    snapshot = build_prompt_run_snapshot(
        planner_info={"class": "SimpleReActPlanner", "provider": "mal"},
        application_content={
            "role_definition": "Unicode role: café naïve 日本語",
            "tool_instructions": [],
            "worker_instructions": [],
            "format_instructions": [],
            "examples": [],
        },
        mandatory_instructions=(),
        rendered_tool_catalog="",
        rendered_system_prompt="café",
        model_overlay={},
    )
    reloaded = PromptRunSnapshot.from_dict(snapshot.to_dict())
    assert (
        reloaded.application_content["role_definition"]
        == "Unicode role: café naïve 日本語"
    )


def test_from_dict_workers_list_raises():
    """workers must be a mapping; empty/non-empty lists are rejected (not coerced)."""
    data = _sample_snapshot().to_dict()
    data["workers"] = []
    with pytest.raises(ConfigurationError, match="workers"):
        PromptRunSnapshot.from_dict(data)
    data["workers"] = [{"planner": {}}]
    with pytest.raises(ConfigurationError, match="workers"):
        PromptRunSnapshot.from_dict(data)


def test_from_dict_worker_entry_must_be_object():
    data = _sample_snapshot().to_dict()
    data["workers"] = {"alpha": None}
    with pytest.raises(ConfigurationError, match="workers\\['alpha'\\]"):
        PromptRunSnapshot.from_dict(data)
    data["workers"] = {"alpha": "not-an-object"}
    with pytest.raises(ConfigurationError, match="workers\\['alpha'\\]"):
        PromptRunSnapshot.from_dict(data)


def test_deterministic_dict_strips_nested_worker_trees():
    """Recursively strip snapshot_id/exported_at through nested workers maps."""
    deep = {
        "version": 1,
        "snapshot_id": "deep-id",
        "exported_at": "2026-01-03T00:00:00+00:00",
        "planner": {"class": "SimpleReActPlanner"},
        "application_content": {},
        "rendered_system_prompt": "deep",
    }
    mid = {
        "version": 1,
        "snapshot_id": "mid-id",
        "exported_at": "2026-01-02T00:00:00+00:00",
        "planner": {"class": "SimpleReActPlanner"},
        "application_content": {},
        "rendered_system_prompt": "mid",
        "workers": {"deep": deep},
    }
    left = build_prompt_run_snapshot(
        planner_info={"class": "SimpleReActPlanner"},
        application_content={},
        mandatory_instructions=(),
        rendered_tool_catalog="",
        rendered_system_prompt="root",
        model_overlay={},
        workers={"mid": mid},
        snapshot_id="root-a",
        exported_at="2026-01-01T00:00:00+00:00",
    )
    right_mid = {
        **mid,
        "snapshot_id": "mid-other",
        "exported_at": "2026-02-02T00:00:00+00:00",
        "workers": {
            "deep": {
                **deep,
                "snapshot_id": "deep-other",
                "exported_at": "2026-02-03T00:00:00+00:00",
            }
        },
    }
    right = build_prompt_run_snapshot(
        planner_info={"class": "SimpleReActPlanner"},
        application_content={},
        mandatory_instructions=(),
        rendered_tool_catalog="",
        rendered_system_prompt="root",
        model_overlay={},
        workers={"mid": right_mid},
        snapshot_id="root-b",
        exported_at="2026-02-01T00:00:00+00:00",
    )
    assert left.deterministic_dict() == right.deterministic_dict()
    nested = left.deterministic_dict()["workers"]["mid"]["workers"]["deep"]
    assert "snapshot_id" not in nested
    assert "exported_at" not in nested


def test_yaml_safe_dump_no_arbitrary_types(tmp_path):
    path = tmp_path / "snapshot.yaml"
    _sample_snapshot().save(path, format="yaml")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert loaded["version"] == PROMPT_SNAPSHOT_VERSION


def test_save_writes_under_developer_controlled_path(tmp_path):
    nested = tmp_path / "nested" / "dir" / "snap.json"
    written = _sample_snapshot().save(nested)
    assert written == nested
    assert nested.is_file()


def test_extract_prompt_relevant_settings_attribute_error_propagates(monkeypatch):
    class _Sanitizer:
        enabled = False

    class _BrokenSettings:
        default_model = "demo"
        models = {}
        sanitizer = _Sanitizer()

        @property
        def streaming(self):
            raise AttributeError("schema drift")

    import fairlib.core.config as config_mod

    monkeypatch.setattr(config_mod, "settings", _BrokenSettings())
    with pytest.raises(AttributeError, match="schema drift"):
        extract_prompt_relevant_settings()
