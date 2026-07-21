"""Consumer-owned settings path via FAIR_LLM_SETTINGS (capstone #3)."""

from pathlib import Path

import pytest

from fairlib.core.config import load_settings


_MINIMAL_SETTINGS = """\
api_keys:
  openai_api_key: test-key
models:
  default:
    provider: openai
    model_name: gpt-4o
default_model: default
"""


def test_load_settings_from_env_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings_file = tmp_path / "consumer_settings.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    monkeypatch.setenv("FAIR_LLM_SETTINGS", str(settings_file))
    loaded = load_settings()
    assert loaded.api_keys.openai_api_key == "test-key"


def test_load_settings_explicit_path(tmp_path: Path) -> None:
    settings_file = tmp_path / "explicit.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS.replace("test-key", "explicit"),
        encoding="utf-8",
    )
    loaded = load_settings(path=settings_file)
    assert loaded.api_keys.openai_api_key == "explicit"


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yml"
    with pytest.raises(FileNotFoundError):
        load_settings(path=missing)
