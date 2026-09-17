"""Consumer-owned settings path and configure_settings seam."""

from pathlib import Path
from typing import Iterator

import pytest

import fairlib
import fairlib.core.config as config_mod
from fairlib.core.config import configure_settings, load_settings, resolve_setting
from fairlib.core.errors import ConfigurationError

_PACKAGED_SETTINGS = Path(fairlib.__file__).parent / "config" / "settings.yml"
_MINIMAL_SETTINGS = """\
api_keys:
  openai_api_key: test-key
models:
  default:
    provider: openai
    model_name: gpt-4o
default_model: default
tool_dispatch:
  max_parallel_tools: 8
"""


def test_packaged_settings_leave_provider_credentials_unset() -> None:
    loaded = load_settings(_PACKAGED_SETTINGS)

    assert loaded.api_keys.openai_api_key is None
    assert loaded.api_keys.anthropic_api_key is None
    assert loaded.api_keys.gemini_api_key is None


@pytest.fixture
def restore_settings() -> Iterator[None]:
    """Restore the process-wide settings singleton after configure_settings tests."""
    original = config_mod.settings.model_copy(deep=True)
    yield
    for field_name in type(original).model_fields:
        setattr(config_mod.settings, field_name, getattr(original, field_name))


def test_load_settings_from_env_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_load_settings_string_path(tmp_path: Path) -> None:
    settings_file = tmp_path / "string_path.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    loaded = load_settings(path=str(settings_file))
    assert loaded.api_keys.openai_api_key == "test-key"


def test_model_adapter_kwargs_load_from_yaml(tmp_path: Path) -> None:
    settings_file = tmp_path / "adapter_kwargs.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS.replace(
            "    model_name: gpt-4o\n",
            "    model_name: gpt-4o\n    kwargs:\n      timeout: 30\n",
        ),
        encoding="utf-8",
    )

    loaded = load_settings(settings_file)

    assert loaded.models["default"].kwargs == {"timeout": 30}


def test_configure_settings_updates_singleton(
    tmp_path: Path, restore_settings: None
) -> None:
    settings_file = tmp_path / "configured.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS.replace("max_parallel_tools: 8", "max_parallel_tools: 99"),
        encoding="utf-8",
    )
    configured = configure_settings(path=settings_file)
    assert configured.tool_dispatch.max_parallel_tools == 99
    assert resolve_setting(None, "tool_dispatch", "max_parallel_tools") == 99
    assert config_mod.settings.tool_dispatch.max_parallel_tools == 99
    assert fairlib.settings.tool_dispatch.max_parallel_tools == 99


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yml"
    with pytest.raises(ConfigurationError, match="not found"):
        load_settings(path=missing)


def test_load_settings_empty_file_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="empty"):
        load_settings(path=empty)


def test_load_settings_invalid_yaml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yml"
    bad.write_text("api_keys: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid YAML"):
        load_settings(path=bad)


def test_load_settings_non_mapping_root_raises(tmp_path: Path) -> None:
    listed = tmp_path / "list.yml"
    listed.write_text("- not: a mapping\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="mapping"):
        load_settings(path=listed)


def test_load_settings_invalid_schema_raises(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.yml"
    invalid.write_text("api_keys: 5\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(path=invalid)


def test_load_settings_os_error_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "unreadable.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")

    def _raise_os_error(*_args: object, **_kwargs: object) -> None:
        raise OSError("permission denied")

    monkeypatch.setattr("builtins.open", _raise_os_error)
    with pytest.raises(ConfigurationError, match="Cannot read"):
        load_settings(path=settings_file)


def test_security_allowed_egress_from_yaml(tmp_path: Path) -> None:
    settings_file = tmp_path / "egress.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS
        + "\nsecurity:\n  allowed_egress:\n    - [api.openai.com, 443]\n",
        encoding="utf-8",
    )
    loaded = load_settings(path=settings_file)
    assert loaded.security.allowed_egress == [("api.openai.com", 443)]


def test_security_settings_rejects_unknown_keys(tmp_path: Path) -> None:
    settings_file = tmp_path / "unknown_sec.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + "\nsecurity:\n  mystery_flag: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(path=settings_file)


def test_limits_sections_default_when_absent(tmp_path: Path) -> None:
    """A consumer YAML without the opt-in sections validates with every cap at 0."""
    settings_file = tmp_path / "s.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    loaded = load_settings(settings_file)
    assert loaded.limits.observation.max_result_chars == 0
    assert loaded.limits.shell.default_timeout_seconds == 0
    assert loaded.limits.graphing.render_wait_seconds == 0
    assert loaded.logging.safe_logs is False
    assert loaded.text_hygiene.strip_invisible is True
    assert loaded.text_hygiene.collapse_untrusted is True
