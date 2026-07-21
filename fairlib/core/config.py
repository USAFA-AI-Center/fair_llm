# fairlib.core.config.py

import os
from pathlib import Path
from typing import Optional

import yaml

from fairlib.core.config_schemas import AppSettings

_SETTINGS_ENV_VAR = "FAIR_LLM_SETTINGS"
_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config/settings.yml"


def _resolve_config_path(path: Optional[Path] = None) -> Path:
    """Resolve the settings YAML path: explicit path, env override, then packaged default."""
    if path is not None:
        return path.expanduser()
    env_path = os.environ.get(_SETTINGS_ENV_VAR)
    if env_path:
        return Path(env_path).expanduser()
    return _DEFAULT_CONFIG_PATH


def load_settings(path: Optional[Path] = None) -> AppSettings:
    """
    Loads settings from a YAML file and validates them using Pydantic.

    Resolution order when path is not given:
    1. FAIR_LLM_SETTINGS environment variable (absolute or relative path)
    2. Packaged fairlib/config/settings.yml inside the installed wheel

    Consumers that should not depend on the packaged file can set
    FAIR_LLM_SETTINGS to a project-local YAML, or construct adapters with
    explicit kwargs and avoid the module-level settings singleton.

    Args:
        path: Optional explicit path to a settings YAML file.

    Returns:
        An instance of AppSettings containing the application configuration.

    Raises:
        FileNotFoundError: If the settings file is not found.
        ValidationError: If the settings file does not match the schema.
    """
    config_path = _resolve_config_path(path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    return AppSettings(**config_data)


# Create a single, validated settings object for the application to import
settings = load_settings()
