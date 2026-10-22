# <NOT_REVIEWED>
"""Test bootstrap for editable-source runs.

Some CI runners invoke pytest with a working directory that does not put the
repository root on sys.path.  Keep the suite runnable both after `pip install -e .`
and directly from a source checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest_plugins = ["tests.modules.agent.conftest"]


@pytest.fixture
def hygiene_on(restore_settings_singleton):
    """Turn every text_hygiene switch on for one test.

    fairlib ships with hygiene off; tests that assert cleaning opt in here.
    restore_settings_singleton puts the shipped state back afterwards.
    """
    import fairlib.core.config as config_mod

    config_mod.settings.text_hygiene.strip_invisible = True
    config_mod.settings.text_hygiene.collapse_untrusted = True
    yield


@pytest.fixture
def restore_settings_singleton():
    """Snapshot the settings singleton and restore every field afterwards."""
    import fairlib.core.config as config_mod

    original = config_mod.settings.model_copy(deep=True)
    yield
    for field_name in type(original).model_fields:
        setattr(config_mod.settings, field_name, getattr(original, field_name))


@pytest.fixture
def safe_logs_on(restore_settings_singleton):
    """Turn logging.safe_logs on for one test."""
    import fairlib.core.config as config_mod

    config_mod.settings.logging.safe_logs = True
    yield
