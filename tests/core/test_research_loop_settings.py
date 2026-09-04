"""Bounds for ResearchLoopSettings.max_iterations (aligned with DeepResearchInput)."""

import pytest
from pydantic import ValidationError

from fairlib.core.config_schemas import ResearchLoopSettings


def test_research_loop_settings_defaults():
    settings = ResearchLoopSettings()
    assert settings.max_iterations == 4


def test_research_loop_settings_max_iterations_bounds():
    """Reject 0 / negative / above DeepResearchInput's le=20 ceiling."""
    with pytest.raises(ValidationError):
        ResearchLoopSettings(max_iterations=0)
    with pytest.raises(ValidationError):
        ResearchLoopSettings(max_iterations=-1)
    with pytest.raises(ValidationError):
        ResearchLoopSettings(max_iterations=21)
    with pytest.raises(ValidationError):
        ResearchLoopSettings(max_iterations=10**9)
    ok = ResearchLoopSettings(max_iterations=4)
    assert ok.max_iterations == 4
    assert ResearchLoopSettings(max_iterations=1).max_iterations == 1
    assert ResearchLoopSettings(max_iterations=20).max_iterations == 20


def test_settings_yml_research_loop_max_iterations_valid():
    from fairlib.core.config import settings

    assert 1 <= settings.research.loop.max_iterations <= 20
