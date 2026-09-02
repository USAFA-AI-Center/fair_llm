"""Iterative deep web research via SimpleAgent workflow."""

from __future__ import annotations

# Public name for the runner; keep DeepResearchRunner as an alias for tests.
from fairlib.modules.research.agent_factory import DeepResearchRunner

DeepResearchOrchestrator = DeepResearchRunner

__all__ = ["DeepResearchOrchestrator", "DeepResearchRunner"]
