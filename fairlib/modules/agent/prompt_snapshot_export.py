"""Prompt configuration export for agent runs (issue #81)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.prompt_snapshot import AbstractPromptRunSnapshot
from fairlib.core.prompt_snapshot import PromptRunSnapshot, export_prompt_snapshot
from fairlib.core.prompts.store import apply_prompts

logger = logging.getLogger(__name__)

__all__ = [
    "apply_prompt_snapshot",
    "save_prompt_snapshot",
]


def save_prompt_snapshot(
    agent: BaseAgent,
    path: str,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    format: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a prompt run snapshot for an agent to JSON or YAML.

    path must be a developer-controlled location; do not pass untrusted
    or user-supplied paths (see PromptRunSnapshot.save).
    """
    snapshot = export_prompt_snapshot(agent, metadata=metadata)
    snapshot.save(path, format=format)
    logger.info("Saved prompt snapshot to %s", path)
    return snapshot.to_dict()


def apply_prompt_snapshot(
    snapshot: AbstractPromptRunSnapshot | Mapping[str, Any] | str | Path,
    agent: BaseAgent,
) -> AbstractPromptRunSnapshot:
    """Apply application prompt content from a snapshot onto a live agent.

    Mandatory instructions and the rendered catalog are planner and registry
    properties; they are not mutated from the file. With the same planner
    type and tool registry, render_system_prompt() reproduces the surface
    after application_content is applied.
    """
    if isinstance(snapshot, (str, Path)):
        loaded = PromptRunSnapshot.load(snapshot)
    elif isinstance(snapshot, PromptRunSnapshot):
        loaded = snapshot
    else:
        loaded = PromptRunSnapshot.from_dict(snapshot)

    planner = getattr(agent, "planner", None)
    prompt_builder = getattr(planner, "prompt_builder", None)
    if planner is None or prompt_builder is None:
        raise ConfigurationError(
            "Agent does not have a planner with prompt_builder for snapshot apply."
        )

    apply_prompts(loaded.application_content, prompt_builder)
    invalidate = getattr(planner, "invalidate_prompt_cache", None)
    if callable(invalidate):
        invalidate()
    # Keep agent.role_description aligned with the planner after apply_prompts
    # (which clears role_definition on missing, null, or empty string).
    role_def = getattr(prompt_builder, "role_definition", None)
    if role_def is None:
        agent.role_description = ""
    else:
        agent.role_description = getattr(role_def, "text", str(role_def))
    return loaded
