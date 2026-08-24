"""Prompt configuration export for agent runs (issue #81)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.prompt_snapshot import AbstractPromptRunSnapshot
from fairlib.core.prompt_snapshot import (
    PromptRunSnapshot,
    build_prompt_run_snapshot,
    extract_prompt_relevant_settings,
)
from fairlib.core.prompts.store import ROLE_DEFINITION_KEY, apply_prompts
from fairlib.modules.agent.worker_tool import WorkerAgentTool

logger = logging.getLogger(__name__)


def _model_overlay_from_agent(agent: BaseAgent) -> Dict[str, Any]:
    llm = agent.llm
    overlay: Dict[str, Any] = {
        "adapter": llm.__class__.__name__,
        "model_name": getattr(llm, "model_name", getattr(llm, "model", "unknown")),
    }
    if hasattr(llm, "temperature"):
        overlay["temperature"] = llm.temperature
    if hasattr(llm, "max_tokens"):
        overlay["max_tokens"] = llm.max_tokens
    return overlay


def _worker_snapshots_from_agent(agent: BaseAgent) -> Dict[str, Any]:
    workers: Dict[str, Any] = {}
    planner = getattr(agent, "planner", None)
    tool_registry = getattr(planner, "tool_registry", None)
    if tool_registry is None:
        return workers
    for name, tool in tool_registry.get_all_tools().items():
        if isinstance(tool, WorkerAgentTool):
            workers[name] = export_prompt_snapshot(tool.worker).to_dict()
    return workers


def export_prompt_snapshot(
    agent: BaseAgent,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> PromptRunSnapshot:
    """Capture every prompt configuration that would shape an agent run.

    One-call export of the prompt surface: application content, mandatory
    planner rules, rendered tool catalog, model overlay, and resolved
    settings. Does not require a run; captures the live planner state.
    """
    planner = getattr(agent, "planner", None)
    if planner is None:
        raise ConfigurationError("Agent does not expose a planner for prompt export.")
    capture = getattr(planner, "capture_prompt_configuration", None)
    if not callable(capture):
        raise ConfigurationError(
            "Planner does not support prompt configuration capture; "
            "expected capture_prompt_configuration()."
        )
    captured = capture()
    return build_prompt_run_snapshot(
        planner_info=captured["planner"],
        application_content=captured["application_content"],
        mandatory_instructions=captured["mandatory_instructions"],
        rendered_tool_catalog=str(captured["rendered_tool_catalog"]),
        rendered_system_prompt=str(captured["rendered_system_prompt"]),
        model_overlay=_model_overlay_from_agent(agent),
        resolved_settings=extract_prompt_relevant_settings(),
        workers=_worker_snapshots_from_agent(agent),
        metadata=dict(metadata or {}),
    )


def save_prompt_snapshot(
    agent: BaseAgent,
    path: str,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    format: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a prompt run snapshot for an agent to JSON or YAML."""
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
    if loaded.application_content.get(ROLE_DEFINITION_KEY):
        agent.role_description = loaded.application_content[ROLE_DEFINITION_KEY]
    return loaded
