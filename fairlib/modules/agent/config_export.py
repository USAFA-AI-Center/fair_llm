"""Backward-compatible re-exports; use fairlib.modules.agent.factory or AgentFactory."""

from fairlib.modules.agent.factory import (
    extract_config,
    extract_multi_agent_config,
    extract_prompt_relevant_settings,
    save_agent_config,
    save_multi_agent_config,
)

__all__ = [
    "extract_config",
    "extract_multi_agent_config",
    "extract_prompt_relevant_settings",
    "save_agent_config",
    "save_multi_agent_config",
]
