# fairlib/modules/agent/factory.py
"""
The agent factory: build agents from config files, and save them back.

Prompts, model audit metadata, and agent construction share one wire format
with fair_prompt_optimizer. The model section and resolved_settings are
audit metadata for diffing and optimization provenance; load paths use the
caller-supplied llm and do not reconstruct adapters from the saved model
section.
"""

import logging
from typing import Any, Dict

from fairlib.core.agent_config import (
    MultiAgentConfigDocument,
    parse_agent_document,
    parse_config_file_text,
    validate_config_version,
    validate_raw_config_tree,
    _wrap_validation_error,
)
from pydantic import ValidationError
from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.agent_config import CONFIG_RECURSION_MSG, deterministic_view
from fairlib.modules.agent.agent_factory import (
    AgentFactory,
    extract_prompt_relevant_settings,
)
from fairlib.modules.agent.simple_agent import SimpleAgent

logger = logging.getLogger(__name__)


def extract_config(agent: BaseAgent) -> Dict[str, Any]:
    """Extract complete configuration from a running agent."""
    return AgentFactory().export(agent).model_dump(mode="json")


def extract_multi_agent_config(manager: SimpleAgent) -> Dict[str, Any]:
    """Extract complete configuration from a fan-out manager."""
    return AgentFactory().export_multi(manager).model_dump(mode="json")


def save_agent_config(
    agent: BaseAgent,
    path: str,
    *,
    output_format: str | None = None,
) -> Dict[str, Any]:
    """Save an agent's complete configuration to a JSON or YAML file."""
    doc = AgentFactory().save(agent, path, output_format=output_format)
    return doc.model_dump(mode="json")


def save_multi_agent_config(
    manager: SimpleAgent,
    path: str,
    *,
    output_format: str | None = None,
) -> Dict[str, Any]:
    """Save a fan-out manager's complete configuration."""
    doc = AgentFactory().save_multi(manager, path, output_format=output_format)
    return doc.model_dump(mode="json")


def load_agent_config(path: str) -> Dict[str, Any]:
    """Load a configuration file and return the validated dictionary."""
    from pathlib import Path

    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Config file not found: {filepath}")
    text = filepath.read_text(encoding="utf-8")
    suffix = filepath.suffix.lower()
    source = str(filepath)
    config = parse_config_file_text(text, source=source, suffix=suffix)
    validate_config_version(config, source=source)
    try:
        validate_raw_config_tree(config)
        if config.get("type") == "multi_agent":
            return MultiAgentConfigDocument.model_validate(config).model_dump(
                mode="json"
            )
        return parse_agent_document(config).model_dump(mode="json")
    except ValidationError as exc:
        raise _wrap_validation_error(exc, prefix="Invalid agent config: ") from exc
    except RecursionError as exc:
        raise ConfigurationError(CONFIG_RECURSION_MSG) from exc


def load_agent_from_config_dict(
    config: Dict[str, Any], llm: AbstractChatModel
) -> BaseAgent:
    """Build an agent from a config dict (not a file path)."""
    if config.get("type") == "multi_agent":
        raise ConfigurationError(
            "Config dict has type 'multi_agent'; use load_multi_agent() instead."
        )
    return AgentFactory(llm).from_document(parse_agent_document(config))


def load_agent(path: str, llm: AbstractChatModel) -> BaseAgent:
    """Load an agent configuration and return a fully constructed agent."""
    return AgentFactory(llm).load(path)


def load_prompts_into_agent(path: str, agent: BaseAgent) -> None:
    """Load prompts from a config file into an existing agent."""
    AgentFactory().load_prompts_into(agent, path)


def load_multi_agent(path: str, llm: AbstractChatModel) -> SimpleAgent:
    """Load a multi-agent configuration and return a fan-out manager."""
    return AgentFactory(llm).load_multi(path)


def _build_tool_registry(agent_spec: Dict[str, Any]) -> Any:
    """Build a tool registry from an agent config tools list (test helper)."""
    return AgentFactory(None)._build_tool_registry(agent_spec.get("tools", []))


__all__ = [
    "AgentFactory",
    "extract_config",
    "extract_multi_agent_config",
    "extract_prompt_relevant_settings",
    "deterministic_view",
    "save_agent_config",
    "save_multi_agent_config",
    "load_agent_config",
    "load_agent_from_config_dict",
    "load_agent",
    "load_prompts_into_agent",
    "load_multi_agent",
]
