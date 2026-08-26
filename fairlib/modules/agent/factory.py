# fairlib/modules/agent/factory.py
"""
The agent factory: build agents from config files, and save them back.

This module provides a clean API for saving and loading agent configurations.
It shares a schema with fair_prompt_optimizer so optimized configs can be
loaded directly into fairlib agents.

Key design:

- prompts section maps 1:1 to PromptBuilder fields
- model section defines LLM construction
- agent section defines agent construction
- optimization section (optional) tracks optimization provenance

This is the single source of truth for config format. fair_prompt_optimizer
uses the same schema, so configs flow seamlessly between optimization and
runtime.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.prompts import PromptBuilder
from fairlib.core.prompts.store import (
    ROLE_DEFINITION_KEY,
    apply_prompts,
    max_config_nesting_depth_limit,
    max_workers_per_level_limit,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent import config_export
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.parse_helpers import provider_from_llm
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

logger = logging.getLogger(__name__)


def extract_config(agent: BaseAgent) -> Dict[str, Any]:
    """Extract complete configuration from a running agent."""
    return config_export.extract_config(agent)


def extract_multi_agent_config(manager: SimpleAgent) -> Dict[str, Any]:
    """Extract complete configuration from a fan-out manager."""
    return config_export.extract_multi_agent_config(manager)


def extract_prompt_relevant_settings() -> Dict[str, Any]:
    """Return the AppSettings slice that affects prompt assembly at runtime."""
    return config_export.extract_prompt_relevant_settings()


def save_agent_config(
    agent: BaseAgent,
    path: str,
    *,
    output_format: str | None = None,
) -> Dict[str, Any]:
    """Save an agent's complete configuration to a JSON or YAML file.

    Constructor-only knobs are not serialized; see config_export.save_agent_config.
    """
    return config_export.save_agent_config(agent, path, output_format=output_format)


def save_multi_agent_config(manager: SimpleAgent, path: str) -> Dict[str, Any]:
    """Save a fan-out manager's complete configuration."""
    return config_export.save_multi_agent_config(manager, path)


def _get_tool_registry() -> Dict[str, type]:
    """Returns a mapping of tool class names to their classes."""
    return {
        "SafeCalculatorTool": SafeCalculatorTool,
    }


def _sync_role_description_from_builder(
    agent: BaseAgent,
    prompts: Mapping[str, Any] | None = None,
) -> None:
    planner = getattr(agent, "planner", None)
    prompt_builder = getattr(planner, "prompt_builder", None)
    if prompt_builder is None:
        return
    role_def = getattr(prompt_builder, "role_definition", None)
    if role_def is None:
        if prompts is not None and ROLE_DEFINITION_KEY in prompts:
            agent.role_description = ""
    else:
        agent.role_description = getattr(role_def, "text", str(role_def))


def _validate_agent_section(agent: Any, label: str) -> None:
    if not isinstance(agent, Mapping):
        raise ConfigurationError(
            f"{label} must be a JSON object; got {type(agent).__name__}."
        )
    tools = agent.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise ConfigurationError(
            f"{label}.tools must be a JSON array; got {type(tools).__name__}."
        )


_CONFIG_RECURSION_MSG = (
    "config nesting exceeds the interpreter's recursion limit; "
    "set multi_agent.max_config_nesting_depth to bound it"
)


def _validate_nested_worker_configs(
    value: Any,
    label: str = "workers",
    depth: int = 0,
    stack: tuple[int, ...] = (),
) -> None:
    """Validate nested worker config maps with depth and width bounds."""
    if not isinstance(value, dict):
        raise ConfigurationError(
            f"'{label}' must be a JSON object; got {type(value).__name__}."
        )
    max_depth = max_config_nesting_depth_limit()
    if max_depth > 0 and depth > max_depth:
        raise ConfigurationError(
            f"{label} exceeds the maximum worker nesting depth of {max_depth}."
        )
    max_width = max_workers_per_level_limit()
    if max_width > 0 and len(value) > max_width:
        raise ConfigurationError(
            f"{label} exceeds the maximum of {max_width} "
            f"worker entries per level; got {len(value)}."
        )
    for worker_name, worker_payload in value.items():
        entry_label = f"{label}[{worker_name!r}]"
        if not isinstance(worker_payload, Mapping):
            raise ConfigurationError(
                f"{entry_label} must be a JSON object; "
                f"got {type(worker_payload).__name__}."
            )
        payload_id = id(worker_payload)
        if payload_id in stack:
            raise ConfigurationError(
                f"Cycle detected in {label}; a worker config references "
                "an ancestor node in the nesting tree."
            )
        child_stack = stack + (payload_id,)
        if "agent" in worker_payload:
            _validate_agent_section(
                worker_payload["agent"],
                f"{entry_label}.agent",
            )
        nested = worker_payload.get("workers")
        if nested is not None:
            _validate_nested_worker_configs(
                nested,
                label=f"{entry_label}.workers",
                depth=depth + 1,
                stack=child_stack,
            )


def _validate_agent_config_tree(
    config: Mapping[str, Any],
    *,
    label: str = "config",
    depth: int = 0,
    stack: tuple[int, ...] = (),
) -> None:
    """Validate workers and manager nesting in a loaded agent config."""
    config_id = id(config)
    if config_id in stack:
        raise ConfigurationError(
            f"Cycle detected in {label}; a nested section references "
            "an ancestor node in the nesting tree."
        )
    child_stack = stack + (config_id,)
    max_depth = max_config_nesting_depth_limit()
    if max_depth > 0 and depth > max_depth:
        raise ConfigurationError(
            f"{label} exceeds the maximum nesting depth of {max_depth}."
        )
    if "workers" in config:
        workers = config["workers"]
        if not isinstance(workers, dict):
            raise ConfigurationError(
                f"'workers' must be a JSON object; got {type(workers).__name__}."
            )
        _validate_nested_worker_configs(
            workers, "workers", depth=depth, stack=child_stack
        )
    if "agent" in config:
        _validate_agent_section(config["agent"], "'agent'")
    if "manager" in config:
        manager = config["manager"]
        if not isinstance(manager, Mapping):
            raise ConfigurationError(
                f"'manager' must be a JSON object; got {type(manager).__name__}."
            )
        _validate_agent_config_tree(
            manager,
            label=f"{label}.manager",
            depth=depth + 1,
            stack=child_stack,
        )


_SUPPORTED_CONFIG_VERSIONS = frozenset({"1.0"})


def _parse_config_text(text: str, *, source: str, suffix: str) -> Any:
    """Parse config file text as YAML or JSON based on suffix, with fallback."""
    if suffix in {".yaml", ".yml"}:
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Config file {source} is not valid YAML: {exc}"
            ) from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as json_exc:
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError:
            raise ConfigurationError(
                f"Config file {source} is not valid JSON: {json_exc}"
            ) from json_exc


def _validate_config_version(config: Mapping[str, Any], *, source: str) -> None:
    version = config.get("version")
    if version is None:
        raise ConfigurationError(
            f"Config file {source} is missing required 'version' field."
        )
    if str(version) not in _SUPPORTED_CONFIG_VERSIONS:
        raise ConfigurationError(
            f"Config file {source} has unsupported version {version!r}; "
            f"supported: {sorted(_SUPPORTED_CONFIG_VERSIONS)}."
        )


def load_agent_config(path: str) -> Dict[str, Any]:
    """
    Load a configuration file and return the raw dictionary.

    Raises:
        ConfigurationError: when the file is not valid JSON or YAML.
        FileNotFoundError: when the file does not exist.
    """
    filepath = Path(path)

    if not filepath.exists():
        raise FileNotFoundError(f"Config file not found: {filepath}")

    text = filepath.read_text(encoding="utf-8")
    suffix = filepath.suffix.lower()
    source = str(filepath)
    config = _parse_config_text(text, source=source, suffix=suffix)

    if config is None:
        raise ConfigurationError(f"Config file {source} is empty.")
    if not isinstance(config, dict):
        raise ConfigurationError(
            f"Config file {source} must be a JSON object at the root; "
            f"got {type(config).__name__}."
        )

    _validate_config_version(config, source=source)

    try:
        _validate_agent_config_tree(config)
    except RecursionError as exc:
        raise ConfigurationError(_CONFIG_RECURSION_MSG) from exc

    return config


_MAX_STEPS_CEILING = 1000


def _validated_steps(value: Any, key: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"'{key}' must be an integer; got {value!r}.")
    if not 1 <= value <= _MAX_STEPS_CEILING:
        raise ConfigurationError(
            f"'{key}' must be between 1 and {_MAX_STEPS_CEILING}; got {value}."
        )
    return value


def _build_tool_registry(agent_spec: Dict[str, Any]) -> AbstractToolRegistry:
    tool_registry = ToolRegistry()
    tool_classes = _get_tool_registry()
    seen = set()
    for tool_name in agent_spec.get("tools", []):
        if tool_name not in tool_classes:
            logger.warning(f"Unknown tool '{tool_name}', skipping")
            continue
        if tool_name in seen:
            logger.warning(
                f"Duplicate tool '{tool_name}' in agent config, skipping the repeat"
            )
            continue
        seen.add(tool_name)
        tool_registry.register_tool(tool_classes[tool_name]())
    return tool_registry


def _force_worker_stateless(
    worker_name: str,
    worker_config: Mapping[str, Any],
    worker: BaseAgent,
) -> None:
    """Nested and fan-out workers are always stateless; the parent owns memory."""
    agent_section = worker_config.get("agent")
    if isinstance(agent_section, Mapping) and agent_section.get("stateless") is False:
        logger.warning(
            "Worker %r had stateless=False in config; forcing stateless=True",
            worker_name,
        )
    worker.stateless = True


def _register_worker_tools_from_config(
    config: Dict[str, Any],
    tool_registry: ToolRegistry,
    llm: AbstractChatModel,
) -> None:
    workers = config.get("workers") or {}
    for worker_name, worker_config in workers.items():
        worker = load_agent_from_config_dict(worker_config, llm)
        _force_worker_stateless(worker_name, worker_config, worker)
        description = worker.role_description or worker_name
        tool_registry.register_tool(
            WorkerAgentTool(worker, name=worker_name, description=description)
        )


def _build_planner_from_spec(
    agent_spec: Dict[str, Any],
    llm: AbstractChatModel,
    tool_registry: ToolRegistry,
) -> AbstractPlanner:
    planner_type = agent_spec.get("planner_type", "SimpleReActPlanner")
    if planner_type == "ReActPlanner":
        return ReActPlanner(llm, tool_registry, provider=provider_from_llm(llm))
    if planner_type == "MultiActionReActPlanner":
        from fairlib.modules.planning.multi_action_planner import (
            MultiActionReActPlanner,
        )

        return MultiActionReActPlanner(
            llm, tool_registry, provider=provider_from_llm(llm)
        )
    if planner_type == "SimpleReActPlanner":
        return SimpleReActPlanner(llm, tool_registry, provider=provider_from_llm(llm))
    # Unknown planner_type is a typed failure, not a silent SimpleReActPlanner fallback.
    raise ConfigurationError(
        f"Unknown planner_type {planner_type!r} in agent config; "
        f"supported values are ReActPlanner, SimpleReActPlanner, and "
        f"MultiActionReActPlanner."
    )


def load_agent_from_config_dict(
    config: Dict[str, Any], llm: AbstractChatModel
) -> BaseAgent:
    """Build an agent from a config dict (not a file path)."""
    try:
        _validate_agent_config_tree(config)
    except RecursionError as exc:
        raise ConfigurationError(_CONFIG_RECURSION_MSG) from exc

    prompts = config.get("prompts") or {}
    agent_spec = config.get("agent") or {}

    tool_registry = _build_tool_registry(agent_spec)
    _register_worker_tools_from_config(config, tool_registry, llm)

    planner = _build_planner_from_spec(agent_spec, llm, tool_registry)
    apply_prompts(prompts, planner.prompt_builder)

    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=_validated_steps(agent_spec.get("max_steps"), "max_steps", 10),
        stateless=agent_spec.get("stateless", False),
    )

    _sync_role_description_from_builder(agent, prompts)

    return agent


def load_agent(path: str, llm: AbstractChatModel) -> BaseAgent:
    """Load an agent configuration and return a fully constructed agent.

    Constructor-only knobs (action_verifier, lifecycle_hooks, and similar
    parameters passed only to SimpleAgent.__init__) are not stored in the
    config file and are not restored on load. Nested workers in the config
    are always loaded with stateless=True regardless of the saved value.
    """
    config = load_agent_config(path)
    return load_agent_from_config_dict(config, llm)


def load_prompts_into_agent(path: str, agent: BaseAgent):
    """Load prompts from a config file into an existing agent."""
    config = load_agent_config(path)
    prompts = config.get("prompts", {})

    if hasattr(agent, "planner") and hasattr(agent.planner, "prompt_builder"):
        apply_prompts(prompts, agent.planner.prompt_builder)
        # Invalidate the prepared-prompt cache after in-place builder mutation.
        if hasattr(agent.planner, "invalidate_prompt_cache"):
            agent.planner.invalidate_prompt_cache()
        _sync_role_description_from_builder(agent, prompts)
        logger.info(f"Loaded prompts into agent from {path}")
    else:
        raise ConfigurationError("Agent does not have a planner with prompt_builder")


def load_multi_agent(path: str, llm: AbstractChatModel) -> SimpleAgent:
    """Load a multi-agent configuration and return a fan-out manager."""
    config = load_agent_config(path)

    if config.get("type") != "multi_agent":
        raise ConfigurationError(
            f"Expected multi_agent config, got: {config.get('type')}"
        )

    worker_tools = []
    workers = config.get("workers") or {}
    for worker_name, worker_config in workers.items():
        worker = load_agent_from_config_dict(worker_config, llm)
        _force_worker_stateless(worker_name, worker_config, worker)
        worker_tools.append(
            WorkerAgentTool(
                worker,
                name=worker_name,
                description=worker.role_description or worker_name,
            )
        )
    if not worker_tools:
        raise ConfigurationError(f"Multi-agent config {path} defines no workers.")

    manager_config = config.get("manager") or {}
    manager_prompts = manager_config.get("prompts", {})

    prompt_builder = PromptBuilder()
    apply_prompts(manager_prompts, prompt_builder)

    manager = build_worker_manager(
        llm,
        worker_tools,
        prompt_builder=prompt_builder,
        max_steps=_validated_steps(
            config.get("max_delegation_steps"), "max_delegation_steps", 15
        ),
    )

    _sync_role_description_from_builder(manager, manager_prompts)

    return manager
