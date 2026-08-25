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
from datetime import datetime
from typing import Any, Dict, Mapping
from uuid import uuid4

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
    extract_prompts,
    extract_rendered_prompt_document,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from fairlib.modules.planning.parse_helpers import provider_from_llm

logger = logging.getLogger(__name__)

MAX_WORKER_NESTING_DEPTH = 64


def _get_tool_registry() -> Dict[str, type]:
    """
    Returns a mapping of tool class names to their classes.
    """
    # from fairlib.modules.action.tools.builtin_tools.web_search import WebSearchTool
    return {
        "SafeCalculatorTool": SafeCalculatorTool,
        # "WebSearchTool": WebSearchTool,
    }


def extract_prompt_relevant_settings() -> Dict[str, Any]:
    """Return the AppSettings slice that affects prompt assembly at runtime."""
    try:
        from fairlib.core.config import settings

        default_model = settings.default_model
        model_entry = settings.models.get(default_model)
        model_overlay = {
            "default_model": default_model,
            "model_alias": default_model,
        }
        if model_entry is not None:
            model_overlay["provider"] = model_entry.provider
            model_overlay["model_name"] = model_entry.model_name
        return {
            "sanitizer": {"enabled": settings.sanitizer.enabled},
            "streaming": {"enabled": settings.streaming.enabled},
            "tool_dispatch": {
                "max_actions_per_turn": settings.tool_dispatch.max_actions_per_turn,
                "parallel_read_only": settings.tool_dispatch.parallel_read_only,
                "max_parallel_tools": settings.tool_dispatch.max_parallel_tools,
            },
            "default_model": model_overlay,
        }
    except (ImportError, FileNotFoundError, ConfigurationError):
        return {}


def _model_section_from_agent(agent: BaseAgent) -> Dict[str, Any]:
    llm = agent.llm
    model: Dict[str, Any] = {
        "adapter": llm.__class__.__name__,
        "model_name": getattr(llm, "model_name", getattr(llm, "model", "unknown")),
        "adapter_kwargs": {},
    }
    if hasattr(llm, "temperature"):
        model["adapter_kwargs"]["temperature"] = llm.temperature
    if hasattr(llm, "max_tokens"):
        model["adapter_kwargs"]["max_tokens"] = llm.max_tokens
    gen_kwargs = getattr(llm, "default_gen_kwargs", None)
    if isinstance(gen_kwargs, dict):
        for key in (
            "temperature",
            "max_tokens",
            "max_new_tokens",
            "top_p",
            "do_sample",
        ):
            if key in gen_kwargs:
                model["adapter_kwargs"][key] = gen_kwargs[key]
    return model


def _sync_role_description_from_builder(agent: BaseAgent) -> None:
    planner = getattr(agent, "planner", None)
    prompt_builder = getattr(planner, "prompt_builder", None)
    if prompt_builder is None:
        return
    role_def = getattr(prompt_builder, "role_definition", None)
    if role_def is None:
        agent.role_description = ""
    else:
        agent.role_description = getattr(role_def, "text", str(role_def))


def _validate_nested_worker_configs(
    value: Any,
    label: str = "workers",
    depth: int = 0,
) -> None:
    """Validate nested worker config maps with a depth bound."""
    if not isinstance(value, dict):
        raise ConfigurationError(
            f"'{label}' must be a JSON object; got {type(value).__name__}."
        )
    if depth > MAX_WORKER_NESTING_DEPTH:
        raise ConfigurationError(
            f"{label} exceeds the maximum worker nesting depth of "
            f"{MAX_WORKER_NESTING_DEPTH}."
        )
    for worker_name, worker_payload in value.items():
        entry_label = f"{label}[{worker_name!r}]"
        if not isinstance(worker_payload, Mapping):
            raise ConfigurationError(
                f"{entry_label} must be a JSON object; "
                f"got {type(worker_payload).__name__}."
            )
        nested = worker_payload.get("workers")
        if nested is not None:
            _validate_nested_worker_configs(
                nested,
                label=f"{entry_label}.workers",
                depth=depth + 1,
            )


def _extract_nested_worker_configs(
    agent: BaseAgent,
    *,
    stack: tuple[int, ...],
    depth: int,
) -> Dict[str, Any]:
    workers: Dict[str, Any] = {}
    planner = getattr(agent, "planner", None)
    tool_registry = getattr(planner, "tool_registry", None)
    if tool_registry is None:
        return workers
    for name, tool in tool_registry.get_all_tools().items():
        worker = getattr(tool, "worker", None)
        if worker is not None and getattr(worker, "planner", None) is not None:
            workers[name] = extract_config(worker, stack=stack, depth=depth)
    return workers


def extract_config(
    agent: BaseAgent,
    *,
    stack: tuple[int, ...] = (),
    depth: int = 0,
) -> Dict[str, Any]:
    """
    Extract complete configuration from a running agent.

    Returns a dict that can be:
    1. Saved to JSON or YAML
    2. Loaded back to reconstruct the agent
    3. Used by fair_prompt_optimizer for optimization
    """
    agent_id = id(agent)
    if agent_id in stack:
        raise ConfigurationError(
            "Cycle detected while exporting worker agent configs; "
            "a worker tool references an agent already being exported."
        )
    if depth > MAX_WORKER_NESTING_DEPTH:
        raise ConfigurationError(
            f"Worker nesting exceeds the maximum depth of {MAX_WORKER_NESTING_DEPTH}."
        )
    stack = stack + (agent_id,)

    prompts: Dict[str, Any] = {}
    planner = getattr(agent, "planner", None)
    if planner is not None and hasattr(planner, "prompt_builder"):
        capture = getattr(planner, "capture_prompt_configuration", None)
        if callable(capture):
            prompts = extract_rendered_prompt_document(planner)
        else:
            prompts = extract_prompts(planner.prompt_builder)

    # Extract tool names
    tools = []
    if planner is not None and hasattr(planner, "tool_registry"):
        tools = [
            tool.__class__.__name__
            for tool in planner.tool_registry.get_all_tools().values()
        ]

    agent_spec = {
        "agent_type": agent.__class__.__name__,
        "planner_type": (
            planner.__class__.__name__
            if planner is not None
            else "SimpleReActPlanner"
        ),
        "tools": tools,
        "max_steps": getattr(agent, "max_steps", 10),
        "stateless": getattr(agent, "stateless", False),
    }

    config: Dict[str, Any] = {
        "version": "1.0",
        "type": "agent",
        "snapshot_id": uuid4().hex,
        "prompts": prompts,
        "model": _model_section_from_agent(agent),
        "agent": agent_spec,
        "resolved_settings": extract_prompt_relevant_settings(),
        "metadata": {
            "exported_at": datetime.now().isoformat(),
            "source": "fairlib.modules.agent.factory",
        },
    }

    nested_workers = _extract_nested_worker_configs(
        agent, stack=stack, depth=depth + 1
    )
    if nested_workers:
        config["workers"] = nested_workers

    return config


def _infer_config_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    return "json"


def save_agent_config(
    agent: BaseAgent,
    path: str,
    *,
    format: str | None = None,
) -> Dict[str, Any]:
    """
    Save an agent's complete configuration to a JSON or YAML file.

    The saved config can be:
    1. Loaded back into fairlib with load_agent()
    2. Used by fair_prompt_optimizer for optimization
    3. Manually edited and reloaded

    Callable ctor-only knobs (e.g. SimpleAgent.action_verifier,
    SimpleAgent.lifecycle_hooks, and other non-serializable callables) are not
    written to the config and will be
    absent after load_agent() - same as other pre-existing ctor-only
    settings.

    Args:
        agent: A configured FAIR-LLM agent
        path: Output file path

    Returns:
        The extracted config dict
    """
    config = extract_config(agent)

    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    resolved_format = format or _infer_config_format(filepath)

    if resolved_format == "yaml":
        filepath.write_text(
            yaml.safe_dump(config, sort_keys=True, allow_unicode=True),
            encoding="utf-8",
        )
    else:
        with open(filepath, "w") as f:
            json.dump(config, f, indent=2)

    logger.info(f"Saved agent configuration to {filepath}")
    return config


def load_agent_config(path: str) -> Dict[str, Any]:
    """
    Load a configuration file and return the raw dictionary.

    Raises:
        ConfigurationError: when the file is not valid JSON or YAML. Config
            files are hand-edited input, so a stray comma reports as a typed
            failure naming the file - the same contract as the prompt
            store's load_builder.
        FileNotFoundError: when the file does not exist.
    """
    filepath = Path(path)

    if not filepath.exists():
        raise FileNotFoundError(f"Config file not found: {filepath}")

    text = filepath.read_text(encoding="utf-8")
    suffix = filepath.suffix.lower()
    source = str(filepath)

    if suffix in {".yaml", ".yml"}:
        try:
            config = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Config file {source} is not valid YAML: {exc}"
            ) from exc
    else:
        try:
            config = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Config file {source} is not valid JSON: {exc}"
            ) from exc

    if config is None:
        raise ConfigurationError(f"Config file {source} is empty.")
    if not isinstance(config, dict):
        raise ConfigurationError(
            f"Config file {source} must be a JSON object at the root; "
            f"got {type(config).__name__}."
        )

    workers = config.get("workers")
    if workers is not None:
        _validate_nested_worker_configs(workers, "workers")

    return config


# Ceiling on config-supplied step counts. Every step is an LLM call, so an
# oversized value in a hand-edited config is a cost and availability hazard,
# not a tuning choice.
_MAX_STEPS_CEILING = 1000


def _validated_steps(value: Any, key: str, default: int) -> int:
    """A config-supplied step count as a bounded positive int.

    Config files are hand-edited input: a quoted number or an absurd value
    reports as a typed ConfigurationError at load time, not a raw TypeError
    from range() deep inside the agent loop.
    """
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
    """Build a ToolRegistry from an agent spec's tools list.

    Skips unknown tool names, and skips a name repeated in the list (a duplicated entry in the
    config) with a warning, so a sloppy config does not hard-fail construction. The registry still
    rejects a genuine duplicate registration; this dedups the config-level list before it gets there.
    """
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


def _build_planner_from_spec(
    agent_spec: Dict[str, Any],
    llm: AbstractChatModel,
    tool_registry: ToolRegistry,
) -> AbstractPlanner:
    """Build the planner a config's agent spec names.

    Respects the saved planner_type on every load path. An unknown value is
    a typed failure, not a silent SimpleReActPlanner: a config naming a
    planner fairlib does not ship must fail loudly instead of changing
    semantics under the caller.
    """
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
    raise ConfigurationError(
        f"Unknown planner_type {planner_type!r} in agent config; "
        f"supported values are ReActPlanner, SimpleReActPlanner, and "
        f"MultiActionReActPlanner."
    )


def load_agent(path: str, llm: AbstractChatModel) -> BaseAgent:
    """
    Load an agent configuration and return a fully constructed agent.

    This handles configs from:
    1. save_agent_config() - standard fairlib configs
    2. fair_prompt_optimizer - optimized configs with provenance

    Callable ctor-only knobs such as action_verifier are not restored from
    JSON; wire them on the returned agent (or via SimpleAgent(...)) after
    load if needed.

    Args:
        path: Path to config JSON
        llm: The LLM to use (adapter instance)

    Returns:
        A fully configured SimpleAgent
    """
    config = load_agent_config(path)

    # Get sections
    prompts = config.get("prompts", {})
    agent_spec = config.get("agent", {})

    # --- Build Tool Registry ---
    tool_registry = _build_tool_registry(agent_spec)

    # --- Build Planner with PromptBuilder ---
    planner = _build_planner_from_spec(agent_spec, llm, tool_registry)

    # Apply prompts to the planner's prompt_builder
    apply_prompts(prompts, planner.prompt_builder)

    # --- Build Agent ---
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=_validated_steps(agent_spec.get("max_steps"), "max_steps", 10),
        stateless=agent_spec.get("stateless", False),
    )

    _sync_role_description_from_builder(agent)

    return agent


def load_prompts_into_agent(path: str, agent: BaseAgent):
    """
    Load prompts from a config file into an existing agent.

    Useful for:
    1. Hot-reloading optimized prompts without rebuilding agent
    2. A/B testing different prompt versions

    Args:
        path: Path to config JSON
        agent: Existing agent to update
    """
    config = load_agent_config(path)
    prompts = config.get("prompts", {})

    if hasattr(agent, "planner") and hasattr(agent.planner, "prompt_builder"):
        apply_prompts(prompts, agent.planner.prompt_builder)
        # apply_prompts mutates the builder IN PLACE, which the planner's
        # prepared-prompt cache cannot see; without this the hot-reloaded
        # prompts would never reach the model on an agent that has already
        # planned once.
        if hasattr(agent.planner, "invalidate_prompt_cache"):
            agent.planner.invalidate_prompt_cache()
        _sync_role_description_from_builder(agent)
        logger.info(f"Loaded prompts into agent from {path}")
    else:
        raise ConfigurationError("Agent does not have a planner with prompt_builder")


def extract_multi_agent_config(manager: SimpleAgent) -> Dict[str, Any]:
    """Extract complete configuration from a fan-out manager.

    The manager is a plain SimpleAgent whose tools are WorkerAgentTool
    wrappers (the shape build_worker_manager returns); each wrapped worker
    is recovered from its tool and serialized under the tool's name. The
    config schema is the stable multi_agent file format ("type":
    "multi_agent", workers dict, manager dict, max_delegation_steps), so
    every saved multi_agent file round-trips through load_multi_agent
    regardless of the fair-llm version that wrote it.
    """
    workers = {}
    if hasattr(manager.planner, "tool_registry"):
        for name, tool in manager.planner.tool_registry.get_all_tools().items():
            if isinstance(tool, WorkerAgentTool):
                workers[name] = extract_config(tool.worker)
    config = {
        "version": "1.0",
        "type": "multi_agent",
        "manager": extract_config(manager),
        "workers": workers,
        "max_delegation_steps": manager.max_steps,
        "metadata": {
            "exported_at": datetime.now().isoformat(),
            "source": "fairlib.modules.agent.factory",
        },
    }
    return config


def save_multi_agent_config(manager: SimpleAgent, path: str) -> Dict[str, Any]:
    """
    Save a fan-out manager's complete configuration.
    """
    config = extract_multi_agent_config(manager)

    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w") as f:
        json.dump(config, f, indent=2)

    logger.info(f"Saved multi-agent configuration to {filepath}")
    return config


def load_multi_agent(path: str, llm: AbstractChatModel) -> SimpleAgent:
    """Load a multi-agent configuration and return a fan-out manager.

    Accepts the multi_agent file format extract_multi_agent_config writes;
    the returned orchestrator is a plain SimpleAgent built by
    build_worker_manager - each config worker becomes a stateless
    SimpleAgent wrapped as a WorkerAgentTool (its role description doubles
    as the tool description the manager model reads in the rendered
    catalog), and delegation rides the ordinary batch loop. The orchestrator
    contract is arun(str) -> str.

    Args:
        path: Path to config JSON
        llm: Default LLM to use (can be overridden per-agent in config)

    Returns:
        A SimpleAgent wired for worker fan-out
    """
    config = load_agent_config(path)

    if config.get("type") != "multi_agent":
        raise ConfigurationError(
            f"Expected multi_agent config, got: {config.get('type')}"
        )

    # --- Build Workers ---
    worker_tools = []
    for worker_name, worker_config in config.get("workers", {}).items():
        # Each worker is a SimpleAgent
        worker = load_agent_from_config_dict(worker_config, llm)
        worker.stateless = True  # Workers are always stateless
        worker_tools.append(
            WorkerAgentTool(
                worker,
                name=worker_name,
                description=worker.role_description,
                # Conservative default: a config-loaded worker's tools are
                # arbitrary, so every delegation runs as a sequential
                # barrier unless a caller re-wraps with READ_ONLY.
            )
        )
    if not worker_tools:
        raise ConfigurationError(f"Multi-agent config {path} defines no workers.")

    # --- Build Manager ---
    manager_config = config.get("manager", {})
    manager_prompts = manager_config.get("prompts", {})

    # Build manager's prompt builder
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

    if manager_prompts.get(ROLE_DEFINITION_KEY):
        manager.role_description = manager_prompts[ROLE_DEFINITION_KEY]

    return manager


def load_agent_from_config_dict(
    config: Dict[str, Any], llm: AbstractChatModel
) -> BaseAgent:
    """
    Build an agent from a config dict (not a file path).

    Internal helper for load_multi_agent.
    """
    workers = config.get("workers")
    if workers is not None:
        _validate_nested_worker_configs(workers, "workers")

    prompts = config.get("prompts", {})
    agent_spec = config.get("agent", {})

    # Build tool registry
    tool_registry = _build_tool_registry(agent_spec)

    planner = _build_planner_from_spec(agent_spec, llm, tool_registry)
    apply_prompts(prompts, planner.prompt_builder)

    # Build agent
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=_validated_steps(agent_spec.get("max_steps"), "max_steps", 10),
        stateless=agent_spec.get("stateless", False),
    )

    _sync_role_description_from_builder(agent)

    return agent
