"""Agent configuration export helpers (issue #81).

Extract and save agent configs for fair_prompt_optimizer and runtime round-trips.
Load paths live in factory.py.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple
from uuid import uuid4

import yaml

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts.store import (
    MAX_CONFIG_NESTING_DEPTH,
    extract_prompts,
    extract_rendered_prompt_document,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool

logger = logging.getLogger(__name__)

_ALLOWED_OUTPUT_FORMATS = frozenset({"json", "yaml"})


class AgentConfigExporter:
    """Export running agents to the shared agent-config wire format."""

    @staticmethod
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
        except AttributeError as exc:
            raise ConfigurationError(
                f"Cannot read prompt-relevant settings: {exc}"
            ) from exc
        except (ImportError, FileNotFoundError, ConfigurationError) as exc:
            logger.warning(
                "Prompt-relevant settings unavailable; exporting empty "
                "resolved_settings: %s",
                exc,
            )
            return {}

    @staticmethod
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

    @staticmethod
    def _iter_worker_tools(tool_registry: Any) -> Iterator[Tuple[str, WorkerAgentTool]]:
        for name, tool in tool_registry.get_all_tools().items():
            if isinstance(tool, WorkerAgentTool):
                yield name, tool

    @classmethod
    def _extract_nested_worker_configs(
        cls,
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
        for name, tool in cls._iter_worker_tools(tool_registry):
            workers[name] = cls._extract_config_recursive(
                tool.worker, stack=stack, depth=depth
            )
        return workers

    @classmethod
    def _extract_config_recursive(
        cls,
        agent: BaseAgent,
        *,
        stack: tuple[int, ...],
        depth: int,
    ) -> Dict[str, Any]:
        agent_id = id(agent)
        if agent_id in stack:
            raise ConfigurationError(
                "Cycle detected while exporting worker agent configs; "
                "a worker tool references an agent already being exported."
            )
        if depth > MAX_CONFIG_NESTING_DEPTH:
            raise ConfigurationError(
                f"Worker nesting exceeds the maximum depth of "
                f"{MAX_CONFIG_NESTING_DEPTH}."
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
            "model": cls._model_section_from_agent(agent),
            "agent": agent_spec,
            "resolved_settings": cls.extract_prompt_relevant_settings(),
            "metadata": {
                "exported_at": datetime.now().isoformat(),
                "source": "fairlib.modules.agent.factory",
            },
        }

        nested_workers = cls._extract_nested_worker_configs(
            agent, stack=stack, depth=depth + 1
        )
        if nested_workers:
            config["workers"] = nested_workers

        return config

    @classmethod
    def extract_config(cls, agent: BaseAgent) -> Dict[str, Any]:
        """Extract complete configuration from a running agent."""
        return cls._extract_config_recursive(agent, stack=(), depth=0)

    @staticmethod
    def _infer_config_format(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            return "yaml"
        return "json"

    @classmethod
    def _resolve_output_format(cls, path: Path, output_format: str | None) -> str:
        resolved = output_format or cls._infer_config_format(path)
        if resolved not in _ALLOWED_OUTPUT_FORMATS:
            raise ConfigurationError(
                f"Unsupported config output format {resolved!r}; "
                f"expected one of {sorted(_ALLOWED_OUTPUT_FORMATS)}."
            )
        return resolved

    @classmethod
    def save_agent_config(
        cls,
        agent: BaseAgent,
        path: str,
        *,
        output_format: str | None = None,
    ) -> Dict[str, Any]:
        """Save an agent's complete configuration to a JSON or YAML file."""
        config = cls.extract_config(agent)

        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        resolved_format = cls._resolve_output_format(filepath, output_format)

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

    @classmethod
    def extract_multi_agent_config(cls, manager: SimpleAgent) -> Dict[str, Any]:
        """Extract complete configuration from a fan-out manager."""
        workers = {}
        if hasattr(manager.planner, "tool_registry"):
            for name, tool in cls._iter_worker_tools(manager.planner.tool_registry):
                workers[name] = cls.extract_config(tool.worker)
        return {
            "version": "1.0",
            "type": "multi_agent",
            "manager": cls.extract_config(manager),
            "workers": workers,
            "max_delegation_steps": manager.max_steps,
            "metadata": {
                "exported_at": datetime.now().isoformat(),
                "source": "fairlib.modules.agent.factory",
            },
        }

    @classmethod
    def save_multi_agent_config(cls, manager: SimpleAgent, path: str) -> Dict[str, Any]:
        """Save a fan-out manager's complete configuration."""
        config = cls.extract_multi_agent_config(manager)

        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as f:
            json.dump(config, f, indent=2)

        logger.info(f"Saved multi-agent configuration to {filepath}")
        return config


extract_config = AgentConfigExporter.extract_config
extract_multi_agent_config = AgentConfigExporter.extract_multi_agent_config
extract_prompt_relevant_settings = AgentConfigExporter.extract_prompt_relevant_settings
save_agent_config = AgentConfigExporter.save_agent_config
save_multi_agent_config = AgentConfigExporter.save_multi_agent_config
