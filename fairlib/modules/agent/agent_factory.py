"""Agent configuration factory: export, save, load, and hot-reload."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import ValidationError

from fairlib.core.agent_config import (
    AgentConfigDocument,
    AgentSpec,
    CONFIG_RECURSION_MSG,
    ModelSection,
    MultiAgentConfigDocument,
    PromptsSection,
    new_snapshot_id,
    new_snapshot_metadata,
    parse_agent_document,
    parse_config_file_text,
    parse_multi_agent_document,
    validate_config_version,
    validate_raw_config_tree,
    _wrap_validation_error,
)
from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.prompts import PromptBuilder
from fairlib.core.prompts.store import (
    CAPTURE_NOT_SUPPORTED_MSG,
    PROMPTS_CONTENT_KEY,
    apply_prompts,
    extract_rendered_prompt_document,
    prompts_content_for_load,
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
from fairlib.modules.planning.parse_helpers import provider_from_llm
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

logger = logging.getLogger(__name__)

_ALLOWED_OUTPUT_FORMATS = frozenset({"json", "yaml"})
_MAX_STEPS_CEILING = 1000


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
    except (ImportError, FileNotFoundError) as exc:
        logger.warning(
            "Prompt-relevant settings unavailable; exporting empty "
            "resolved_settings: %s",
            exc,
        )
        return {}


class AgentFactory:
    """Export and load agent configurations with injectable tool and planner maps."""

    def __init__(
        self,
        llm: AbstractChatModel | None = None,
        *,
        tool_classes: Dict[str, type] | None = None,
        planner_classes: Dict[str, type] | None = None,
    ) -> None:
        self.llm = llm
        self.tool_classes = tool_classes or {"SafeCalculatorTool": SafeCalculatorTool}
        self.planner_classes = planner_classes or {}

    def export(self, agent: BaseAgent) -> AgentConfigDocument:
        """Extract a typed config document from a running agent."""
        self._reject_fan_out_manager_export(agent)
        try:
            return self._export_recursive(agent, stack=())
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc

    def _reject_fan_out_manager_export(self, agent: BaseAgent) -> None:
        """Fan-out managers must use export_multi / save_multi."""
        planner = getattr(agent, "planner", None)
        tool_registry = getattr(planner, "tool_registry", None)
        if tool_registry is None:
            return
        for tool in tool_registry.get_all_tools().values():
            if isinstance(tool, WorkerAgentTool):
                raise ConfigurationError(
                    "Agent has worker tools in its registry; use "
                    "save_multi_agent_config() / export_multi() instead of "
                    "save_agent_config() / export()."
                )

    def export_multi(self, manager: SimpleAgent) -> MultiAgentConfigDocument:
        """Extract a fan-out manager configuration."""
        workers: Dict[str, AgentConfigDocument] = {}
        planner = getattr(manager, "planner", None)
        tool_registry = getattr(planner, "tool_registry", None)
        if tool_registry is not None:
            for name, tool in tool_registry.get_all_tools().items():
                if isinstance(tool, WorkerAgentTool):
                    workers[name] = self.export(tool.worker)
        manager_doc = self._export_agent_node(
            manager, stack=(), include_nested_workers=False
        )
        return MultiAgentConfigDocument(
            version="1.0",
            type="multi_agent",
            manager=manager_doc,
            workers=workers,
            max_delegation_steps=manager.max_steps,
            metadata=new_snapshot_metadata(),
        )

    def save(
        self,
        agent: BaseAgent,
        path: str,
        *,
        output_format: str | None = None,
    ) -> AgentConfigDocument:
        """Save an agent config to JSON or YAML."""
        doc = self.export(agent)
        self._write_document(
            doc.model_dump(mode="json"), path, output_format=output_format
        )
        return doc

    def save_multi(
        self,
        manager: SimpleAgent,
        path: str,
        *,
        output_format: str | None = None,
    ) -> MultiAgentConfigDocument:
        """Save a multi-agent config to JSON or YAML."""
        doc = self.export_multi(manager)
        self._write_document(
            doc.model_dump(mode="json"), path, output_format=output_format
        )
        return doc

    def _require_llm(self) -> AbstractChatModel:
        if self.llm is None:
            raise ConfigurationError(
                "AgentFactory requires an llm for load operations."
            )
        return self.llm

    def load(self, path: str) -> BaseAgent:
        """Load a single-agent config file."""
        doc = self._load_document_file(path)
        if doc.get("type") == "multi_agent":
            raise ConfigurationError(
                "Config file has type 'multi_agent'; use load_multi() instead of load()."
            )
        return self.from_document(parse_agent_document(doc))

    def load_multi(self, path: str) -> SimpleAgent:
        """Load a multi-agent config file."""
        doc = self._load_document_file(path)
        return self.from_multi_document(parse_multi_agent_document(doc))

    def from_document(self, doc: AgentConfigDocument) -> BaseAgent:
        """Build an agent from a validated document."""
        if doc.type == "multi_agent":
            raise ConfigurationError(
                "AgentConfigDocument has type 'multi_agent'; use from_multi_document()."
            )
        return self._build_from_document(doc)

    def from_multi_document(self, doc: MultiAgentConfigDocument) -> SimpleAgent:
        """Build a fan-out manager from a validated multi-agent document."""
        worker_tools = []
        for worker_name, worker_doc in doc.workers.items():
            worker = self._build_from_document(worker_doc)
            self._force_worker_stateless(
                worker_name,
                worker,
                explicit_false=(
                    "stateless" in worker_doc.agent.model_fields_set
                    and worker_doc.agent.stateless is False
                ),
            )
            worker_tools.append(
                WorkerAgentTool(
                    worker,
                    name=worker_name,
                    description=worker.role_description or worker_name,
                )
            )
        if not worker_tools:
            raise ConfigurationError("Multi-agent config defines no workers.")
        worker_names = set(doc.workers.keys())
        extra_tool_names = [
            name for name in doc.manager.agent.tools if name not in worker_names
        ]
        manager_tools: list[Any] = list(worker_tools)
        if extra_tool_names:
            extra_registry = self._build_tool_registry(extra_tool_names)
            manager_tools = list(extra_registry.get_all_tools().values()) + worker_tools
        prompt_builder = PromptBuilder()
        doc.manager.prompts.content.apply_to(prompt_builder)
        manager = build_worker_manager(
            self._require_llm(),
            manager_tools,
            prompt_builder=prompt_builder,
            max_steps=doc.max_delegation_steps,
        )
        self._sync_role_description_from_content(
            manager,
            doc.manager.prompts.content.model_dump(mode="json", exclude_none=True),
        )
        return manager

    def load_prompts_into(self, agent: BaseAgent, path: str) -> None:
        """Hot-reload prompt content from a config file into a running agent."""
        doc = self._load_document_file(path)
        if doc.get("type") == "multi_agent":
            raise ConfigurationError(
                "Config file has type 'multi_agent'; hot-reload manager prompts "
                "from a single-agent config file, or edit manager.prompts and "
                "reload via load_multi_agent()."
            )
        content = prompts_content_for_load(doc.get("prompts") or {})
        planner = getattr(agent, "planner", None)
        if planner is None or not hasattr(planner, "prompt_builder"):
            raise ConfigurationError(
                "Agent does not have a planner with prompt_builder"
            )
        apply_prompts(content, planner.prompt_builder)
        if hasattr(planner, "invalidate_prompt_cache"):
            planner.invalidate_prompt_cache()
        self._sync_role_description_from_content(agent, content)
        logger.info("Loaded prompts into agent from %s", path)

    def _load_document_file(self, path: str) -> Dict[str, Any]:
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
                parse_multi_agent_document(config)
            else:
                parse_agent_document(config)
        except ValidationError as exc:
            raise _wrap_validation_error(exc, prefix="Invalid agent config: ") from exc
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
        return config

    def _export_recursive(
        self,
        agent: BaseAgent,
        *,
        stack: tuple[int, ...],
    ) -> AgentConfigDocument:
        return self._export_agent_node(agent, stack=stack, include_nested_workers=True)

    def _export_agent_node(
        self,
        agent: BaseAgent,
        *,
        stack: tuple[int, ...],
        include_nested_workers: bool,
    ) -> AgentConfigDocument:
        agent_id = id(agent)
        if agent_id in stack:
            raise ConfigurationError(
                "Cycle detected while exporting worker agent configs."
            )
        stack = stack + (agent_id,)

        prompts_dict = self._export_prompts(agent)
        prompts = PromptsSection.model_validate(prompts_dict)

        planner = getattr(agent, "planner", None)
        tools: list[str] = []
        if planner is not None and hasattr(planner, "tool_registry"):
            tools = [
                tool.__class__.__name__
                for tool in planner.tool_registry.get_all_tools().values()
                if not isinstance(tool, WorkerAgentTool)
            ]

        agent_spec = AgentSpec(
            agent_type=agent.__class__.__name__,
            planner_type=(
                planner.__class__.__name__
                if planner is not None
                else "SimpleReActPlanner"
            ),
            tools=tools,
            max_steps=getattr(agent, "max_steps", 10),
            stateless=bool(getattr(agent, "stateless", False)),
        )

        llm = agent.llm
        described = llm.describe_config()
        model_name = described.get("model_name", "unknown")
        model = ModelSection(
            adapter=llm.__class__.__name__,
            model_name=model_name,
            adapter_kwargs=dict(described.get("adapter_kwargs", {})),
        )

        workers: Dict[str, AgentConfigDocument] = {}
        if (
            include_nested_workers
            and planner is not None
            and hasattr(planner, "tool_registry")
        ):
            for name, tool in planner.tool_registry.get_all_tools().items():
                if isinstance(tool, WorkerAgentTool):
                    workers[name] = self._export_agent_node(
                        tool.worker, stack=stack, include_nested_workers=True
                    )

        return AgentConfigDocument(
            version="1.0",
            type="agent",
            snapshot_id=new_snapshot_id(),
            prompts=prompts,
            model=model,
            agent=agent_spec,
            resolved_settings=extract_prompt_relevant_settings(),
            metadata=new_snapshot_metadata(),
            workers=workers,
        )

    def _export_prompts(self, agent: BaseAgent) -> Dict[str, Any]:
        planner = getattr(agent, "planner", None)
        if planner is None or not hasattr(planner, "prompt_builder"):
            return {PROMPTS_CONTENT_KEY: {}}
        capture = getattr(planner, "capture_prompt_configuration", None)
        if not callable(capture):
            raise ConfigurationError(CAPTURE_NOT_SUPPORTED_MSG)
        return extract_rendered_prompt_document(planner)

    def _build_from_document(self, doc: AgentConfigDocument) -> SimpleAgent:
        agent_spec = doc.agent
        tool_registry = self._build_tool_registry(agent_spec.tools)
        for worker_name, worker_doc in doc.workers.items():
            worker = self._build_from_document(worker_doc)
            self._force_worker_stateless(
                worker_name,
                worker,
                explicit_false=(
                    "stateless" in worker_doc.agent.model_fields_set
                    and worker_doc.agent.stateless is False
                ),
            )
            tool_registry.register_tool(
                WorkerAgentTool(
                    worker,
                    name=worker_name,
                    description=worker.role_description or worker_name,
                )
            )
        planner = self._build_planner(agent_spec.planner_type, tool_registry)
        doc.prompts.content.apply_to(planner.prompt_builder)
        agent = SimpleAgent(
            llm=self._require_llm(),
            planner=planner,
            tool_executor=ToolExecutor(tool_registry),
            memory=WorkingMemory(),
            max_steps=agent_spec.max_steps,
            stateless=agent_spec.stateless
            if agent_spec.stateless is not None
            else False,
        )
        self._sync_role_description_from_content(
            agent,
            doc.prompts.content.model_dump(mode="json", exclude_none=True),
        )
        return agent

    def _build_tool_registry(self, tool_names: list[str]) -> ToolRegistry:
        registry = ToolRegistry()
        seen: set[str] = set()
        for tool_name in tool_names:
            if tool_name not in self.tool_classes:
                raise ConfigurationError(
                    f"Unknown tool {tool_name!r} in agent config; supported tools: "
                    f"{sorted(self.tool_classes)}."
                )
            if tool_name in seen:
                logger.warning("Duplicate tool %r in agent config, skipping", tool_name)
                continue
            seen.add(tool_name)
            registry.register_tool(self.tool_classes[tool_name]())
        return registry

    def _build_planner(
        self, planner_type: str, tool_registry: ToolRegistry
    ) -> AbstractPlanner:
        if planner_type in self.planner_classes:
            llm = self._require_llm()
            cls = self.planner_classes[planner_type]
            return cls(llm, tool_registry, provider=provider_from_llm(llm))
        llm = self._require_llm()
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
            return SimpleReActPlanner(
                llm, tool_registry, provider=provider_from_llm(llm)
            )
        raise ConfigurationError(
            f"Unknown planner_type {planner_type!r}; supported values are "
            "ReActPlanner, SimpleReActPlanner, and MultiActionReActPlanner."
        )

    def _sync_role_description_from_content(
        self,
        agent: BaseAgent,
        prompts: Dict[str, Any],
    ) -> None:
        """Align agent.role_description with loaded prompt content."""
        from fairlib.core.prompts.store import ROLE_DEFINITION_KEY

        if ROLE_DEFINITION_KEY in prompts:
            role_raw = prompts.get(ROLE_DEFINITION_KEY)
            if role_raw:
                agent.role_description = role_raw
            else:
                agent.role_description = ""

    def _force_worker_stateless(
        self,
        worker_name: str,
        worker: BaseAgent,
        *,
        explicit_false: bool = False,
    ) -> None:
        if explicit_false:
            logger.warning(
                "Worker %r had stateless=False in config; forcing stateless=True",
                worker_name,
            )
        worker.stateless = True

    def _write_document(
        self,
        config: Dict[str, Any],
        path: str,
        *,
        output_format: str | None = None,
    ) -> None:
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        resolved = output_format or self._infer_format(filepath)
        if resolved not in _ALLOWED_OUTPUT_FORMATS:
            raise ConfigurationError(
                f"Unsupported config output format {resolved!r}; "
                f"expected one of {sorted(_ALLOWED_OUTPUT_FORMATS)}."
            )
        if resolved == "yaml":
            filepath.write_text(
                yaml.safe_dump(config, sort_keys=True, allow_unicode=True),
                encoding="utf-8",
            )
        else:
            filepath.write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        logger.info("Saved agent configuration to %s", filepath)

    def _infer_format(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            return "yaml"
        return "json"


# Module-level default factory helpers for backward-compatible free functions.
_default_factory: AgentFactory | None = None


def _factory_for(llm: AbstractChatModel) -> AgentFactory:
    return AgentFactory(llm)
