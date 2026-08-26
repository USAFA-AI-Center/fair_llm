# fairlib/modules/agent/factory.py
"""
The agent factory: build agents from config files, and save them back.

Prompts, model audit metadata, and agent construction share one wire format
with fair_prompt_optimizer. The model section and resolved_settings are
audit metadata for diffing and optimization provenance; load paths use the
caller-supplied llm and do not reconstruct adapters from the saved model
section.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import ValidationError

from fairlib.core.agent_config import (
    CONFIG_RECURSION_MSG,
    AgentConfigDocument,
    AgentSpec,
    DefaultModelOverlay,
    ModelSection,
    MultiAgentConfigDocument,
    PromptsSection,
    ResolvedSettings,
    SanitizerSettings,
    StreamingSettings,
    ToolDispatchSettings,
    _wrap_validation_error,
    new_snapshot_id,
    new_snapshot_metadata,
    parse_agent_document,
    parse_config_file_text,
    parse_multi_agent_document,
    validate_config_version,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.events import PromptsReloadedEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.prompts import PromptBuilder
from fairlib.core.prompts.models import PromptCapture, PromptContent
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.parse_helpers import provider_from_llm
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

logger = logging.getLogger(__name__)

_ALLOWED_OUTPUT_FORMATS = frozenset({"json", "yaml"})
_BUILTIN_PLANNER_CLASSES: Dict[str, type] = {
    "ReActPlanner": ReActPlanner,
    "SimpleReActPlanner": SimpleReActPlanner,
    "MultiActionReActPlanner": MultiActionReActPlanner,
}
_BUILTIN_TOOL_CLASSES: Dict[str, type] = {"SafeCalculatorTool": SafeCalculatorTool}


def extract_prompt_relevant_settings() -> ResolvedSettings:
    """Return the AppSettings slice that affects prompt assembly at runtime."""
    try:
        from fairlib.core.config import settings

        default_model = settings.default_model
        model_entry = settings.models.get(default_model)
        overlay = DefaultModelOverlay(
            default_model=default_model,
            model_alias=default_model,
        )
        if model_entry is not None:
            overlay = DefaultModelOverlay(
                default_model=default_model,
                model_alias=default_model,
                provider=model_entry.provider,
                model_name=model_entry.model_name,
            )
        return ResolvedSettings(
            sanitizer=SanitizerSettings(enabled=settings.sanitizer.enabled),
            streaming=StreamingSettings(enabled=settings.streaming.enabled),
            tool_dispatch=ToolDispatchSettings(
                max_actions_per_turn=settings.tool_dispatch.max_actions_per_turn,
                parallel_read_only=settings.tool_dispatch.parallel_read_only,
                max_parallel_tools=settings.tool_dispatch.max_parallel_tools,
            ),
            default_model=overlay,
        )
    except AttributeError as exc:
        raise ConfigurationError(
            f"Cannot read prompt-relevant settings: {exc}"
        ) from exc
    except (ImportError, FileNotFoundError, ConfigurationError) as exc:
        raise ConfigurationError(
            f"Prompt-relevant settings unavailable: {exc}"
        ) from exc


class AgentFactory:
    """Export and load agent configurations with injectable tool and planner maps."""

    def __init__(
        self,
        llm: AbstractChatModel | None = None,
        *,
        tool_classes: Dict[str, type] | None = None,
        planner_classes: Dict[str, type] | None = None,
        event_bus: AbstractEventBus | None = None,
    ) -> None:
        self.llm = llm
        self.tool_classes = (
            _BUILTIN_TOOL_CLASSES if tool_classes is None else tool_classes
        )
        self.planner_classes = (
            dict(_BUILTIN_PLANNER_CLASSES)
            if planner_classes is None
            else planner_classes
        )
        self.event_bus = event_bus

    @classmethod
    def read_document(cls, path: str) -> AgentConfigDocument | MultiAgentConfigDocument:
        """Parse and validate a config file once."""
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")
        text = filepath.read_text(encoding="utf-8")
        suffix = filepath.suffix.lower()
        source = str(filepath)
        config = parse_config_file_text(text, source=source, suffix=suffix)
        validate_config_version(config, source=source)
        try:
            if config.get("type") == "multi_agent":
                return parse_multi_agent_document(config)
            return parse_agent_document(config)
        except ValidationError as exc:
            raise _wrap_validation_error(exc, prefix="Invalid agent config: ") from exc
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc

    def export(self, agent: SimpleAgent) -> AgentConfigDocument:
        """Extract a typed config document from a running agent."""
        self._reject_fan_out_manager_export(agent)
        try:
            return self._export_agent_node(agent, stack=(), include_nested_workers=True)
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc

    def _reject_fan_out_manager_export(self, agent: SimpleAgent) -> None:
        """Fan-out managers must use export_multi / save_multi."""
        tool_registry = agent.planner.tool_registry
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
        for name, tool in manager.planner.tool_registry.get_all_tools().items():
            if isinstance(tool, WorkerAgentTool):
                workers[name] = self.export(tool.worker)
        manager_doc = self._export_agent_node(
            manager, stack=(), include_nested_workers=False
        )
        manager_doc.workers = workers
        return MultiAgentConfigDocument(
            version="1.1",
            type="multi_agent",
            manager=manager_doc,
            max_delegation_steps=manager.max_steps,
            metadata=new_snapshot_metadata(),
        )

    def save(
        self,
        agent: SimpleAgent,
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

    def load(self, path: str) -> SimpleAgent:
        """Load a single-agent config file."""
        doc = self.read_document(path)
        if isinstance(doc, MultiAgentConfigDocument):
            raise ConfigurationError(
                "Config file has type 'multi_agent'; use load_multi() instead of load()."
            )
        return self.from_document(doc)

    def load_multi(self, path: str) -> SimpleAgent:
        """Load a multi-agent config file."""
        doc = self.read_document(path)
        if not isinstance(doc, MultiAgentConfigDocument):
            raise ConfigurationError(
                "Config file is not a multi-agent document; use load() instead."
            )
        return self.from_multi_document(doc)

    def from_document(self, doc: AgentConfigDocument) -> SimpleAgent:
        """Build an agent from a validated document."""
        return self._build_from_document(doc)

    def from_multi_document(self, doc: MultiAgentConfigDocument) -> SimpleAgent:
        """Build a fan-out manager from a validated multi-agent document."""
        worker_tools = self._build_worker_tools(doc.manager.workers)
        worker_names = set(doc.manager.workers.keys())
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
        self._sync_role_description_from_content(manager, doc.manager.prompts.content)
        return manager

    def load_prompts_into(self, agent: SimpleAgent, path: str) -> None:
        """Hot-reload prompt content from a config file into a running agent."""
        doc = self.read_document(path)
        if isinstance(doc, MultiAgentConfigDocument):
            raise ConfigurationError(
                "Config file has type 'multi_agent'; hot-reload manager prompts "
                "from a single-agent config file, or edit manager.prompts and "
                "reload via load_multi_agent()."
            )
        content = doc.prompts.content
        planner = agent.planner
        content.apply_to(planner.prompt_builder)
        if hasattr(planner, "invalidate_prompt_cache"):
            planner.invalidate_prompt_cache()
        self._sync_role_description_from_content(agent, content)
        if self.event_bus is not None:
            self.event_bus.emit(
                PromptsReloadedEvent(
                    agent_type=agent.__class__.__name__,
                    agent_role=agent.role_description or "",
                    source_path=str(path),
                    content=content,
                )
            )
        logger.info("Loaded prompts into agent from %s", path)

    def _export_agent_node(
        self,
        agent: SimpleAgent,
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

        prompts = self._export_prompts(agent)
        tools = [
            tool.__class__.__name__
            for tool in agent.planner.tool_registry.get_all_tools().values()
            if not isinstance(tool, WorkerAgentTool)
        ]
        planner = agent.planner
        agent_spec = AgentSpec(
            agent_type=agent.__class__.__name__,
            planner_type=planner.__class__.__name__,
            tools=tools,
            max_steps=agent.max_steps,
            stateless=bool(agent.stateless),
        )
        described = agent.llm.describe_config()
        model = ModelSection(
            adapter=described.adapter,
            model_name=described.model_name,
            provider=described.provider,
            adapter_kwargs=dict(described.adapter_kwargs),
        )
        workers: Dict[str, AgentConfigDocument] = {}
        if include_nested_workers:
            for name, tool in agent.planner.tool_registry.get_all_tools().items():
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

    def _export_prompts(self, agent: SimpleAgent) -> PromptsSection:
        planner = agent.planner
        capture = planner.capture_prompt_configuration()
        if not isinstance(capture, PromptCapture):
            raise ConfigurationError(
                "capture_prompt_configuration() must return PromptCapture; "
                f"got {type(capture).__name__}."
            )
        return capture.to_prompts_section()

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
        self._sync_role_description_from_content(agent, doc.prompts.content)
        return agent

    def _build_worker_tools(
        self, workers: Dict[str, AgentConfigDocument]
    ) -> list[WorkerAgentTool]:
        worker_tools: list[WorkerAgentTool] = []
        for worker_name, worker_doc in workers.items():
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
        return worker_tools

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
                raise ConfigurationError(
                    f"Duplicate tool {tool_name!r} in agent config."
                )
            seen.add(tool_name)
            registry.register_tool(self.tool_classes[tool_name]())
        return registry

    def _build_planner(
        self, planner_type: str, tool_registry: ToolRegistry
    ) -> AbstractPlanner:
        if planner_type not in self.planner_classes:
            raise ConfigurationError(
                f"Unknown planner_type {planner_type!r}; supported values are "
                f"{sorted(self.planner_classes)}."
            )
        llm = self._require_llm()
        cls = self.planner_classes[planner_type]
        try:
            return cls(llm, tool_registry, provider=provider_from_llm(llm))
        except TypeError as exc:
            raise ConfigurationError(
                f"Cannot construct planner {planner_type!r}: {exc}"
            ) from exc

    def _sync_role_description_from_content(
        self,
        agent: SimpleAgent,
        content: PromptContent,
    ) -> None:
        """Align agent.role_description with loaded prompt content when present."""
        if content.role_definition is not None:
            agent.role_description = content.role_definition

    def _force_worker_stateless(
        self,
        worker_name: str,
        worker: SimpleAgent,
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


def extract_config(agent: SimpleAgent) -> Dict[str, Any]:
    """Extract complete configuration from a running agent."""
    return AgentFactory().export(agent).model_dump(mode="json")


def extract_multi_agent_config(manager: SimpleAgent) -> Dict[str, Any]:
    """Extract complete configuration from a fan-out manager."""
    return AgentFactory().export_multi(manager).model_dump(mode="json")


def save_agent_config(
    agent: SimpleAgent,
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


def load_agent(path: str, llm: AbstractChatModel) -> SimpleAgent:
    """Load an agent configuration and return a fully constructed agent."""
    return AgentFactory(llm).load(path)


def load_prompts_into_agent(path: str, agent: SimpleAgent) -> None:
    """Load prompts from a config file into an existing agent."""
    AgentFactory().load_prompts_into(agent, path)


def load_multi_agent(path: str, llm: AbstractChatModel) -> SimpleAgent:
    """Load a multi-agent configuration and return a fan-out manager."""
    return AgentFactory(llm).load_multi(path)


__all__ = [
    "AgentFactory",
    "extract_config",
    "extract_multi_agent_config",
    "extract_prompt_relevant_settings",
    "save_agent_config",
    "save_multi_agent_config",
    "load_agent",
    "load_prompts_into_agent",
    "load_multi_agent",
]
