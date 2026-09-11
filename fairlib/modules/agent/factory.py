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
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import ValidationError

from fairlib.core.agent_config import (
    CONFIG_RECURSION_MSG,
    AgentConfigDocument,
    AgentSpec,
    DefaultModelOverlay,
    ModelSection,
    MultiAgentConfigDocument,
    ResolvedSettings,
    SanitizerRecord,
    StreamingRecord,
    ToolDispatchRecord,
    _wrap_validation_error,
    new_snapshot_id,
    new_snapshot_metadata,
    parse_agent_document,
    parse_config_file_text,
    parse_multi_agent_document,
    validate_config_version,
)
from fairlib.core.budget import CostBudget
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.events import PromptsReloadedEvent
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.limits import exception_text, limit
from fairlib.core.log import get_logger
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
from fairlib.modules.planning.base_text_planner import BaseTextPlanner
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.parse_helpers import provider_from_llm
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

logger = get_logger(__name__)

_ALLOWED_OUTPUT_FORMATS = frozenset({"json", "yaml"})
_DEFAULT_PLANNER_TYPE = "SimpleReActPlanner"
_DEFAULT_MAX_STEPS = 10
_BUILTIN_PLANNER_CLASSES: Dict[str, type] = {
    "ReActPlanner": ReActPlanner,
    "SimpleReActPlanner": SimpleReActPlanner,
    "MultiActionReActPlanner": MultiActionReActPlanner,
}
_BUILTIN_TOOL_CLASSES: Dict[str, type] = {"SafeCalculatorTool": SafeCalculatorTool}
_MANAGER_PLANNER_TYPE = MultiActionReActPlanner.__name__


def _within_step_ceiling(value: int, key: str) -> int:
    """Reject a step count above limits.agent.max_steps_ceiling when one is set.

    Every step is an LLM call, so a deployment may cap the step counts a
    hand-edited config file can ask for. The shipped setting is 0, unlimited.
    """
    ceiling = limit("limits", "agent", "max_steps_ceiling")
    if ceiling and value > ceiling:
        raise ConfigurationError(
            f"'{key}' must be at most {ceiling} "
            f"(limits.agent.max_steps_ceiling); got {value}."
        )
    return value


def _resolved_settings_from_capture(capture: PromptCapture) -> ResolvedSettings:
    """Build resolved_settings from planner capture plus global AppSettings."""
    if capture.sanitizer_enabled is None:
        raise ConfigurationError(
            "Planner capture_prompt_configuration() must report sanitizer_enabled."
        )
    if capture.stream_enabled is None:
        raise ConfigurationError(
            "Planner capture_prompt_configuration() must report stream_enabled."
        )
    if capture.max_actions_per_turn is None:
        raise ConfigurationError(
            "Planner capture_prompt_configuration() must report max_actions_per_turn."
        )
    try:
        from fairlib.core.config import settings

        default_model = settings.default_model
        model_entry = settings.models.get(default_model)
        overlay = DefaultModelOverlay(default_model=default_model)
        if model_entry is not None:
            overlay = DefaultModelOverlay(
                default_model=default_model,
                provider=model_entry.provider,
                model_name=model_entry.model_name,
            )
        return ResolvedSettings(
            sanitizer=SanitizerRecord(enabled=capture.sanitizer_enabled),
            streaming=StreamingRecord(enabled=capture.stream_enabled),
            tool_dispatch=ToolDispatchRecord(
                max_actions_per_turn=capture.max_actions_per_turn,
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


def _enrich_capture(agent: SimpleAgent, capture: PromptCapture) -> PromptCapture:
    """Record the effective max_actions_per_turn ceiling for export.

    The planner reports its own ceiling (or None when it has none). The agent
    always has a concrete ceiling. Export stores min(planner, agent) so the
    audit value matches what SimpleAgent enforces on each turn.
    """
    agent_ceiling = agent.max_actions_per_turn
    planner_ceiling = capture.max_actions_per_turn
    if planner_ceiling is None:
        effective = agent_ceiling
    else:
        effective = min(int(planner_ceiling), agent_ceiling)
    if capture.max_actions_per_turn == effective:
        return capture
    return capture.model_copy(update={"max_actions_per_turn": effective})


def _export_tool_registry(agent: SimpleAgent) -> AbstractToolRegistry:
    """Return the executor registry after verifying planner alignment."""
    registry = agent.tool_executor.tool_registry
    planner = agent.planner
    if isinstance(planner, BaseTextPlanner):
        planner_registry = planner.tool_registry
        if planner_registry is not registry:
            raise ConfigurationError(
                "Cannot export agent config: planner.tool_registry and "
                "tool_executor.tool_registry must be the same object. After "
                "swapping the planner registry, update the executor to match."
            )
    return registry


class AgentFactory:
    """Export and load agent configurations with injectable tool and planner maps."""

    def __init__(
        self,
        llm: AbstractChatModel | None = None,
        *,
        tool_classes: Dict[str, type] | None = None,
        planner_classes: Dict[str, type] | None = None,
    ) -> None:
        """Store an optional LLM and injectable tool/planner class maps."""
        self.llm = llm
        self.tool_classes = (
            dict(_BUILTIN_TOOL_CLASSES) if tool_classes is None else tool_classes
        )
        self.planner_classes = (
            dict(_BUILTIN_PLANNER_CLASSES)
            if planner_classes is None
            else planner_classes
        )

    @classmethod
    def read_document(cls, path: str) -> AgentConfigDocument | MultiAgentConfigDocument:
        """Parse and validate a config file once."""
        filepath = Path(path)
        try:
            text = filepath.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise
        except UnicodeDecodeError as exc:
            raise ConfigurationError(
                f"Config file {filepath} is not valid UTF-8: {exc}"
            ) from exc
        except OSError as exc:
            raise ConfigurationError(
                f"Cannot read config file {filepath}: {exc}"
            ) from exc
        except ValueError as exc:
            raise ConfigurationError(
                f"Cannot read config file {filepath}: {exc}"
            ) from exc
        suffix = filepath.suffix.lower()
        source = str(filepath)
        config = parse_config_file_text(text, source=source, suffix=suffix)
        validate_config_version(config, source=source)
        try:
            if config.get("type") == "multi_agent":
                return parse_multi_agent_document(config)
            return parse_agent_document(config)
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
        registry = _export_tool_registry(agent)
        for tool in registry.get_all_tools().values():
            if isinstance(tool, WorkerAgentTool):
                raise ConfigurationError(
                    "Agent has worker tools in its registry; use "
                    "save_multi_agent_config() / export_multi() instead of "
                    "save_agent_config() / export()."
                )

    def export_multi(self, manager: SimpleAgent) -> MultiAgentConfigDocument:
        """Extract a fan-out manager configuration."""
        manager_registry = _export_tool_registry(manager)
        worker_tools = [
            (name, tool)
            for name, tool in manager_registry.get_all_tools().items()
            if isinstance(tool, WorkerAgentTool)
        ]
        if not worker_tools:
            raise ConfigurationError(
                "Agent has no worker tools; use save_agent_config() instead of "
                "save_multi_agent_config() / export_multi()."
            )
        try:
            workers: Dict[str, AgentConfigDocument] = {}
            for name, tool in worker_tools:
                workers[name] = self._export_agent_node(
                    tool.worker,
                    stack=(),
                    include_nested_workers=True,
                    description=tool.description,
                    is_worker=True,
                )
            manager_doc = self._export_agent_node(
                manager,
                stack=(),
                include_nested_workers=False,
                for_multi_agent_manager=True,
            )
            manager_doc.workers = workers
            return MultiAgentConfigDocument(
                version="1.2",
                type="multi_agent",
                manager=manager_doc,
                max_delegation_steps=manager.max_steps,
                metadata=new_snapshot_metadata(),
            )
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc

    def save(
        self,
        agent: SimpleAgent,
        path: str,
        *,
        output_format: str | None = None,
    ) -> AgentConfigDocument:
        """Save an agent config to JSON or YAML."""
        doc = self.export(agent)
        self._write_document(doc, path, output_format=output_format)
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
        self._write_document(doc, path, output_format=output_format)
        return doc

    def _require_llm(self) -> AbstractChatModel:
        """Return the factory LLM or raise when load operations need one."""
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
        manager_spec = doc.manager.agent
        if (
            "stateless" in manager_spec.model_fields_set
            and manager_spec.stateless is not None
        ):
            raise ConfigurationError(
                "manager.agent.stateless cannot be honored; omit the field "
                "(managers are always stateful)."
            )
        if (
            manager_spec.planner_type is not None
            and manager_spec.planner_type != _MANAGER_PLANNER_TYPE
        ):
            raise ConfigurationError(
                f"manager.agent.planner_type must be {_MANAGER_PLANNER_TYPE!r}; "
                f"got {manager_spec.planner_type!r}."
            )
        if (
            "max_steps" in manager_spec.model_fields_set
            and manager_spec.max_steps is not None
            and manager_spec.max_steps != doc.max_delegation_steps
        ):
            raise ConfigurationError(
                "manager.agent.max_steps must match max_delegation_steps when present."
            )
        worker_budget = CostBudget.from_settings()
        worker_security = self._build_security_manager()
        worker_tools = self._build_worker_tools(
            doc.manager.workers,
            budget=worker_budget,
            security=worker_security,
        )
        tool_registry = self._build_tool_registry(doc.manager.agent.tools)
        for worker_tool in worker_tools:
            tool_registry.register_tool(worker_tool)
        self._ensure_registry_capability_bag(worker_security, tool_registry)
        prompt_builder = doc.manager.prompts.content.apply_to(PromptBuilder())
        manager = build_worker_manager(
            self._require_llm(),
            list(tool_registry.get_all_tools().values()),
            prompt_builder=prompt_builder,
            max_steps=_within_step_ceiling(
                doc.max_delegation_steps, "max_delegation_steps"
            ),
            security_manager=worker_security,
            capability_bag=worker_security.get_capability_bag(),
            budget=worker_budget,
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
        agent.planner.apply_prompt_configuration(content)
        self._sync_role_description_from_content(agent, content)
        agent.events.emit(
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
        description: str | None = None,
        for_multi_agent_manager: bool = False,
        is_worker: bool = False,
    ) -> AgentConfigDocument:
        """Serialize one agent node, optionally forcing worker-stateless export."""
        agent_id = id(agent)
        if agent_id in stack:
            raise ConfigurationError(
                "Cycle detected while exporting worker agent configs."
            )
        stack = stack + (agent_id,)

        try:
            planner = agent.planner
            registry = _export_tool_registry(agent)
            tools = [
                tool.__class__.__name__
                for tool in registry.get_all_tools().values()
                if not isinstance(tool, WorkerAgentTool)
            ]
            capture = planner.capture_prompt_configuration()
            if not isinstance(capture, PromptCapture):
                raise ConfigurationError(
                    "capture_prompt_configuration() must return PromptCapture; "
                    f"got {type(capture).__name__}."
                )
            capture = _enrich_capture(agent, capture)
            prompts = capture.to_prompts_section()
            if for_multi_agent_manager:
                agent_spec = AgentSpec(tools=tools)
            else:
                effective_stateless = True if is_worker else bool(agent.stateless)
                agent_spec = AgentSpec(
                    planner_type=planner.__class__.__name__,
                    tools=tools,
                    max_steps=agent.max_steps,
                    stateless=effective_stateless,
                )
            try:
                described = agent.llm.describe_config()
            except FairlibError:
                raise
            except Exception as exc:
                raise ConfigurationError(
                    f"{type(agent.llm).__name__}.describe_config() failed during "
                    f"export: {exception_text(exc)}"
                ) from exc
            model = ModelSection(
                adapter=described.adapter,
                model_name=described.model_name,
                provider=described.provider,
                adapter_kwargs=dict(described.adapter_kwargs),
            )
            workers: Dict[str, AgentConfigDocument] = {}
            if include_nested_workers:
                for (
                    name,
                    tool,
                ) in registry.get_all_tools().items():
                    if isinstance(tool, WorkerAgentTool):
                        workers[name] = self._export_agent_node(
                            tool.worker,
                            stack=stack,
                            include_nested_workers=True,
                            description=tool.description,
                            is_worker=True,
                        )
            return AgentConfigDocument(
                version="1.2",
                type="agent",
                snapshot_id=new_snapshot_id(),
                description=description,
                prompts=prompts,
                model=model,
                agent=agent_spec,
                resolved_settings=_resolved_settings_from_capture(capture),
                metadata=new_snapshot_metadata(),
                workers=workers,
            )
        except ValidationError as exc:
            raise _wrap_validation_error(
                exc, prefix="Invalid agent config export: "
            ) from exc

    def _build_from_document(
        self,
        doc: AgentConfigDocument,
        *,
        budget: Optional[CostBudget] = None,
        security: Optional[BasicSecurityManager] = None,
        attach_capability_bag: bool = True,
    ) -> SimpleAgent:
        """Construct a SimpleAgent (and nested workers) from one document.

        Multi-agent trees share one CostBudget and one security manager so a
        shared LLM bind and EXTERNAL ceiling apply to the whole run.
        """
        agent_spec = doc.agent
        planner_type = (
            agent_spec.planner_type
            if agent_spec.planner_type is not None
            else _DEFAULT_PLANNER_TYPE
        )
        max_steps = _within_step_ceiling(
            agent_spec.max_steps
            if agent_spec.max_steps is not None
            else _DEFAULT_MAX_STEPS,
            "max_steps",
        )
        if budget is None:
            budget = CostBudget.from_settings()
        if security is None:
            security = self._build_security_manager()
        tool_registry = self._build_tool_registry(agent_spec.tools)
        for worker_name, worker_doc in doc.workers.items():
            # Nested single-agent workers share the EXTERNAL budget via a
            # non-owning clone so their arun() begin_run() cannot reset the
            # parent counter. Multi-agent load_multi keeps the same object
            # through _build_worker_tools so build_worker_manager can
            # propagate and install its own empty-bag clones.
            worker = self._build_from_document(
                worker_doc,
                budget=budget,
                security=security.with_capability_bag(security.get_capability_bag()),
            )
            tool_registry.register_tool(
                self._wrap_worker_tool(worker_name, worker, worker_doc)
            )
        if attach_capability_bag:
            self._ensure_registry_capability_bag(security, tool_registry)
        planner = self._build_planner(planner_type, tool_registry)
        planner.apply_prompt_configuration(doc.prompts.content)
        agent = SimpleAgent(
            llm=self._require_llm(),
            planner=planner,
            tool_executor=ToolExecutor(tool_registry, security_manager=security),
            memory=WorkingMemory(),
            max_steps=max_steps,
            stateless=agent_spec.stateless
            if agent_spec.stateless is not None
            else False,
            budget=budget,
        )
        self._sync_role_description_from_content(agent, doc.prompts.content)
        return agent

    def _build_security_manager(self) -> BasicSecurityManager:
        """Attach a BasicSecurityManager from AppSettings (egress + EXTERNAL)."""
        from fairlib.core.config import settings

        return BasicSecurityManager.from_settings(settings)

    def _ensure_registry_capability_bag(
        self,
        security: BasicSecurityManager,
        tool_registry: ToolRegistry,
    ) -> None:
        """Install a non-None bag granting tools, model, and declared hosts.

        Factory defaults previously left capability_bag=None so every
        check_tool_capability was a no-op. A tools-only bag then default-denied
        models/hosts/paths. When the caller did not attach a bag, grant every
        registered tool name and required_capability tag, nested worker tools,
        the factory LLM model id, and static network_egress / LLM egress hosts
        so checks are enforced without denying the configured agent.
        """
        if security.get_capability_bag() is not None:
            return
        from fairlib.core.capability_bag import CapabilityBag

        tools: set[str] = set()
        hosts: set[str] = set()
        models: set[str] = set()
        path_prefixes: set[str] = set()
        self._collect_registry_grants(
            tool_registry,
            tools=tools,
            hosts=hosts,
            models=models,
            path_prefixes=path_prefixes,
        )
        model_id = self._factory_model_id()
        if model_id:
            models.add(model_id)
        for host, port in self._factory_llm_hosts():
            hosts.add(f"{host}:{int(port)}")
        security.set_capability_bag(
            CapabilityBag.from_grants(
                tools=tools,
                hosts=hosts,
                models=models,
                path_prefixes=path_prefixes,
            )
        )

    def _factory_model_id(self) -> Optional[str]:
        """Resolve the factory LLM model id for default bag grants."""
        llm = self.llm
        if llm is None:
            return None
        model = getattr(llm, "model_name", None)
        if isinstance(model, str) and model:
            return model
        describe = getattr(llm, "describe_config", None)
        if not callable(describe):
            return None
        try:
            name = describe().model_name
        except Exception:
            return None
        return name if isinstance(name, str) and name else None

    def _factory_llm_hosts(self) -> list[tuple[str, int]]:
        """Static egress hosts the factory LLM adapter may contact."""
        llm = self.llm
        if llm is None:
            return []
        from fairlib.modules.mal.egress_targets import declared_egress_for_llm

        declared = declared_egress_for_llm(llm)
        if not declared:
            return []
        return [(str(host), int(port)) for host, port in declared if host]

    def _collect_registry_grants(
        self,
        tool_registry: ToolRegistry,
        *,
        tools: set[str],
        hosts: set[str],
        models: set[str],
        path_prefixes: set[str],
        visited: Optional[set[int]] = None,
    ) -> None:
        """Accumulate tool/host/model/path grants from a registry (nested workers)."""
        if visited is None:
            visited = set()
        reg_id = id(tool_registry)
        if reg_id in visited:
            return
        visited.add(reg_id)
        from fairlib.modules.agent.worker_tool import WorkerAgentTool

        for tool in tool_registry.get_all_tools().values():
            name = getattr(tool, "name", None)
            if isinstance(name, str) and name:
                tools.add(name)
            cap = getattr(tool, "required_capability", None)
            if isinstance(cap, str) and cap:
                tools.add(cap)
            egress = getattr(tool, "network_egress", None)
            if egress:
                for item in egress:
                    if (
                        isinstance(item, (tuple, list))
                        and len(item) == 2
                        and item[0]
                    ):
                        hosts.add(f"{item[0]}:{int(item[1])}")
            root = getattr(tool, "root", None)
            if isinstance(root, str) and root:
                path_prefixes.add(root)
            elif root is not None:
                root_s = str(root)
                if root_s:
                    path_prefixes.add(root_s)
            if isinstance(tool, WorkerAgentTool):
                worker = tool.worker
                model_id = tool._worker_model_id()
                if model_id:
                    models.add(model_id)
                executor = getattr(worker, "tool_executor", None)
                nested_reg = (
                    getattr(executor, "tool_registry", None)
                    if executor is not None
                    else None
                )
                if nested_reg is None:
                    planner = getattr(worker, "planner", None)
                    nested_reg = getattr(planner, "tool_registry", None)
                if nested_reg is not None:
                    self._collect_registry_grants(
                        nested_reg,
                        tools=tools,
                        hosts=hosts,
                        models=models,
                        path_prefixes=path_prefixes,
                        visited=visited,
                    )

    def _build_worker_tools(
        self,
        workers: Dict[str, AgentConfigDocument],
        *,
        budget: Optional[CostBudget] = None,
        security: Optional[BasicSecurityManager] = None,
    ) -> list[WorkerAgentTool]:
        """Build WorkerAgentTool wrappers for every nested worker document."""
        worker_tools: list[WorkerAgentTool] = []
        shared_budget = budget if budget is not None else CostBudget.from_settings()
        shared_security = (
            security if security is not None else self._build_security_manager()
        )
        for worker_name, worker_doc in workers.items():
            # Shared SM object (EXTERNAL ceiling); bag is attached once on the
            # manager registry after all workers are registered.
            worker = self._build_from_document(
                worker_doc,
                budget=shared_budget,
                security=shared_security,
                attach_capability_bag=False,
            )
            worker_tools.append(self._wrap_worker_tool(worker_name, worker, worker_doc))
        if not worker_tools:
            raise ConfigurationError("Multi-agent config defines no workers.")
        return worker_tools

    def _wrap_worker_tool(
        self,
        worker_name: str,
        worker: SimpleAgent,
        worker_doc: AgentConfigDocument,
    ) -> WorkerAgentTool:
        """Force worker-stateless and wrap a loaded worker as a tool."""
        explicit_false = (
            "stateless" in worker_doc.agent.model_fields_set
            and worker_doc.agent.stateless is False
        )
        self._force_worker_stateless(
            worker_name,
            worker,
            explicit_false=explicit_false,
        )
        description = worker_doc.description
        if description is None:
            description = worker.role_description
        if description is None:
            description = worker_name
        return WorkerAgentTool(worker, name=worker_name, description=description)

    def _build_tool_registry(self, tool_names: list[str]) -> ToolRegistry:
        """Instantiate tools from the injectable tool_classes map."""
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
            try:
                registry.register_tool(self.tool_classes[tool_name]())
            except TypeError as exc:
                raise ConfigurationError(
                    f"Cannot construct tool {tool_name!r} from tool_classes: "
                    f"{exception_text(exc)}"
                ) from exc
        return registry

    def _build_planner(
        self, planner_type: str, tool_registry: ToolRegistry
    ) -> AbstractPlanner:
        """Construct a planner from the injectable planner_classes map."""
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
                f"Cannot construct planner {planner_type!r}: {exception_text(exc)}"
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
        """Ensure nested workers run stateless; warn when config said otherwise."""
        if explicit_false:
            logger.warning(
                "Worker %r had stateless=False in config; forcing stateless=True",
                worker_name,
            )
        worker.stateless = True

    def _write_document(
        self,
        doc: AgentConfigDocument | MultiAgentConfigDocument,
        path: str,
        *,
        output_format: str | None = None,
    ) -> None:
        """Serialize a config document to JSON or YAML on disk."""
        filepath = Path(path)
        if "\x00" in str(filepath):
            raise ConfigurationError(
                f"Config path must not contain a NUL byte: {path!r}."
            )
        try:
            filepath.parent.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            raise ConfigurationError(
                f"Cannot create config directory for {filepath}: {exc}"
            ) from exc
        resolved = output_format or self._infer_format(filepath)
        if resolved not in _ALLOWED_OUTPUT_FORMATS:
            raise ConfigurationError(
                f"Unsupported config output format {resolved!r}; "
                f"expected one of {sorted(_ALLOWED_OUTPUT_FORMATS)}."
            )
        try:
            config = doc.model_dump(mode="json", exclude_none=True)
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
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"Cannot serialize agent config for {filepath}: {exc}"
            ) from exc
        except OSError as exc:
            raise ConfigurationError(
                f"Cannot write config file {filepath}: {exc}"
            ) from exc
        logger.info("Saved agent configuration to %s", filepath)

    def _infer_format(self, path: Path) -> str:
        """Choose json or yaml from the destination file suffix."""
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
    "save_agent_config",
    "save_multi_agent_config",
    "load_agent",
    "load_prompts_into_agent",
    "load_multi_agent",
]
