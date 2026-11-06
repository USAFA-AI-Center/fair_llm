# <NOT_REVIEWED>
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
from collections.abc import Callable, Iterator, Mapping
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
    PlannerRecord,
    PromptsRecord,
    ResolvedSettings,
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
from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.construction import checked_binding, constructed, named_signature
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.events import PromptsReloadedEvent
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    limit,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.persistence import write_text_atomic
from fairlib.core.prompts import PromptBuilder
from fairlib.core.prompts.models import PromptCapture, PromptContent, PromptsSection
from fairlib.core.security_context import _bag_of
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.agent.simple_agent import (
    SimpleAgent,
    require_shared_llm,
    require_shared_tool_registry,
)
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from fairlib.modules.security.local_workspace import LocalWorkspace

logger = get_logger(__name__)

_ALLOWED_OUTPUT_FORMATS = frozenset({"json", "yaml"})
_DEFAULT_PLANNER_TYPE = "ReActPlanner"
_DEFAULT_MAX_STEPS = 10
_BUILTIN_PLANNER_CLASSES: Dict[str, type] = {"ReActPlanner": ReActPlanner}
_MANAGER_PLANNER_TYPE = ReActPlanner.__name__


def _built_by_name(what: str, rule: str, cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Build a class a document names, what names it and rule what it must take.

    A class that cannot take the arguments is refused before it runs, and a failure
    inside its constructor is read by constructed.
    """
    checked_binding(named_signature(cls, what), what, rule, *args, **kwargs)
    return constructed(lambda: cls(*args, **kwargs), f"Constructing {what}")


def _advanced_calculus_tool_class() -> type:
    """AdvancedCalculusTool, imported when a config file names it.

    SymPy is the math extra, so the factory imports without it and only a
    file that names this tool raises MissingExtraError.
    """
    from fairlib.modules.action.tools.advanced_calculus_tool import (
        AdvancedCalculusTool,
    )

    return AdvancedCalculusTool


_BUILTIN_TOOL_LOADERS: Dict[str, Callable[[], type]] = {
    "SafeCalculatorTool": lambda: SafeCalculatorTool,
    "AdvancedCalculusTool": _advanced_calculus_tool_class,
}


class _BuiltinToolClasses(Mapping[str, type]):
    """The default tool_classes: every shipped tool that builds with no arguments.

    A saved file records each tool by its class name and load builds it with
    no arguments, so these are the shipped tools a file can name. A class is
    imported when it is looked up, so a tool that needs an optional extra
    costs nothing until a file names it.
    """

    def __getitem__(self, name: str) -> type:
        return _BUILTIN_TOOL_LOADERS[name]()

    def __iter__(self) -> Iterator[str]:
        return iter(_BUILTIN_TOOL_LOADERS)

    def __len__(self) -> int:
        return len(_BUILTIN_TOOL_LOADERS)

    def __contains__(self, name: object) -> bool:
        return name in _BUILTIN_TOOL_LOADERS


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


def _prompts_record_from_capture(capture: PromptCapture) -> Optional[PromptsRecord]:
    """The prompts record a capture reports, or None when it reports no switch."""
    if capture.temporal_context is None:
        return None
    return PromptsRecord(
        temporal_context=capture.temporal_context,
        temporal_context_time=capture.temporal_context_time,
    )


def _planner_record_from_capture(capture: PromptCapture) -> Optional[PlannerRecord]:
    """The planner record a capture reports, or None when it reports no switch."""
    if capture.constrained_decoding is None:
        return None
    return PlannerRecord.model_validate(
        {"constrained_decoding": capture.constrained_decoding}
    )


def _exported_prompts(capture: PromptCapture) -> PromptsSection:
    """The prompts section an export writes: the capture's, its content pinned to the resolved switch.

    A loaded agent takes the constrained-decoding switch the exported agent
    resolved, whatever the settings say at load.
    """
    record = _planner_record_from_capture(capture)
    if record is None:
        return capture.to_prompts_section()
    pinned = capture.content.model_copy(
        update={"constrained_decoding": record.constrained_decoding}
    )
    return capture.model_copy(update={"content": pinned}).to_prompts_section()


def _apply_planner_switches(planner: AbstractPlanner, content: PromptContent) -> None:
    """Give planner the constrained-decoding switch content records.

    A manager's planner is built by build_worker_manager, which takes the
    prompt builder and the recorded count; the switch reaches it through its
    own prompt configuration, its other content kept as captured. A switch
    content leaves None is not recorded, and the planner keeps its own.
    """
    if content.constrained_decoding is None:
        return
    current = planner.capture_prompt_configuration().content
    planner.apply_prompt_configuration(
        current.model_copy(
            update={"constrained_decoding": content.constrained_decoding}
        )
    )


def _resolved_settings_from_capture(capture: PromptCapture) -> ResolvedSettings:
    """Build resolved_settings from planner capture plus global AppSettings."""
    if capture.stream_enabled is None:
        raise ConfigurationError(
            "Planner capture_prompt_configuration() must report stream_enabled."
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
            streaming=StreamingRecord(enabled=capture.stream_enabled),
            tool_dispatch=ToolDispatchRecord(
                parallel_read_only=settings.tool_dispatch.parallel_read_only,
                max_parallel_tools=settings.tool_dispatch.max_parallel_tools,
            ),
            default_model=overlay,
            prompts=_prompts_record_from_capture(capture),
            planner=_planner_record_from_capture(capture),
        )
    except AttributeError as exc:
        raise ConfigurationError(
            f"Cannot read prompt-relevant settings: {exception_text(exc)}"
        ) from exc
    except (ImportError, FileNotFoundError, ConfigurationError) as exc:
        raise ConfigurationError(
            f"Prompt-relevant settings unavailable: {exception_text(exc)}"
        ) from exc


def _exportable_worker(name: str, tool: WorkerAgentTool) -> SimpleAgent:
    """Return the worker behind tool when a config document can record it."""
    worker = tool.worker
    if not isinstance(worker, SimpleAgent):
        raise ConfigurationError(
            f"Worker '{name}' is a {type_name(worker)}; only a SimpleAgent "
            "has the planner and model an agent config records."
        )
    return worker


def _export_tool_registry(agent: SimpleAgent) -> ToolRegistry:
    """Return the executor registry after verifying planner alignment."""
    require_shared_tool_registry(agent.planner, agent.tool_executor)
    return agent.tool_executor.tool_registry


class AgentFactory:
    """Export and load agent configurations with injectable tool and planner maps.

    A saved file records each tool by its class name, and load builds it as
    cls() from tool_classes, a map from each name a file may give to its
    class. A map passed in replaces the default, which holds every shipped
    tool that builds with no arguments: SafeCalculatorTool and
    AdvancedCalculusTool (the math extra).

    Load constructs a planner class from planner_classes as
    cls(llm, tool_registry), adding the document's planner_keywords, and
    max_actions_per_turn= only when the document records a count. An export
    records the count when the planner's max_actions_per_turn states one,
    and the planner_keywords its capture reports, so a class takes each back
    as a keyword of the same name, and a class that states neither is
    constructed with the llm and the registry alone.

    A tool or planner class that cannot take what load passes it is refused at
    load with ConfigurationError before it runs, a class that states a count its
    constructor does not take among them. A raw failure inside its constructor is
    a ConfigurationError too; a FairlibError keeps its type, and an ImportError
    passes, since a missing extra must say what to install.
    """

    def __init__(
        self,
        llm: ChatModel | None = None,
        *,
        tool_classes: Dict[str, type] | None = None,
        planner_classes: Dict[str, type] | None = None,
        workspace: AbstractWorkspace | None = None,
    ) -> None:
        """Store an optional model, injectable tool/planner class maps and a workspace.

        workspace is where the runs of a loaded agent's security manager go; None
        means a LocalWorkspace, built when an agent is loaded.

        Raises:
            ConfigurationError: When llm is neither a ChatModel nor None, or
                workspace is neither an AbstractWorkspace nor None.
        """
        self.llm = None if llm is None else checked_chat_model(llm, "AgentFactory")
        if workspace is not None and not exact_isinstance(workspace, AbstractWorkspace):
            raise ConfigurationError(
                f"AgentFactory takes an AbstractWorkspace; got {type_name(workspace)}."
            )
        self._workspace = workspace
        self._settings_budget: Optional[CostBudget] = None
        self.tool_classes: Mapping[str, type] = (
            _BuiltinToolClasses() if tool_classes is None else tool_classes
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
                f"Config file {filepath} is not valid UTF-8: {exception_text(exc)}"
            ) from exc
        except OSError as exc:
            raise ConfigurationError(
                f"Cannot read config file {filepath}: {exception_text(exc)}"
            ) from exc
        except ValueError as exc:
            raise ConfigurationError(
                f"Cannot read config file {filepath}: {exception_text(exc)}"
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
        """Extract a typed config document from a running agent.

        The document holds the registered tools only, for an export reads
        outside a run and a tool source's tools are visible only inside one.
        """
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
        """Extract a fan-out manager configuration, its registered tools only (see export)."""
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
                    _exportable_worker(name, tool),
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
                version="1.4",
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

    def _require_llm(self) -> ChatModel:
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
        """Build a fan-out manager from a validated multi-agent document.

        Raises:
            ConfigurationError: When the document asks for what a manager
                cannot honor, the team cannot be wired under its grants, or
                the security manager's bag answer is refused while the team
                is built.
        """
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
        # A manager's planner reads its batch of delegations as JSON actions,
        # so the one keyword its record may hold names that format.
        manager_keywords = {"reply_format": ReplyFormat.JSON_ACTION.value}
        if manager_spec.planner_keywords not in ({}, manager_keywords):
            raise ConfigurationError(
                "manager.agent.planner_keywords must be empty or "
                f"{manager_keywords!r}, the format a manager's batch of "
                "delegations is read in; got "
                f"{bounded(repr(manager_spec.planner_keywords), 200)}."
            )
        if (
            "max_steps" in manager_spec.model_fields_set
            and manager_spec.max_steps is not None
            and manager_spec.max_steps != doc.max_delegation_steps
        ):
            raise ConfigurationError(
                "manager.agent.max_steps must match max_delegation_steps when present."
            )
        worker_budget = self._resolve_cost_budget(None)
        worker_security = self._build_security_manager()
        worker_tools = self._build_worker_tools(
            doc.manager.workers,
            budget=worker_budget,
            security=worker_security,
        )
        tool_registry = self._build_tool_registry(doc.manager.agent.tools)
        for worker_tool in worker_tools:
            tool_registry.register_tool(worker_tool)
        prompt_builder = doc.manager.prompts.content.apply_to(PromptBuilder())
        manager = build_worker_manager(
            self._require_llm(),
            list(tool_registry.get_all_tools().values()),
            prompt_builder=prompt_builder,
            max_steps=_within_step_ceiling(
                doc.max_delegation_steps, "max_delegation_steps"
            ),
            security_manager=worker_security,
            # The settings bag, when security.grants sets one, is the bag the
            # workers attenuate under; the manager's executor checks each
            # worker's tool name against it on every delegation.
            capability_bag=_bag_of(worker_security),
            budget=worker_budget,
            max_actions_per_turn=manager_spec.max_actions_per_turn,
        )
        _apply_planner_switches(manager.planner, doc.manager.prompts.content)
        return manager

    def load_prompts_into(self, agent: SimpleAgent, path: str) -> None:
        """Hot-reload prompt content from a config file into a running agent.

        The agent's role_description reads the planner's role, so a
        role_definition the file gives is the agent's role from then on.
        """
        doc = self.read_document(path)
        if isinstance(doc, MultiAgentConfigDocument):
            raise ConfigurationError(
                "Config file has type 'multi_agent'; hot-reload manager prompts "
                "from a single-agent config file, or edit manager.prompts and "
                "reload via load_multi_agent()."
            )
        content = doc.prompts.content
        agent.planner.apply_prompt_configuration(content)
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
            prompts = _exported_prompts(capture)
            # The count is read from the planner, never the agent's ceiling.
            count = planner.max_actions_per_turn
            if for_multi_agent_manager:
                agent_spec = AgentSpec(tools=tools, max_actions_per_turn=count)
            else:
                effective_stateless = True if is_worker else bool(agent.stateless)
                agent_spec = AgentSpec(
                    planner_type=planner.__class__.__name__,
                    planner_keywords=dict(capture.planner_keywords),
                    max_actions_per_turn=count,
                    tools=tools,
                    max_steps=agent.max_steps,
                    stateless=effective_stateless,
                )
            require_shared_llm(agent.planner, agent.llm)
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
                            _exportable_worker(name, tool),
                            stack=stack,
                            include_nested_workers=True,
                            description=tool.description,
                            is_worker=True,
                        )
            return AgentConfigDocument(
                version="1.4",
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
        security: Optional[SecurityManager] = None,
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
            budget = self._resolve_cost_budget(None)
        if security is None:
            security = self._build_security_manager()
        tool_registry = self._build_tool_registry(agent_spec.tools)
        for worker_name, worker_doc in doc.workers.items():
            # Nested workers share EXTERNAL via a non-owning clone so begin_run
            # cannot reset the parent counter.
            worker = self._build_from_document(
                worker_doc,
                budget=budget,
                security=security.with_capability_bag(_bag_of(security)),
            )
            tool_registry.register_tool(
                self._wrap_worker_tool(worker_name, worker, worker_doc)
            )
        planner = self._build_planner(planner_type, tool_registry, agent_spec)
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
        return agent

    def _resolve_cost_budget(
        self, budget: Optional[CostBudget]
    ) -> Optional[CostBudget]:
        """The budget given, else this factory's settings-built one, built once.

        Every build of one factory shares that budget, so a manager, its workers
        and later builds spend against one session ceiling. None when settings
        gate nothing.
        """
        if budget is not None:
            return budget
        if self._settings_budget is None:
            candidate = CostBudget.from_settings()
            if candidate.is_unbounded():
                return None
            self._settings_budget = candidate
        return self._settings_budget

    def _build_security_manager(self) -> SecurityManager:
        """Attach a SecurityManager from AppSettings (egress + EXTERNAL), on the factory's workspace."""
        from fairlib.core.config import settings

        return SecurityManager.from_settings(
            settings, LocalWorkspace() if self._workspace is None else self._workspace
        )

    def _build_worker_tools(
        self,
        workers: Dict[str, AgentConfigDocument],
        *,
        budget: Optional[CostBudget] = None,
        security: Optional[SecurityManager] = None,
    ) -> list[WorkerAgentTool]:
        """Build WorkerAgentTool wrappers for every nested worker document."""
        shared_budget = self._resolve_cost_budget(budget)
        shared_security = (
            security if security is not None else self._build_security_manager()
        )
        worker_tools: list[WorkerAgentTool] = []
        for worker_name, worker_doc in workers.items():
            worker = self._build_from_document(
                worker_doc,
                budget=shared_budget,
                security=shared_security,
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
            registry.register_tool(
                _built_by_name(
                    f"tool {tool_name!r} from tool_classes",
                    "a tool class named in a config file is built as cls()",
                    self.tool_classes[tool_name],
                )
            )
        return registry

    def _build_planner(
        self, planner_type: str, tool_registry: ToolRegistry, spec: AgentSpec
    ) -> AbstractPlanner:
        """Construct a planner from the injectable planner_classes map.

        The class takes the llm and the registry, plus spec's planner_keywords
        and max_actions_per_turn when spec records a count.
        """
        if planner_type not in self.planner_classes:
            raise ConfigurationError(
                f"Unknown planner_type {planner_type!r}; supported values are "
                f"{sorted(self.planner_classes)}."
            )
        llm = self._require_llm()
        recorded: Dict[str, Any] = dict(spec.planner_keywords)
        if spec.max_actions_per_turn is not None:
            recorded["max_actions_per_turn"] = spec.max_actions_per_turn
        return _built_by_name(
            f"planner {planner_type!r}",
            "a planner class named in a config file is built as "
            "cls(llm, tool_registry), with the file's planner_keywords and "
            "max_actions_per_turn= when the file records a count",
            self.planner_classes[planner_type],
            llm,
            tool_registry,
            **recorded,
        )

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
                f"Cannot create config directory for {filepath}: {exception_text(exc)}"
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
                text = yaml.safe_dump(config, sort_keys=True, allow_unicode=True)
            else:
                text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
            # A config export is shareable: a new file takes the mode a plain
            # write gives, and a rewritten one keeps its own.
            write_text_atomic(filepath, text, mode=0o666)
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"Cannot serialize agent config for {filepath}: {exception_text(exc)}"
            ) from exc
        except OSError as exc:
            raise ConfigurationError(
                f"Cannot write config file {filepath}: {exception_text(exc)}"
            ) from exc
        logger.info("Saved agent configuration to %s", filepath)

    def _infer_format(self, path: Path) -> str:
        """Choose json or yaml from the destination file suffix."""
        suffix = path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            return "yaml"
        return "json"


def save_agent_config(
    agent: SimpleAgent,
    path: str,
    *,
    output_format: str | None = None,
) -> None:
    """Save an agent's complete configuration to a JSON or YAML file.

    AgentFactory.export gives the document itself, and
    AgentFactory.read_document reads a saved file back.
    """
    AgentFactory().save(agent, path, output_format=output_format)


def save_multi_agent_config(
    manager: SimpleAgent,
    path: str,
    *,
    output_format: str | None = None,
) -> None:
    """Save a fan-out manager's complete configuration to a JSON or YAML file.

    AgentFactory.export_multi gives the document itself, and
    AgentFactory.read_document reads a saved file back.
    """
    AgentFactory().save_multi(manager, path, output_format=output_format)


def load_agent(path: str, llm: ChatModel) -> SimpleAgent:
    """Load an agent configuration and return a fully constructed agent."""
    return AgentFactory(checked_chat_model(llm, "load_agent")).load(path)


def load_prompts_into_agent(path: str, agent: SimpleAgent) -> None:
    """Load prompts from a config file into an existing agent."""
    AgentFactory().load_prompts_into(agent, path)


def load_multi_agent(path: str, llm: ChatModel) -> SimpleAgent:
    """Load a multi-agent configuration and return a fan-out manager."""
    return AgentFactory(checked_chat_model(llm, "load_multi_agent")).load_multi(path)


__all__ = [
    "AgentFactory",
    "save_agent_config",
    "save_multi_agent_config",
    "load_agent",
    "load_prompts_into_agent",
    "load_multi_agent",
]
