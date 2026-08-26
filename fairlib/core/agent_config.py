"""Typed agent configuration documents for export, load, and diffing."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Literal, Mapping, Optional
from uuid import uuid4

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts.builders import PromptBuilder
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    WorkerInstruction,
)

_SUPPORTED_VERSIONS = frozenset({"1.0"})
_RUN_SCOPED_FIELDS = frozenset({"snapshot_id", "exported_at", "date_context"})
CONFIG_RECURSION_MSG = "config nesting exceeds the interpreter's recursion limit"


def _validate_mandatory_instructions_list(value: Any) -> Any:
    if not isinstance(value, list):
        raise ValueError(
            f"'mandatory_instructions' must be a JSON array; got {type(value).__name__}."
        )
    for item in value:
        if not isinstance(item, str):
            raise ValueError(
                f"Each 'mandatory_instructions' entry must be a string; got {item!r}."
            )
    return value


def _wrap_validation_error(
    exc: ValidationError, *, prefix: str = ""
) -> ConfigurationError:
    detail = "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
    )
    message = f"{prefix}{detail}" if prefix else detail
    return ConfigurationError(message)


class WorkerInstructionEntry(BaseModel):
    """One worker description in prompt content."""

    model_config = ConfigDict(extra="forbid")

    name: str
    role_description: str


class PromptContent(BaseModel):
    """Loadable prompt builder fields (no hand-written tool catalog)."""

    model_config = ConfigDict(extra="ignore")

    role_definition: Optional[str] = None
    worker_instructions: List[WorkerInstructionEntry] = Field(default_factory=list)
    format_instructions: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_lists(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key in ("worker_instructions", "format_instructions", "examples"):
                if data.get(key) is None:
                    data = dict(data)
                    data[key] = []
        return data

    @model_validator(mode="before")
    @classmethod
    def _reject_hand_written_tool_instructions(cls, data: Any) -> Any:
        if isinstance(data, dict) and "tool_instructions" in data:
            raise ValueError(
                "tool_instructions in prompt content is not supported; "
                "tool descriptions are generated from the tool registry."
            )
        return data

    @classmethod
    def from_builder(cls, builder: PromptBuilder) -> PromptContent:
        """Extract loadable content from a PromptBuilder."""
        role_def = builder.role_definition
        role_text = None
        if role_def is not None:
            role_text = getattr(role_def, "text", str(role_def))
            if not role_text:
                role_text = None
        workers = [
            WorkerInstructionEntry(name=wi.name, role_description=wi.role_description)
            for wi in builder.worker_instructions
        ]
        formats = [
            fi.text if hasattr(fi, "text") else str(fi)
            for fi in builder.format_instructions
        ]
        examples = [
            ex.text if hasattr(ex, "text") else str(ex) for ex in builder.examples
        ]
        return cls(
            role_definition=role_text,
            worker_instructions=workers,
            format_instructions=formats,
            examples=examples,
        )

    def apply_to(self, builder: PromptBuilder) -> PromptBuilder:
        """Replace builder content from this model."""
        role: Optional[RoleDefinition] = None
        if self.role_definition:
            role = RoleDefinition(self.role_definition)
        builder.role_definition = role
        builder.worker_instructions.clear()
        builder.worker_instructions.extend(
            WorkerInstruction(w.name, w.role_description)
            for w in self.worker_instructions
        )
        builder.format_instructions.clear()
        builder.format_instructions.extend(
            FormatInstruction(text) for text in self.format_instructions
        )
        builder.examples.clear()
        builder.examples.extend(Example(text) for text in self.examples)
        return builder


class PromptRendered(BaseModel):
    """Derived prompt surface for audit and diffing; ignored on load."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    mandatory_instructions: List[str] = Field(default_factory=list)
    tool_instructions: str = Field(
        default="",
        validation_alias="rendered_tool_catalog",
    )
    system_prompt: str = Field(
        default="",
        validation_alias="rendered_system_prompt",
    )
    date_context: Optional[str] = None

    @field_validator("mandatory_instructions", mode="before")
    @classmethod
    def _validate_mandatory_instructions(cls, value: Any) -> Any:
        return _validate_mandatory_instructions_list(value)


class PromptsSection(BaseModel):
    """Nested prompts: loadable content plus optional rendered audit block."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    content: PromptContent = Field(default_factory=PromptContent)
    rendered: Optional[PromptRendered] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_prompts_layout(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "rendered" in data and "content" not in data:
                raise ValueError(
                    "'prompts.content' is required when the nested prompts layout is used."
                )
            if "content" not in data and "rendered" not in data:
                return {"content": data}
        return data


class ModelSection(BaseModel):
    """Audit metadata for the LLM adapter (not used to construct adapters on load)."""

    model_config = ConfigDict(extra="forbid")

    adapter: str
    model_name: str
    adapter_kwargs: Dict[str, Any] = Field(default_factory=dict)


class AgentSpec(BaseModel):
    """Agent construction parameters stored in a config file."""

    model_config = ConfigDict(extra="forbid")

    agent_type: str = "SimpleAgent"
    planner_type: str = "SimpleReActPlanner"
    tools: List[str] = Field(default_factory=list)
    max_steps: int = Field(default=10, ge=1, le=1000)

    @field_validator("max_steps", mode="before")
    @classmethod
    def _validate_max_steps(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"'max_steps' must be an integer; got {value!r}.")
        return value

    stateless: Optional[bool] = None


class ConfigMetadata(BaseModel):
    """Export provenance."""

    model_config = ConfigDict(extra="forbid")

    exported_at: Optional[str] = None
    source: str = "fairlib.modules.agent.agent_factory"


class AgentConfigDocument(BaseModel):
    """Single-agent configuration wire format."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    type: Literal["agent"] = "agent"
    snapshot_id: Optional[str] = None
    prompts: PromptsSection = Field(default_factory=PromptsSection)
    model: Optional[ModelSection] = None
    agent: AgentSpec = Field(default_factory=AgentSpec)
    resolved_settings: Dict[str, Any] = Field(default_factory=dict)
    metadata: Optional[ConfigMetadata] = None
    workers: Dict[str, AgentConfigDocument] = Field(default_factory=dict)

    def deterministic_view(self) -> Dict[str, Any]:
        """Drop run-scoped fields for stable comparison."""
        try:
            return _strip_run_scoped(self.model_dump(mode="json"), stack=())
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc


class MultiAgentConfigDocument(BaseModel):
    """Fan-out manager configuration wire format."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    type: Literal["multi_agent"] = "multi_agent"
    manager: AgentConfigDocument
    workers: Dict[str, AgentConfigDocument] = Field(default_factory=dict)
    max_delegation_steps: int = Field(default=15, ge=1, le=1000)
    metadata: Optional[ConfigMetadata] = None

    def deterministic_view(self) -> Dict[str, Any]:
        try:
            return _strip_run_scoped(self.model_dump(mode="json"), stack=())
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc


class PromptCapture(BaseModel):
    """Structured capture payload from a text planner."""

    model_config = ConfigDict(extra="forbid")

    content: PromptContent
    mandatory_instructions: List[str] = Field(default_factory=list)
    tool_instructions: str = ""
    system_prompt: str = ""
    date_context: Optional[str] = None
    planner_class: Optional[str] = None
    provider: Optional[str] = None
    sanitizer_enabled: Optional[bool] = None
    stream_enabled: Optional[bool] = None

    @field_validator("mandatory_instructions", mode="before")
    @classmethod
    def _validate_mandatory_instructions(cls, value: Any) -> Any:
        return _validate_mandatory_instructions_list(value)


def _strip_run_scoped(
    payload: Dict[str, Any], *, stack: tuple[int, ...]
) -> Dict[str, Any]:
    data = dict(payload)
    for key in _RUN_SCOPED_FIELDS:
        data.pop(key, None)
    data.pop("metadata", None)
    prompts = data.get("prompts")
    if isinstance(prompts, dict):
        prompts_copy = dict(prompts)
        rendered = prompts_copy.get("rendered")
        if isinstance(rendered, dict):
            rendered_copy = dict(rendered)
            rendered_copy.pop("date_context", None)
            prompts_copy["rendered"] = rendered_copy
        data["prompts"] = prompts_copy
    workers = data.get("workers")
    if isinstance(workers, dict):
        stripped: Dict[str, Any] = {}
        for name, worker in workers.items():
            if isinstance(worker, dict):
                worker_id = id(worker)
                if worker_id in stack:
                    raise ConfigurationError(
                        "Cycle detected while stripping run-scoped config keys."
                    )
                stripped[name] = _strip_run_scoped(worker, stack=stack + (worker_id,))
            else:
                stripped[name] = worker
        data["workers"] = stripped
    manager = data.get("manager")
    if isinstance(manager, dict):
        manager_id = id(manager)
        if manager_id in stack:
            raise ConfigurationError(
                "Cycle detected while stripping run-scoped config keys."
            )
        data["manager"] = _strip_run_scoped(manager, stack=stack + (manager_id,))
    return data


def deterministic_view(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return a config dict with run-scoped noise removed."""
    doc_type = config.get("type")
    try:
        if doc_type == "multi_agent":
            return MultiAgentConfigDocument.model_validate(config).deterministic_view()
        return AgentConfigDocument.model_validate(config).deterministic_view()
    except ValidationError as exc:
        if "recursion" in str(exc).lower():
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
        raise _wrap_validation_error(exc, prefix="Invalid agent config: ") from exc


def parse_agent_document(data: Dict[str, Any]) -> AgentConfigDocument:
    """Validate a single-agent config dict."""
    try:
        return AgentConfigDocument.model_validate(data)
    except ValidationError as exc:
        raise _wrap_validation_error(exc, prefix="Invalid agent config: ") from exc


def parse_multi_agent_document(data: Dict[str, Any]) -> MultiAgentConfigDocument:
    """Validate a multi-agent config dict."""
    try:
        return MultiAgentConfigDocument.model_validate(data)
    except ValidationError as exc:
        raise _wrap_validation_error(
            exc, prefix="Invalid multi-agent config: "
        ) from exc


def parse_config_file_text(text: str, *, source: str, suffix: str) -> Dict[str, Any]:
    """Parse JSON or YAML config file text."""
    if suffix in {".yaml", ".yml"}:
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Config file {source} is not valid YAML: {exc}"
            ) from exc
    else:
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as json_exc:
            try:
                loaded = yaml.safe_load(text)
            except yaml.YAMLError:
                raise ConfigurationError(
                    f"Config file {source} is not valid JSON: {json_exc}"
                ) from json_exc
    if loaded is None:
        raise ConfigurationError(f"Config file {source} is empty.")
    if not isinstance(loaded, dict):
        raise ConfigurationError(
            f"Config file {source} must be a JSON object at the root; "
            f"got {type(loaded).__name__}."
        )
    return loaded


def validate_raw_config_tree(
    config: Mapping[str, Any],
    *,
    label: str = "config",
    stack: tuple[int, ...] = (),
) -> None:
    """Walk a raw config dict for cycles and coarse shape before Pydantic validation."""
    config_id = id(config)
    if config_id in stack:
        raise ConfigurationError(
            f"Cycle detected in {label}; a nested section references "
            "an ancestor node in the nesting tree."
        )
    child_stack = stack + (config_id,)
    workers = config.get("workers")
    if workers is None and "workers" in config:
        raise ConfigurationError("'workers' must be a JSON object; got null.")
    if workers is not None:
        if not isinstance(workers, dict):
            raise ConfigurationError(
                f"'workers' must be a JSON object; got {type(workers).__name__}."
            )
        for worker_name, worker_payload in workers.items():
            entry_label = f"workers[{worker_name!r}]"
            if worker_payload is None:
                raise ConfigurationError(
                    f"{entry_label} must be a JSON object; got null."
                )
            if not isinstance(worker_payload, Mapping):
                raise ConfigurationError(
                    f"{entry_label} must be a JSON object; "
                    f"got {type(worker_payload).__name__}."
                )
            if "agent" in worker_payload:
                nested_agent = worker_payload["agent"]
                if nested_agent is None:
                    raise ConfigurationError(
                        f"{entry_label}.agent must be a JSON object; got null."
                    )
                if not isinstance(nested_agent, Mapping):
                    raise ConfigurationError(
                        f"{entry_label}.agent must be a JSON object; "
                        f"got {type(nested_agent).__name__}."
                    )
            validate_raw_config_tree(
                worker_payload,
                label=entry_label,
                stack=child_stack,
            )
    agent = config.get("agent")
    if agent is None and "agent" in config:
        raise ConfigurationError("'agent' must be a JSON object; got null.")
    if agent is not None:
        if not isinstance(agent, Mapping):
            raise ConfigurationError(
                f"'agent' must be a JSON object; got {type(agent).__name__}."
            )
        tools = agent.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ConfigurationError(
                f"'agent'.tools must be a JSON array; got {type(tools).__name__}."
            )
    manager = config.get("manager")
    if manager is None and "manager" in config:
        raise ConfigurationError("'manager' must be a JSON object; got null.")
    if manager is not None:
        if not isinstance(manager, Mapping):
            raise ConfigurationError(
                f"'manager' must be a JSON object; got {type(manager).__name__}."
            )
        validate_raw_config_tree(manager, label=f"{label}.manager", stack=child_stack)
    prompts = config.get("prompts")
    if prompts is not None and not isinstance(prompts, (dict, Mapping)):
        raise ConfigurationError(
            f"'prompts' must be a JSON object; got {type(prompts).__name__}."
        )


def validate_config_version(config: Dict[str, Any], *, source: str) -> None:
    """Require a supported version field."""
    version = config.get("version")
    if version is None:
        raise ConfigurationError(
            f"Config file {source} is missing required 'version' field."
        )
    if str(version) not in _SUPPORTED_VERSIONS:
        raise ConfigurationError(
            f"Config file {source} has unsupported version {version!r}; "
            f"supported: {sorted(_SUPPORTED_VERSIONS)}."
        )


def new_snapshot_metadata() -> ConfigMetadata:
    """Build export metadata for a fresh snapshot."""
    return ConfigMetadata(
        exported_at=datetime.now().isoformat(),
        source="fairlib.modules.agent.agent_factory",
    )


def new_snapshot_id() -> str:
    return uuid4().hex
