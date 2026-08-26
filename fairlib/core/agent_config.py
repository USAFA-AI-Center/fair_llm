"""Typed agent configuration documents for export, load, and diffing."""

from __future__ import annotations

import importlib.metadata
import json
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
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
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts.models import PromptsSection

_SUPPORTED_VERSIONS = frozenset({"1.0", "1.1"})
CONFIG_RECURSION_MSG = "config nesting exceeds the interpreter's recursion limit"


def _wrap_validation_error(
    exc: ValidationError, *, prefix: str = ""
) -> ConfigurationError:
    """Convert a Pydantic ValidationError into a ConfigurationError."""
    detail = "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
    )
    message = f"{prefix}{detail}" if prefix else detail
    return ConfigurationError(message)


def _validate_integer_field(name: str, value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PydanticCustomError(
            "integer_required",
            "'{name}' must be an integer; got {value!r}.",
            {"name": name, "value": value},
        )
    return value


class ModelSection(BaseModel):
    """Audit metadata for the LLM adapter (not used to construct adapters on load)."""

    model_config = ConfigDict(extra="forbid")

    adapter: str
    model_name: str
    provider: str = "mal"
    adapter_kwargs: Dict[str, Any] = Field(default_factory=dict)


class SanitizerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class StreamingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class ToolDispatchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_actions_per_turn: int
    parallel_read_only: bool
    max_parallel_tools: int


class DefaultModelOverlay(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_model: str
    model_alias: str
    provider: Optional[str] = None
    model_name: Optional[str] = None


class ResolvedSettings(BaseModel):
    """AppSettings slice that affects prompt assembly at runtime."""

    model_config = ConfigDict(extra="forbid")

    sanitizer: SanitizerSettings
    streaming: StreamingSettings
    tool_dispatch: ToolDispatchSettings
    default_model: DefaultModelOverlay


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
        return _validate_integer_field("max_steps", value)

    @field_validator("agent_type")
    @classmethod
    def _validate_agent_type(cls, value: str) -> str:
        if value != "SimpleAgent":
            raise PydanticCustomError(
                "unsupported_agent_type",
                "Unsupported agent_type {value!r}; supported: SimpleAgent.",
                {"value": value},
            )
        return value

    stateless: Optional[bool] = None


class ConfigMetadata(BaseModel):
    """Export provenance."""

    model_config = ConfigDict(extra="forbid")

    exported_at: Optional[str] = None
    source: str = Field(
        default_factory=lambda: f"fairlib {importlib.metadata.version('fair-llm')}"
    )


def _strip_prompts_for_view(prompts: PromptsSection) -> Dict[str, Any]:
    dumped = prompts.model_dump(mode="json")
    rendered = dumped.get("rendered")
    if isinstance(rendered, dict):
        rendered = dict(rendered)
        rendered.pop("date_context", None)
        dumped["rendered"] = rendered
    return dumped


class AgentConfigDocument(BaseModel):
    """Single-agent configuration wire format."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    type: Literal["agent"] = "agent"
    snapshot_id: Optional[str] = None
    prompts: PromptsSection = Field(default_factory=PromptsSection)
    model: Optional[ModelSection] = None
    agent: AgentSpec = Field(default_factory=AgentSpec)
    resolved_settings: ResolvedSettings | Dict[str, Any] = Field(default_factory=dict)
    metadata: Optional[ConfigMetadata] = None
    workers: Dict[str, "AgentConfigDocument"] = Field(default_factory=dict)

    def deterministic_view(self) -> Dict[str, Any]:
        """Drop run-scoped fields for stable comparison.

        rendered.tool_instructions is included so registry changes surface in diffs.
        """
        return {
            "version": self.version,
            "type": self.type,
            "prompts": _strip_prompts_for_view(self.prompts),
            "model": self.model.model_dump(mode="json") if self.model else None,
            "agent": self.agent.model_dump(mode="json"),
            "resolved_settings": (
                self.resolved_settings.model_dump(mode="json")
                if isinstance(self.resolved_settings, ResolvedSettings)
                else self.resolved_settings
            ),
            "workers": {
                name: worker.deterministic_view()
                for name, worker in self.workers.items()
            },
        }


class MultiAgentConfigDocument(BaseModel):
    """Fan-out manager configuration wire format."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0", "1.1"] = "1.1"
    type: Literal["multi_agent"] = "multi_agent"
    manager: AgentConfigDocument
    max_delegation_steps: int = Field(default=15, ge=1, le=1000)
    metadata: Optional[ConfigMetadata] = None

    @field_validator("max_delegation_steps", mode="before")
    @classmethod
    def _validate_max_delegation_steps(cls, value: Any) -> Any:
        return _validate_integer_field("max_delegation_steps", value)

    @model_validator(mode="before")
    @classmethod
    def _reject_null_manager(cls, data: Any) -> Any:
        if isinstance(data, dict) and "manager" in data and data["manager"] is None:
            raise PydanticCustomError(
                "null_manager",
                "'manager' must be a JSON object; got null.",
                {},
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_layout(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("type") != "multi_agent":
            return data
        top_workers = data.get("workers")
        if not top_workers:
            return data
        migrated = dict(data)
        if "manager" in migrated and migrated["manager"] is None:
            raise PydanticCustomError(
                "null_manager",
                "'manager' must be a JSON object; got null.",
                {},
            )
        manager = dict(migrated.get("manager") or {})
        manager_workers = dict(manager.get("workers") or {})
        manager_workers.update(top_workers)
        manager["workers"] = manager_workers
        migrated["manager"] = manager
        migrated.pop("workers", None)
        if str(migrated.get("version", "1.0")) == "1.0":
            migrated["version"] = "1.0"
        return migrated

    def deterministic_view(self) -> Dict[str, Any]:
        """Drop run-scoped fields for stable comparison."""
        return {
            "version": self.version,
            "type": self.type,
            "manager": self.manager.deterministic_view(),
            "max_delegation_steps": self.max_delegation_steps,
        }


def deterministic_view(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return a config dict with run-scoped noise removed."""
    doc_type = config.get("type")
    try:
        if doc_type == "multi_agent":
            return MultiAgentConfigDocument.model_validate(config).deterministic_view()
        return AgentConfigDocument.model_validate(config).deterministic_view()
    except ValidationError as exc:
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
        except RecursionError as exc:
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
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
            except RecursionError as exc:
                raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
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
    return ConfigMetadata(exported_at=datetime.now().isoformat())


def new_snapshot_id() -> str:
    """Return a fresh snapshot identifier."""
    return uuid4().hex


__all__ = [
    "AgentConfigDocument",
    "AgentSpec",
    "CONFIG_RECURSION_MSG",
    "ConfigMetadata",
    "ModelSection",
    "MultiAgentConfigDocument",
    "ResolvedSettings",
    "deterministic_view",
    "new_snapshot_id",
    "new_snapshot_metadata",
    "parse_agent_document",
    "parse_config_file_text",
    "parse_multi_agent_document",
    "validate_config_version",
]
