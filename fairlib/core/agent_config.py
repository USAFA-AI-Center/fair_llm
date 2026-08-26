"""Typed agent configuration documents for export, load, and diffing."""

from __future__ import annotations

import json
from collections.abc import Mapping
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

from fairlib import __version__ as fairlib_version
from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts.models import PromptsSection

_SUPPORTED_VERSIONS = frozenset({"1.0", "1.1"})
CONFIG_RECURSION_MSG = "config nesting exceeds the interpreter's recursion limit"
_DEFAULT_PLANNER_TYPE = "SimpleReActPlanner"
_DEFAULT_MAX_STEPS = 10


class _NoAliasSafeLoader(yaml.SafeLoader):
    """Reject YAML anchors/aliases in config files."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.events.AliasEvent):
            raise ConfigurationError("YAML aliases are not supported in config files.")
        return super().compose_node(parent, index)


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
            "'{name}' must be an integer; got {value}.",
            {"name": name, "value": repr(value)},
        )
    return value


def _coerce_version(value: Any) -> Any:
    if value is None:
        return value
    return str(value)


class ModelSection(BaseModel):
    """Audit metadata for the LLM adapter (not used to construct adapters on load)."""

    model_config = ConfigDict(extra="forbid")

    adapter: str
    model_name: str
    provider: str = "mal"
    adapter_kwargs: Dict[str, Any] = Field(default_factory=dict)


class DefaultModelOverlay(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_model: str
    provider: Optional[str] = None
    model_name: Optional[str] = None


class SanitizerRecord(BaseModel):
    """Wire-side sanitizer slice with strict validation."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool


class StreamingRecord(BaseModel):
    """Wire-side streaming slice with strict validation."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool


class ToolDispatchRecord(BaseModel):
    """Wire-side tool-dispatch slice with strict validation."""

    model_config = ConfigDict(extra="forbid")

    max_actions_per_turn: int = Field(ge=1)
    parallel_read_only: bool
    max_parallel_tools: int = Field(ge=1)


class ResolvedSettings(BaseModel):
    """Runtime settings slice captured for audit and diffing."""

    model_config = ConfigDict(extra="forbid")

    sanitizer: SanitizerRecord
    streaming: StreamingRecord
    tool_dispatch: ToolDispatchRecord
    default_model: DefaultModelOverlay


class AgentSpec(BaseModel):
    """Agent construction parameters stored in a config file."""

    model_config = ConfigDict(extra="forbid")

    planner_type: Optional[str] = None
    tools: List[str] = Field(default_factory=list)
    max_steps: Optional[int] = Field(default=None, ge=1)

    @field_validator("max_steps", mode="before")
    @classmethod
    def _validate_max_steps(cls, value: Any) -> Any:
        if value is None:
            return value
        return _validate_integer_field("max_steps", value)

    stateless: Optional[bool] = None


class ConfigMetadata(BaseModel):
    """Export provenance."""

    model_config = ConfigDict(extra="forbid")

    exported_at: Optional[str] = None
    source: str = Field(default_factory=lambda: f"fairlib {fairlib_version}")


def _strip_prompts_for_view(prompts: PromptsSection) -> Dict[str, Any]:
    return prompts.model_dump(
        mode="json",
        exclude={"rendered": {"date_context"}},
    )


class AgentConfigDocument(BaseModel):
    """Single-agent configuration wire format."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0", "1.1"] = "1.1"
    type: Literal["agent"] = "agent"
    snapshot_id: Optional[str] = None
    description: Optional[str] = None
    prompts: PromptsSection = Field(default_factory=PromptsSection)
    model: Optional[ModelSection] = None
    agent: AgentSpec = Field(default_factory=AgentSpec)
    resolved_settings: Optional[ResolvedSettings] = None
    metadata: Optional[ConfigMetadata] = None
    workers: Dict[str, "AgentConfigDocument"] = Field(default_factory=dict)

    @field_validator("version", mode="before")
    @classmethod
    def _coerce_document_version(cls, value: Any) -> Any:
        return _coerce_version(value)

    @field_validator("resolved_settings", mode="before")
    @classmethod
    def _normalize_resolved_settings(cls, value: Any) -> Any:
        if value == {}:
            return None
        return value

    def deterministic_view(self) -> Dict[str, Any]:
        """Drop run-scoped fields for stable comparison.

        rendered.tool_instructions is included so registry changes surface in diffs.
        """
        return {
            "version": self.version,
            "type": self.type,
            "description": self.description,
            "prompts": _strip_prompts_for_view(self.prompts),
            "model": self.model.model_dump(mode="json") if self.model else None,
            "agent": self.agent.model_dump(mode="json", exclude_none=True),
            "resolved_settings": (
                self.resolved_settings.model_dump(mode="json")
                if self.resolved_settings is not None
                else None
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
    max_delegation_steps: int = Field(default=15, ge=1)
    metadata: Optional[ConfigMetadata] = None

    @field_validator("version", mode="before")
    @classmethod
    def _coerce_document_version(cls, value: Any) -> Any:
        return _coerce_version(value)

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
        if "workers" not in data:
            return data
        top_workers = data["workers"]
        if not isinstance(top_workers, dict):
            raise PydanticCustomError(
                "workers_type",
                "'workers' must be a JSON object; got {value}.",
                {"value": type(top_workers).__name__},
            )
        if not top_workers:
            return data
        migrated = dict(data)
        if "manager" in migrated and migrated["manager"] is None:
            raise PydanticCustomError(
                "null_manager",
                "'manager' must be a JSON object; got null.",
                {},
            )
        manager_raw = migrated.get("manager") or {}
        if not isinstance(manager_raw, dict):
            raise PydanticCustomError(
                "manager_type",
                "'manager' must be a JSON object; got {value}.",
                {"value": type(manager_raw).__name__},
            )
        manager = dict(manager_raw)
        manager_workers_raw = manager.get("workers") or {}
        if not isinstance(manager_workers_raw, dict):
            raise PydanticCustomError(
                "manager_workers_type",
                "'manager.workers' must be a JSON object; got {value}.",
                {"value": type(manager_workers_raw).__name__},
            )
        if manager_workers_raw and top_workers:
            overlap = set(manager_workers_raw) & set(top_workers)
            if overlap:
                raise PydanticCustomError(
                    "duplicate_workers",
                    "Workers defined at both top level and under manager: {names}.",
                    {"names": ", ".join(sorted(map(str, overlap)))},
                )
        manager_workers = dict(manager_workers_raw)
        manager_workers.update(top_workers)
        manager["workers"] = manager_workers
        migrated["manager"] = manager
        migrated.pop("workers", None)
        return migrated

    def deterministic_view(self) -> Dict[str, Any]:
        """Drop run-scoped fields for stable comparison."""
        return {
            "version": self.version,
            "type": self.type,
            "manager": self.manager.deterministic_view(),
            "max_delegation_steps": self.max_delegation_steps,
        }


def deterministic_view(config: Any) -> Dict[str, Any]:
    """Return a config dict with run-scoped noise removed."""
    if not isinstance(config, Mapping):
        raise ConfigurationError(
            f"deterministic_view() expects a mapping; got {type(config).__name__}."
        )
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
    parse_errors = (RecursionError, ValueError)

    def _wrap_parse_error(exc: Exception, label: str) -> None:
        if isinstance(exc, RecursionError):
            raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
        raise ConfigurationError(
            f"Config file {source} is not valid {label}: {exc}"
        ) from exc

    if suffix in {".yaml", ".yml"}:
        try:
            loaded = yaml.load(text, Loader=_NoAliasSafeLoader)
        except parse_errors as exc:
            _wrap_parse_error(exc, "YAML")
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Config file {source} is not valid YAML: {exc}"
            ) from exc
    else:
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as json_exc:
            try:
                loaded = yaml.load(text, Loader=_NoAliasSafeLoader)
            except parse_errors as exc:
                _wrap_parse_error(exc, "YAML")
            except yaml.YAMLError:
                raise ConfigurationError(
                    f"Config file {source} is not valid JSON: {json_exc}"
                ) from json_exc
        except parse_errors as exc:
            _wrap_parse_error(exc, "JSON")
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
    "DefaultModelOverlay",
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
