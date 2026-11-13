# <NOT_REVIEWED>
# fairlib/core/agent_config.py
"""Typed agent configuration documents for export, load, and diffing."""

from __future__ import annotations

import json
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Dict, List, Literal, NoReturn, Optional, Union
from uuid import uuid4

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exact_isinstance, exception_text
from fairlib.core.prompts.models import PromptsSection, validate_planner_keywords
from fairlib.core.version import __version__ as fairlib_version

_SUPPORTED_VERSIONS = frozenset(
    {"1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7"}
)
# Document versions that may carry the keys a document from 1.3 on does not
# (prompts.rendered.date_context, prompts.content.worker_instructions and the
# tool_dispatch record's max_actions_per_turn); _retired_keys_dropped drops
# them.
_RETIRED_KEY_VERSIONS = frozenset({"1.0", "1.1", "1.2"})
# Document versions that may carry agent.reply_format, which a document from
# 1.4 on records in agent.planner_keywords; _retired_keys_dropped drops it.
_REPLY_FORMAT_VERSIONS = frozenset({"1.0", "1.1", "1.2", "1.3"})
# Document versions that may carry agent.stateless, which a document from 1.5
# on does not; _retired_keys_dropped drops it.
_STATELESS_VERSIONS = frozenset({"1.0", "1.1", "1.2", "1.3", "1.4"})
# Document versions that may carry resolved_settings.default_model, which a
# document from 1.6 on does not; _retired_keys_dropped drops it.
_DEFAULT_MODEL_VERSIONS = _STATELESS_VERSIONS | {"1.5"}
# Document versions whose prompt content's examples are text, which a document
# from 1.7 on holds structured; _retired_keys_dropped drops the key.
_TEXT_EXAMPLE_VERSIONS = _DEFAULT_MODEL_VERSIONS | {"1.6"}
CONFIG_RECURSION_MSG = "config nesting exceeds the interpreter's recursion limit"
# Reject version values whose string form would be pathological to compare.
_MAX_VERSION_INT = 10**6


class _NoAliasSafeLoader(yaml.SafeLoader):
    """Reject YAML aliases in config files."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        """Compose one YAML node, refusing alias events."""
        if self.check_event(yaml.events.AliasEvent):
            raise ConfigurationError("YAML aliases are not supported in config files.")
        return super().compose_node(parent, index)


def wrap_validation_error(
    exc: ValidationError, *, prefix: str = ""
) -> ConfigurationError:
    """Convert a Pydantic ValidationError into a ConfigurationError."""
    detail = "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
    )
    message = f"{prefix}{detail}" if prefix else detail
    return ConfigurationError(message)


def _validate_integer_field(name: str, value: Any) -> Any:
    """Require a real int (not bool) for wire integer fields."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise PydanticCustomError(
            "integer_required",
            "'{name}' must be an integer; got {value}.",
            {"name": name, "value": repr(value)},
        )
    return value


def _coerce_version(value: Any) -> Any:
    """Stringify a document version so YAML floats like 1.0 load cleanly."""
    if value is None:
        return value
    return str(value)


# True while a root document validates the documents nested inside it.
_INSIDE_A_DOCUMENT: ContextVar[bool] = ContextVar(
    "fairlib_inside_a_config_document", default=False
)


def _validated_without_retired_keys(
    data: Any, handler: ModelWrapValidatorHandler[Any]
) -> Any:
    """Validate data once the root document has dropped or refused its retired keys.

    The root document walks every node it holds, so a manager or worker
    document validated inside it is not walked again.
    """
    if _INSIDE_A_DOCUMENT.get():
        return handler(data)
    walked = _retired_keys_dropped(data)
    token = _INSIDE_A_DOCUMENT.set(True)
    try:
        return handler(walked)
    finally:
        _INSIDE_A_DOCUMENT.reset(token)


def _retired_keys_dropped(data: Any) -> Any:
    """Drop or refuse the retired keys of a document and every node it holds.

    rendered.date_context, the prompt content's worker_instructions and
    resolved_settings.tool_dispatch's max_actions_per_turn are dropped from
    a 1.0-1.2 document and refused from 1.3 on, agent.reply_format is
    dropped from a 1.0-1.3 document and refused from 1.4 on, agent.stateless
    is dropped from a 1.0-1.4 document and refused from 1.5 on,
    resolved_settings.default_model is dropped from a 1.0-1.5 document and
    refused from 1.6 on, and the prompt content's examples, text up to 1.6,
    are dropped from a 1.0-1.6 document; from 1.7 on PromptContent refuses
    a text example. The document's own version decides for every manager
    and worker node inside it, so a nested node without a version follows
    its document.
    resolved_settings.sanitizer, in every version, is dropped when it turns
    nothing on (enabled false) and refused, naming the node's field path,
    when it turns on the degenerate-output recovery fairlib does not have.
    """
    if not isinstance(data, dict):
        return data
    version = _coerce_version(data.get("version"))
    if version is not None and version not in _SUPPORTED_VERSIONS:
        # The version field reports an unsupported version; the keys are
        # judged only against a version the document can have.
        return data
    return _retired_keys_walk(data, version=version)


def _child_documents(node: Dict[str, Any]) -> List[tuple[str, Dict[str, Any]]]:
    """The manager and worker nodes directly inside node, each with its field path segment."""
    children: List[tuple[str, Dict[str, Any]]] = []
    manager = node.get("manager")
    if isinstance(manager, dict):
        children.append(("manager.", manager))
    workers = node.get("workers")
    if isinstance(workers, dict):
        children.extend(
            (f"workers.{name}.", worker)
            for name, worker in workers.items()
            if isinstance(worker, dict)
        )
    return children


def _without_date_context(node: Dict[str, Any], *, legacy: bool) -> Dict[str, Any]:
    """node without its own rendered.date_context; refused unless legacy."""
    prompts = node.get("prompts")
    if not isinstance(prompts, dict):
        return node
    rendered = prompts.get("rendered")
    if not isinstance(rendered, dict) or "date_context" not in rendered:
        return node
    if not legacy:
        raise PydanticCustomError(
            "date_context_retired",
            "'prompts.rendered.date_context' is a 1.0-1.2 key; a document "
            "from 1.3 on does not carry it.",
            {},
        )
    kept = {key: value for key, value in rendered.items() if key != "date_context"}
    return {**node, "prompts": {**prompts, "rendered": kept}}


def _without_record_count(
    node: Dict[str, Any], path: str, *, legacy: bool
) -> Dict[str, Any]:
    """node without its own tool_dispatch record's max_actions_per_turn; refused unless legacy.

    path is the node's field path in the document, so a refusal names the
    key it refuses.
    """
    resolved = node.get("resolved_settings")
    if not isinstance(resolved, dict):
        return node
    record = resolved.get("tool_dispatch")
    if not isinstance(record, dict) or "max_actions_per_turn" not in record:
        return node
    if not legacy:
        raise PydanticCustomError(
            "record_count_retired",
            "'{path}resolved_settings.tool_dispatch.max_actions_per_turn' is a "
            "1.0-1.2 key; a document from 1.3 on does not carry it.",
            {"path": path},
        )
    kept = {
        key: value for key, value in record.items() if key != "max_actions_per_turn"
    }
    return {**node, "resolved_settings": {**resolved, "tool_dispatch": kept}}


def _without_content_key(node: Dict[str, Any], key: str) -> Dict[str, Any]:
    """node without its own prompt content's key.

    The content is prompts.content, or prompts itself in the flat 1.0 layout
    PromptsSection accepts.
    """
    prompts = node.get("prompts")
    if not isinstance(prompts, dict):
        return node
    flat = "content" not in prompts and "rendered" not in prompts
    content = prompts if flat else prompts.get("content")
    if not isinstance(content, dict) or key not in content:
        return node
    kept = {name: value for name, value in content.items() if name != key}
    return {**node, "prompts": kept if flat else {**prompts, "content": kept}}


def _without_worker_instructions(
    node: Dict[str, Any], path: str, *, legacy: bool
) -> Dict[str, Any]:
    """node without its own prompt content's worker_instructions; refused unless legacy.

    path is the node's field path in the document, so a refusal names the
    key it refuses.
    """
    kept = _without_content_key(node, "worker_instructions")
    if kept is node:
        return node
    prompts = node["prompts"]
    flat = "content" not in prompts and "rendered" not in prompts
    retired = (
        "prompts.worker_instructions" if flat else "prompts.content.worker_instructions"
    )
    if not legacy:
        raise PydanticCustomError(
            "worker_instructions_retired",
            "'{path}{retired}' is a 1.0-1.2 key; a document from 1.3 on does "
            "not carry it.",
            {"path": path, "retired": retired},
        )
    return kept


def _without_reply_format(
    node: Dict[str, Any], path: str, *, legacy: bool
) -> Dict[str, Any]:
    """node without its own agent.reply_format; refused unless legacy.

    path is the node's field path in the document, so a refusal names the
    key it refuses.
    """
    agent = node.get("agent")
    if not isinstance(agent, dict) or "reply_format" not in agent:
        return node
    if not legacy:
        raise PydanticCustomError(
            "reply_format_retired",
            "'{path}agent.reply_format' is a 1.0-1.3 key; a document from 1.4 on "
            "records a planner's keywords in agent.planner_keywords.",
            {"path": path},
        )
    kept = {key: value for key, value in agent.items() if key != "reply_format"}
    return {**node, "agent": kept}


def _without_stateless(
    node: Dict[str, Any], path: str, *, legacy: bool
) -> Dict[str, Any]:
    """node without its own agent.stateless; refused unless legacy.

    path is the node's field path in the document, so a refusal names the
    key it refuses.
    """
    agent = node.get("agent")
    if not isinstance(agent, dict) or "stateless" not in agent:
        return node
    if not legacy:
        raise PydanticCustomError(
            "stateless_retired",
            "'{path}agent.stateless' is a 1.0-1.4 key; a document from 1.5 on does "
            "not carry it. A delegation runs its worker on a fresh session log, and "
            "an application clears an agent's session with session_log.reset().",
            {"path": path},
        )
    kept = {key: value for key, value in agent.items() if key != "stateless"}
    return {**node, "agent": kept}


def _without_default_model(
    node: Dict[str, Any], path: str, *, legacy: bool
) -> Dict[str, Any]:
    """node without its own resolved_settings.default_model; refused unless legacy.

    path is the node's field path in the document, so a refusal names the
    key it refuses.
    """
    resolved = node.get("resolved_settings")
    if not isinstance(resolved, dict) or "default_model" not in resolved:
        return node
    if not legacy:
        raise PydanticCustomError(
            "default_model_retired",
            "'{path}resolved_settings.default_model' is a 1.0-1.5 key; a "
            "document from 1.6 on does not carry it. The model section records "
            "the model the agent ran on.",
            {"path": path},
        )
    kept = {key: value for key, value in resolved.items() if key != "default_model"}
    return {**node, "resolved_settings": kept}


def _without_sanitizer(node: Dict[str, Any], path: str) -> Dict[str, Any]:
    """node without its own resolved_settings.sanitizer record; refused when it is enabled.

    path is the node's field path in the document, so a refusal names the
    field it refuses.
    """
    resolved = node.get("resolved_settings")
    if not isinstance(resolved, dict) or "sanitizer" not in resolved:
        return node
    record = resolved["sanitizer"]
    enabled = record.get("enabled") if isinstance(record, dict) else record
    if enabled is not None and enabled is not False:
        raise PydanticCustomError(
            "sanitizer_removed",
            "'{path}resolved_settings.sanitizer.enabled' turns on the "
            "degenerate-output recovery, which fairlib does not have; set it "
            "to false or drop the record.",
            {"path": path},
        )
    kept = {key: value for key, value in resolved.items() if key != "sanitizer"}
    return {**node, "resolved_settings": kept}


def _retired_keys_node(
    node: Dict[str, Any],
    walked: Dict[int, Dict[str, Any]],
    path: str,
    *,
    version: Optional[str],
) -> Dict[str, Any]:
    """Return node without its own retired keys, holding its walked children.

    version is the document's version, None when it states none.
    """
    legacy = version in _RETIRED_KEY_VERSIONS
    result = _without_sanitizer(_without_date_context(node, legacy=legacy), path)
    result = _without_record_count(result, path, legacy=legacy)
    result = _without_worker_instructions(result, path, legacy=legacy)
    result = _without_reply_format(
        result, path, legacy=version in _REPLY_FORMAT_VERSIONS
    )
    result = _without_stateless(result, path, legacy=version in _STATELESS_VERSIONS)
    result = _without_default_model(
        result, path, legacy=version in _DEFAULT_MODEL_VERSIONS
    )
    if version in _TEXT_EXAMPLE_VERSIONS:
        result = _without_content_key(result, "examples")
    manager = node.get("manager")
    if isinstance(manager, dict):
        walked_manager = walked.get(id(manager), manager)
        if walked_manager is not manager:
            result = {**result, "manager": walked_manager}
    workers = node.get("workers")
    if isinstance(workers, dict):
        walked_workers = {
            name: walked.get(id(worker), worker) if isinstance(worker, dict) else worker
            for name, worker in workers.items()
        }
        if any(walked_workers[name] is not workers[name] for name in workers):
            result = {**result, "workers": walked_workers}
    return result


def _retired_keys_walk(
    root: Dict[str, Any], *, version: Optional[str]
) -> Dict[str, Any]:
    """Return root without its retired keys at any depth, copying what changes.

    The walk keeps its own stack, so a deep document never reaches the
    interpreter's recursion limit here. Children are walked before their
    parent; a node shared by several parents is walked once, under the
    path it is first reached by, and every parent holds the same result. A
    node that holds one of its own ancestors is left as it is for
    validation to refuse.
    """
    walked: Dict[int, Dict[str, Any]] = {}
    on_path: set[int] = set()
    stack: List[tuple[Dict[str, Any], str, bool]] = [(root, "", False)]
    while stack:
        node, path, children_walked = stack.pop()
        key = id(node)
        if children_walked:
            on_path.discard(key)
            walked[key] = _retired_keys_node(node, walked, path, version=version)
            continue
        if key in walked or key in on_path:
            continue
        on_path.add(key)
        stack.append((node, path, True))
        stack.extend(
            (child, path + segment, False) for segment, child in _child_documents(node)
        )
    return walked[id(root)]


class ModelSection(BaseModel):
    """Audit metadata for the LLM adapter (not used to construct adapters on load)."""

    model_config = ConfigDict(extra="forbid")

    adapter: str
    model_name: str
    provider: str = "mal"
    adapter_kwargs: Dict[str, Any] = Field(default_factory=dict)


class StreamingRecord(BaseModel):
    """Wire-side streaming slice with strict validation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool


class ToolDispatchRecord(BaseModel):
    """Wire-side tool-dispatch slice with strict validation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    parallel_read_only: bool
    max_parallel_tools: int = Field(ge=1)


class PromptsRecord(BaseModel):
    """Wire-side prompts slice with strict validation.

    temporal_context is the time-line switch the planner resolved, and
    temporal_context_time the configured pinned instant as an ISO-8601
    string with its UTC offset, or None when the clock is read at each
    render; the record never holds a clock reading. A hand-edited YAML
    document quotes the time: unquoted, YAML reads it as a datetime, which
    this strict string field refuses.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    temporal_context: bool
    temporal_context_time: Optional[str] = None

    @field_validator("temporal_context_time")
    @classmethod
    def _require_an_aware_instant(cls, value: Optional[str]) -> Optional[str]:
        """Accept only an ISO-8601 time that carries a UTC offset.

        The text is printable ASCII: fromisoformat ignores a trailing NUL,
        which the stored string would keep.
        """
        if value is None:
            return value
        instant: Optional[datetime] = None
        if value.isascii() and value.isprintable():
            try:
                instant = datetime.fromisoformat(value)
            except ValueError:
                instant = None
        if instant is None or instant.utcoffset() is None:
            raise PydanticCustomError(
                "aware_instant_required",
                "'temporal_context_time' must be an ISO-8601 time with a UTC offset.",
                {},
            )
        return value


class PlannerRecord(BaseModel):
    """Wire-side planner slice with strict validation: the decoding switch the planner resolved."""

    model_config = ConfigDict(extra="forbid", strict=True)

    constrained_decoding: bool


class ResolvedSettings(BaseModel):
    """Runtime settings slice captured for audit and diffing."""

    model_config = ConfigDict(extra="forbid")

    streaming: StreamingRecord
    tool_dispatch: ToolDispatchRecord
    prompts: Optional[PromptsRecord] = None
    planner: Optional[PlannerRecord] = None


class AgentSpec(BaseModel):
    """Agent construction parameters stored in a config file."""

    model_config = ConfigDict(extra="forbid")

    planner_type: Optional[str] = None
    planner_keywords: Dict[str, Union[StrictBool, StrictInt, StrictStr]] = Field(
        default_factory=dict
    )
    """The keywords the planner's capture records, passed back to its class at load."""

    max_actions_per_turn: Optional[int] = Field(default=None, ge=1)
    """The count the planner states; None leaves the planner's own."""

    tools: List[str] = Field(default_factory=list)
    max_steps: Optional[int] = Field(default=None, ge=1)

    @field_validator("max_steps", "max_actions_per_turn", mode="before")
    @classmethod
    def _validate_counts(cls, value: Any, info: ValidationInfo) -> Any:
        """Validate a count as a real int when present."""
        if value is None:
            return value
        return _validate_integer_field(str(info.field_name), value)

    @field_validator("planner_keywords")
    @classmethod
    def _validate_keywords(
        cls, value: Dict[str, Union[StrictBool, StrictInt, StrictStr]]
    ) -> Dict[str, Union[StrictBool, StrictInt, StrictStr]]:
        """Require keyword names load can pass back."""
        return validate_planner_keywords(value)


class ConfigMetadata(BaseModel):
    """Export provenance."""

    model_config = ConfigDict(extra="forbid")

    exported_at: Optional[str] = None
    source: str = Field(default_factory=lambda: f"fairlib {fairlib_version}")


class AgentConfigDocument(BaseModel):
    """Single-agent configuration wire format."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7"] = "1.7"
    type: Literal["agent"] = "agent"
    snapshot_id: Optional[str] = None
    description: Optional[str] = Field(
        default=None,
        description=(
            "Optional audit label. Nested worker documents use it as the "
            "WorkerAgentTool description. On a single-agent root document it "
            "is accepted for audit but may be omitted or unused on load."
        ),
    )
    prompts: PromptsSection = Field(default_factory=PromptsSection)
    model: Optional[ModelSection] = None
    agent: AgentSpec = Field(default_factory=AgentSpec)
    resolved_settings: Optional[ResolvedSettings] = None
    metadata: Optional[ConfigMetadata] = None
    workers: Dict[str, "AgentConfigDocument"] = Field(default_factory=dict)

    @field_validator("version", mode="before")
    @classmethod
    def _coerce_document_version(cls, value: Any) -> Any:
        """Coerce version to a string for Literal matching."""
        return _coerce_version(value)

    @model_validator(mode="wrap")
    @classmethod
    def _drop_retired_keys(
        cls, data: Any, handler: ModelWrapValidatorHandler[Any]
    ) -> Any:
        """Drop or refuse the retired keys (_retired_keys_dropped)."""
        return _validated_without_retired_keys(data, handler)

    @field_validator("resolved_settings", mode="before")
    @classmethod
    def _normalize_resolved_settings(cls, value: Any) -> Any:
        """Treat an empty resolved_settings object as absent."""
        if value == {}:
            return None
        return value


class MultiAgentConfigDocument(BaseModel):
    """Fan-out manager configuration wire format."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7"] = "1.7"
    type: Literal["multi_agent"] = "multi_agent"
    manager: AgentConfigDocument
    max_delegation_steps: int = Field(default=15, ge=1)
    metadata: Optional[ConfigMetadata] = None

    @field_validator("version", mode="before")
    @classmethod
    def _coerce_document_version(cls, value: Any) -> Any:
        """Coerce version to a string for Literal matching."""
        return _coerce_version(value)

    @field_validator("max_delegation_steps", mode="before")
    @classmethod
    def _validate_max_delegation_steps(cls, value: Any) -> Any:
        """Validate max_delegation_steps as a real int."""
        return _validate_integer_field("max_delegation_steps", value)

    @model_validator(mode="wrap")
    @classmethod
    def _drop_retired_keys(
        cls, data: Any, handler: ModelWrapValidatorHandler[Any]
    ) -> Any:
        """Drop or refuse the retired keys (_retired_keys_dropped)."""
        return _validated_without_retired_keys(data, handler)

    @model_validator(mode="before")
    @classmethod
    def _reject_null_manager(cls, data: Any) -> Any:
        """Reject an explicit null manager before other layout migration."""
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
        """Fold top-level 1.0 workers into manager.workers when present."""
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
            migrated = dict(data)
            migrated.pop("workers", None)
            return migrated
        migrated = dict(data)
        # Explicit null manager is rejected by _reject_null_manager (runs after
        # this before-validator because Pydantic reverses before order). Do not
        # coerce None to {} here or that rejection is skipped.
        if "manager" in migrated and migrated["manager"] is None:
            return data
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


def parse_agent_document(data: Dict[str, Any]) -> AgentConfigDocument:
    """Validate a single-agent config dict."""
    try:
        return AgentConfigDocument.model_validate(data)
    except ValidationError as exc:
        raise wrap_validation_error(exc, prefix="Invalid agent config: ") from exc


def parse_multi_agent_document(data: Dict[str, Any]) -> MultiAgentConfigDocument:
    """Validate a multi-agent config dict."""
    try:
        return MultiAgentConfigDocument.model_validate(data)
    except ValidationError as exc:
        raise wrap_validation_error(exc, prefix="Invalid multi-agent config: ") from exc


def _wrap_parse_error(exc: Exception, label: str, *, source: str) -> NoReturn:
    """Re-raise a parse failure as ConfigurationError naming the source file."""
    if exact_isinstance(exc, RecursionError):
        raise ConfigurationError(CONFIG_RECURSION_MSG) from exc
    raise ConfigurationError(
        f"Config file {source} is not valid {label}: {exception_text(exc)}"
    ) from exc


def parse_config_file_text(text: str, *, source: str, suffix: str) -> Dict[str, Any]:
    """Parse JSON or YAML config file text."""
    parse_errors = (RecursionError, ValueError)

    if suffix in {".yaml", ".yml"}:
        try:
            loaded = yaml.load(  # nosec B506 - _NoAliasSafeLoader subclass rejects YAML aliases
                text, Loader=_NoAliasSafeLoader
            )
        except parse_errors as exc:
            _wrap_parse_error(exc, "YAML", source=source)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Config file {source} is not valid YAML: {exception_text(exc)}"
            ) from exc
    else:
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as json_exc:
            if suffix == ".json":
                raise ConfigurationError(
                    f"Config file {source} is not valid JSON: {exception_text(json_exc)}"
                ) from json_exc
            try:
                loaded = yaml.load(  # nosec B506 - _NoAliasSafeLoader subclass rejects YAML aliases
                    text, Loader=_NoAliasSafeLoader
                )
            except parse_errors as exc:
                _wrap_parse_error(exc, "YAML", source=source)
            except yaml.YAMLError:
                raise ConfigurationError(
                    f"Config file {source} is not valid JSON: {exception_text(json_exc)}"
                ) from json_exc
        except parse_errors as exc:
            _wrap_parse_error(exc, "JSON", source=source)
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
    if isinstance(version, bool) or not isinstance(version, (str, int, float)):
        raise ConfigurationError(
            f"Config file {source} has unsupported version {version!r}; "
            f"supported: {sorted(_SUPPORTED_VERSIONS)}."
        )
    if isinstance(version, int) and abs(version) > _MAX_VERSION_INT:
        raise ConfigurationError(
            f"Config file {source} has an integer version outside the "
            f"supported range; supported: {sorted(_SUPPORTED_VERSIONS)}."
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
    "PromptsRecord",
    "PlannerRecord",
    "ResolvedSettings",
    "StreamingRecord",
    "ToolDispatchRecord",
    "new_snapshot_id",
    "new_snapshot_metadata",
    "parse_agent_document",
    "parse_config_file_text",
    "parse_multi_agent_document",
    "validate_config_version",
    "wrap_validation_error",
]
