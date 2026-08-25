"""Run-scoped prompt configuration snapshots for reproducibility and audit."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import yaml

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.prompt_snapshot import AbstractPromptRunSnapshot

PROMPT_SNAPSHOT_VERSION = 1
DATE_CONTEXT_MARKER = "# --- Current Date Information ---"
_NON_DETERMINISTIC_KEYS = frozenset({"exported_at", "snapshot_id"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_prompt_relevant_settings() -> dict[str, Any]:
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


def _strip_date_context(text: str) -> str:
    if DATE_CONTEXT_MARKER in text:
        return text.split(DATE_CONTEXT_MARKER, 1)[0]
    return text


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(
            f"'{label}' must be a JSON object; got {type(value).__name__}."
        )
    return dict(value)


def _require_str_list(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ConfigurationError(
            f"'{label}' must be a JSON array; got {type(value).__name__}."
        )
    items: list[str] = []
    for entry in value:
        if not isinstance(entry, str):
            raise ConfigurationError(
                f"Each '{label}' entry must be a string; got {entry!r}."
            )
        items.append(entry)
    return tuple(items)


def _require_workers_mapping(value: Any, label: str = "workers") -> dict[str, Any]:
    """Validate a workers map and that every entry (recursively) is an object."""
    workers = _require_mapping(value, label)
    for worker_name, worker_payload in workers.items():
        entry_label = f"{label}[{worker_name!r}]"
        if not isinstance(worker_payload, Mapping):
            raise ConfigurationError(
                f"{entry_label} must be a JSON object; "
                f"got {type(worker_payload).__name__}."
            )
        nested = worker_payload.get("workers")
        if nested is not None:
            _require_workers_mapping(nested, label=f"{entry_label}.workers")
    return dict(workers)


@dataclass(frozen=True)
class PromptRunSnapshot(AbstractPromptRunSnapshot):
    """Structured snapshot of prompt configuration for one agent run."""

    version: int
    snapshot_id: str
    exported_at: str
    planner: dict[str, Any]
    application_content: dict[str, Any]
    mandatory_instructions: tuple[str, ...] = ()
    rendered_tool_catalog: str = ""
    rendered_system_prompt: str = ""
    model_overlay: dict[str, Any] = field(default_factory=dict)
    resolved_settings: dict[str, Any] = field(default_factory=dict)
    workers: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "snapshot_id": self.snapshot_id,
            "exported_at": self.exported_at,
            "planner": dict(self.planner),
            "application_content": dict(self.application_content),
            "mandatory_instructions": list(self.mandatory_instructions),
            "rendered_tool_catalog": self.rendered_tool_catalog,
            "rendered_system_prompt": self.rendered_system_prompt,
            "model_overlay": dict(self.model_overlay),
            "resolved_settings": dict(self.resolved_settings),
            "metadata": dict(self.metadata),
        }
        if self.workers:
            payload["workers"] = dict(self.workers)
        return payload

    def deterministic_dict(self) -> dict[str, Any]:
        """Return the prompt surface with run-scoped noise removed.

        Strips snapshot_id, exported_at, caller metadata, and the date-context
        section so two captures of the same planner/settings/tools compare equal.
        """
        data = self.to_dict()
        for key in _NON_DETERMINISTIC_KEYS:
            data.pop(key, None)
        # Run metadata is not part of the prompt surface; retaining it would
        # make identical configurations compare unequal across runs.
        data.pop("metadata", None)
        if data.get("workers"):
            data["workers"] = {
                name: _strip_non_deterministic_mapping(worker)
                for name, worker in data["workers"].items()
            }
        data["rendered_system_prompt"] = _strip_date_context(
            str(data.get("rendered_system_prompt", ""))
        )
        return data

    def save(self, path: str | Path, *, format: str | None = None) -> Path:
        """Write this snapshot to disk as JSON or YAML.

        path must be a developer-controlled location. Callers must not pass
        untrusted or user-supplied paths; this method creates parent directories
        and writes without traversal or symlink containment checks.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_format = format or _infer_format(target)
        payload = self.to_dict()
        if resolved_format == "yaml":
            target.write_text(
                yaml.safe_dump(payload, sort_keys=True, allow_unicode=True),
                encoding="utf-8",
            )
        elif resolved_format == "json":
            target.write_text(
                json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
        else:
            raise ConfigurationError(
                f"Unsupported prompt snapshot format {resolved_format!r}; use 'json' or 'yaml'."
            )
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AbstractPromptRunSnapshot:
        raw = dict(data)
        try:
            version = int(raw.get("version", 0))
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"'version' must be an integer; got {raw.get('version')!r}."
            ) from exc
        if version != PROMPT_SNAPSHOT_VERSION:
            raise ConfigurationError(f"Unsupported prompt snapshot version: {version}.")
        planner = _require_mapping(raw.get("planner"), "planner")
        application_content = _require_mapping(
            raw.get("application_content"), "application_content"
        )
        mandatory_instructions = _require_str_list(
            raw.get("mandatory_instructions"), "mandatory_instructions"
        )
        rendered_tool_catalog = raw.get("rendered_tool_catalog", "")
        rendered_system_prompt = raw.get("rendered_system_prompt", "")
        if not isinstance(rendered_tool_catalog, str):
            raise ConfigurationError(
                "'rendered_tool_catalog' must be a string; "
                f"got {type(rendered_tool_catalog).__name__}."
            )
        if not isinstance(rendered_system_prompt, str):
            raise ConfigurationError(
                "'rendered_system_prompt' must be a string; "
                f"got {type(rendered_system_prompt).__name__}."
            )
        model_overlay = _require_mapping(raw.get("model_overlay", {}), "model_overlay")
        resolved_settings = _require_mapping(
            raw.get("resolved_settings", {}), "resolved_settings"
        )
        metadata = _require_mapping(raw.get("metadata", {}), "metadata")
        if "workers" not in raw or raw.get("workers") is None:
            workers: dict[str, Any] = {}
        else:
            workers = _require_workers_mapping(raw.get("workers"), "workers")
        return cls(
            version=version,
            snapshot_id=str(raw.get("snapshot_id", uuid4().hex)),
            exported_at=str(raw.get("exported_at", _utc_now())),
            planner=planner,
            application_content=application_content,
            mandatory_instructions=mandatory_instructions,
            rendered_tool_catalog=rendered_tool_catalog,
            rendered_system_prompt=rendered_system_prompt,
            model_overlay=model_overlay,
            resolved_settings=resolved_settings,
            workers=workers,
            metadata=metadata,
        )

    @classmethod
    def load(cls, path: str | Path) -> AbstractPromptRunSnapshot:
        target = Path(path)
        text = target.read_text(encoding="utf-8")
        source = str(target)
        data = _parse_snapshot_text(text, source=source, suffix=target.suffix.lower())
        if not isinstance(data, dict):
            raise ConfigurationError(
                f"Prompt snapshot from {source} must be a JSON object at the root; "
                f"got {type(data).__name__}."
            )
        try:
            return cls.from_dict(data)
        except ConfigurationError as exc:
            raise ConfigurationError(f"Prompt snapshot from {source}: {exc}") from exc


def _parse_snapshot_text(text: str, *, source: str, suffix: str) -> Any:
    """Parse snapshot file text as JSON or YAML with typed errors."""
    if suffix in {".yaml", ".yml"}:
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Prompt snapshot from {source} is not valid YAML: {exc}"
            ) from exc
        if parsed is None:
            raise ConfigurationError(f"Prompt snapshot from {source} is empty.")
        return parsed
    if suffix == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Prompt snapshot from {source} is not valid JSON: {exc}"
            ) from exc
        if parsed is None:
            raise ConfigurationError(f"Prompt snapshot from {source} is empty.")
        return parsed
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Prompt snapshot from {source} is not valid JSON or YAML: {exc}"
            ) from exc
        if parsed is None:
            raise ConfigurationError(f"Prompt snapshot from {source} is empty.")
        return parsed


def build_prompt_run_snapshot(
    *,
    planner_info: Mapping[str, Any],
    application_content: Mapping[str, Any],
    mandatory_instructions: tuple[str, ...] | list[str],
    rendered_tool_catalog: str,
    rendered_system_prompt: str,
    model_overlay: Mapping[str, Any],
    resolved_settings: Mapping[str, Any] | None = None,
    workers: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    snapshot_id: str | None = None,
    exported_at: str | None = None,
) -> PromptRunSnapshot:
    """Construct a versioned snapshot from captured planner and settings data."""
    return PromptRunSnapshot(
        version=PROMPT_SNAPSHOT_VERSION,
        snapshot_id=snapshot_id or uuid4().hex,
        exported_at=exported_at or _utc_now(),
        planner=dict(planner_info),
        application_content=dict(application_content),
        mandatory_instructions=tuple(mandatory_instructions),
        rendered_tool_catalog=rendered_tool_catalog,
        rendered_system_prompt=rendered_system_prompt,
        model_overlay=dict(model_overlay),
        resolved_settings=dict(resolved_settings or extract_prompt_relevant_settings()),
        workers=dict(workers or {}),
        metadata=dict(metadata or {}),
    )


def _strip_non_deterministic_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    data = dict(payload)
    for key in _NON_DETERMINISTIC_KEYS:
        data.pop(key, None)
    data.pop("metadata", None)
    rendered = data.get("rendered_system_prompt")
    if isinstance(rendered, str):
        data["rendered_system_prompt"] = _strip_date_context(rendered)
    nested_workers = data.get("workers")
    if isinstance(nested_workers, dict):
        data["workers"] = {
            name: _strip_non_deterministic_mapping(worker)
            for name, worker in nested_workers.items()
            if isinstance(worker, Mapping)
        }
    return data


def _infer_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    if suffix == ".json":
        return "json"
    return "json"


def _model_overlay_from_agent(agent: Any) -> dict[str, Any]:
    llm = agent.llm
    overlay: dict[str, Any] = {
        "adapter": llm.__class__.__name__,
        "model_name": getattr(llm, "model_name", getattr(llm, "model", "unknown")),
    }
    if hasattr(llm, "temperature"):
        overlay["temperature"] = llm.temperature
    if hasattr(llm, "max_tokens"):
        overlay["max_tokens"] = llm.max_tokens
    gen_kwargs = getattr(llm, "default_gen_kwargs", None)
    if isinstance(gen_kwargs, dict):
        for key in (
            "temperature",
            "max_tokens",
            "max_new_tokens",
            "top_p",
            "do_sample",
        ):
            if key in gen_kwargs and key not in overlay:
                overlay[key] = gen_kwargs[key]
    return overlay


def _worker_snapshots_from_agent(
    agent: Any,
    *,
    stack: tuple[int, ...],
) -> dict[str, Any]:
    workers: dict[str, Any] = {}
    planner = getattr(agent, "planner", None)
    tool_registry = getattr(planner, "tool_registry", None)
    if tool_registry is None:
        return workers
    for name, tool in tool_registry.get_all_tools().items():
        worker = getattr(tool, "worker", None)
        if worker is not None and getattr(worker, "planner", None) is not None:
            workers[name] = export_prompt_snapshot(worker, _stack=stack).to_dict()
    return workers


def export_prompt_snapshot(
    agent: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
    _stack: tuple[int, ...] = (),
) -> PromptRunSnapshot:
    """Capture every prompt configuration that would shape an agent run.

    One-call export of the prompt surface: application content, mandatory
    planner rules, rendered tool catalog, model overlay, and resolved
    settings. Does not require a run; captures the live planner state.
    """
    agent_id = id(agent)
    if agent_id in _stack:
        raise ConfigurationError(
            "Cycle detected while exporting worker prompt snapshots; "
            "a worker tool references an agent already being exported."
        )
    stack = _stack + (agent_id,)

    planner = getattr(agent, "planner", None)
    if planner is None:
        raise ConfigurationError("Agent does not expose a planner for prompt export.")
    capture = getattr(planner, "capture_prompt_configuration", None)
    if not callable(capture):
        raise ConfigurationError(
            "Planner does not support prompt configuration capture; "
            "expected capture_prompt_configuration()."
        )
    captured = capture()
    return build_prompt_run_snapshot(
        planner_info=captured["planner"],
        application_content=captured["application_content"],
        mandatory_instructions=captured["mandatory_instructions"],
        rendered_tool_catalog=str(captured["rendered_tool_catalog"]),
        rendered_system_prompt=str(captured["rendered_system_prompt"]),
        model_overlay=_model_overlay_from_agent(agent),
        resolved_settings=extract_prompt_relevant_settings(),
        workers=_worker_snapshots_from_agent(agent, stack=stack),
        metadata=dict(metadata or {}),
    )


__all__ = [
    "DATE_CONTEXT_MARKER",
    "PROMPT_SNAPSHOT_VERSION",
    "PromptRunSnapshot",
    "build_prompt_run_snapshot",
    "export_prompt_snapshot",
    "extract_prompt_relevant_settings",
]
