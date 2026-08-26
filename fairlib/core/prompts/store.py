"""Serialization of PromptBuilder state - the prompt store.

This is the canonical wire format for prompt content: a plain JSON-able dict
whose keys map to PromptBuilder fields (role_definition,
worker_instructions, format_instructions, examples).
role_definition is omitted on export when empty; apply_prompts treats a
missing key as no role. extract_prompts and apply_prompts are the round-trip
pair; parse_prompts_text
decodes JSON text into a fresh builder with typed errors naming the source;
save_builder and load_builder remain module-level conveniences for migration.

This is the serialization layer, not an authoring API - prompts are written
in Python as PromptBuilder content, and fairlib itself ships none. The same
schema is the prompts section of the agent config JSON handled by
fairlib.modules.agent.factory, and the format fair_prompt_optimizer reads and
writes, so application prompt content can move as data - exported, edited,
optimized, loaded back - without touching Python.

Hand-edited files are the expected input, so every malformed shape reports as
a typed ConfigurationError naming the problem - never a raw JSONDecodeError,
KeyError, TypeError, or a silently corrupted builder.

The module lives in core: every layer that round-trips prompt content
(planners, the agent factory) may import it, and core imports nothing back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Union

from fairlib.core.agent_config import (
    PromptContent,
    PromptRendered,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts.builders import PromptBuilder

# Legacy flat key names kept for migration validation in apply_prompts.
ROLE_DEFINITION_KEY = "role_definition"
TOOL_INSTRUCTIONS_KEY = "tool_instructions"
WORKER_INSTRUCTIONS_KEY = "worker_instructions"
FORMAT_INSTRUCTIONS_KEY = "format_instructions"
EXAMPLES_KEY = "examples"

PROMPTS_CONTENT_KEY = "content"
PROMPTS_RENDERED_KEY = "rendered"

# Legacy rendered key aliases (migration window).
RENDERED_TOOL_CATALOG_KEY = "rendered_tool_catalog"
RENDERED_SYSTEM_PROMPT_KEY = "rendered_system_prompt"
MANDATORY_INSTRUCTIONS_KEY = "mandatory_instructions"

DATE_CONTEXT_MARKER = "# --- Current Date Information ---"
_NON_DETERMINISTIC_KEYS = frozenset({"exported_at", "snapshot_id"})

CAPTURE_NOT_SUPPORTED_MSG = (
    "Planner does not support prompt configuration capture; "
    "expected capture_prompt_configuration()."
)


def strip_date_context(text: str) -> str:
    """Remove the run-scoped date-context section from a rendered system prompt."""
    if DATE_CONTEXT_MARKER in text:
        return text.split(DATE_CONTEXT_MARKER, 1)[0]
    return text


def extract_date_context_line(full_system_prompt: str) -> str | None:
    """Extract the date line from a full rendered system prompt, if present."""
    if DATE_CONTEXT_MARKER not in full_system_prompt:
        return None
    tail = full_system_prompt.split(DATE_CONTEXT_MARKER, 1)[1].strip()
    return tail.split("\n", 1)[0].strip() if tail else None


def extract_prompts(builder: PromptBuilder) -> Dict[str, Any]:
    """Extract a PromptBuilder's loadable content into a serializable dict."""
    return PromptContent.from_builder(builder).model_dump(
        mode="json", exclude_none=True
    )


def extract_rendered_prompt_document(planner: Any) -> Dict[str, Any]:
    """Extract application prompt content plus the rendered prompt surface."""
    capture = getattr(planner, "capture_prompt_configuration", None)
    if not callable(capture):
        raise ConfigurationError(CAPTURE_NOT_SUPPORTED_MSG)
    captured = capture()
    from fairlib.core.agent_config import PromptCapture

    if isinstance(captured, PromptCapture):
        capture_model = captured
    elif isinstance(captured, dict):
        try:
            capture_model = PromptCapture.model_validate(
                {
                    "content": captured.get(
                        "content", captured.get("application_content")
                    ),
                    "mandatory_instructions": captured.get(
                        "mandatory_instructions", []
                    ),
                    "tool_instructions": captured.get(
                        "tool_instructions",
                        captured.get("rendered_tool_catalog", ""),
                    ),
                    "system_prompt": captured.get(
                        "system_prompt",
                        captured.get("rendered_system_prompt", ""),
                    ),
                    "date_context": captured.get("date_context"),
                    "planner_class": (captured.get("planner") or {}).get("class"),
                    "provider": (captured.get("planner") or {}).get("provider"),
                    "sanitizer_enabled": (captured.get("planner") or {}).get(
                        "sanitizer_enabled"
                    ),
                    "stream_enabled": (captured.get("planner") or {}).get(
                        "stream_enabled"
                    ),
                }
            )
        except Exception as exc:
            if isinstance(exc, ConfigurationError):
                raise
            raise ConfigurationError(
                f"Invalid capture_prompt_configuration payload: {exc}"
            ) from exc
    else:
        raise ConfigurationError(
            "capture_prompt_configuration() must return a PromptCapture or dict; "
            f"got {type(captured).__name__}."
        )
    rendered = PromptRendered(
        mandatory_instructions=capture_model.mandatory_instructions,
        tool_instructions=capture_model.tool_instructions,
        system_prompt=capture_model.system_prompt,
        date_context=capture_model.date_context,
    )
    return nest_prompts_for_export(
        capture_model.content.model_dump(mode="json", exclude_none=True),
        rendered.model_dump(mode="json", exclude_none=True),
    )


def nest_prompts_for_export(
    content: Dict[str, Any], rendered: Dict[str, Any]
) -> Dict[str, Any]:
    """Wrap loadable prompt content and derived render output for agent config."""
    return {PROMPTS_CONTENT_KEY: content, PROMPTS_RENDERED_KEY: rendered}


def prompts_content_for_load(prompts: Any) -> Dict[str, Any]:
    """Return the loadable prompt content section from an agent config prompts block."""
    if prompts is None:
        return {}
    if not isinstance(prompts, dict):
        raise ConfigurationError(
            f"'prompts' must be a JSON object; got {type(prompts).__name__}."
        )
    if PROMPTS_RENDERED_KEY in prompts or PROMPTS_CONTENT_KEY in prompts:
        if PROMPTS_CONTENT_KEY not in prompts:
            raise ConfigurationError(
                f"'prompts.{PROMPTS_CONTENT_KEY}' is required when the nested "
                "prompts layout is used."
            )
        content = prompts[PROMPTS_CONTENT_KEY]
        if not isinstance(content, dict):
            raise ConfigurationError(
                f"'prompts.{PROMPTS_CONTENT_KEY}' must be a JSON object; "
                f"got {type(content).__name__}."
            )
        try:
            return PromptContent.model_validate(content).model_dump(
                mode="json", exclude_none=True
            )
        except Exception as exc:
            raise ConfigurationError(f"Invalid prompt content: {exc}") from exc
    try:
        return PromptContent.model_validate(prompts).model_dump(
            mode="json", exclude_none=True
        )
    except Exception as exc:
        raise ConfigurationError(f"Invalid prompt content: {exc}") from exc


def deterministic_view(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return an agent config with run-scoped noise removed for comparison."""
    from fairlib.core.agent_config import deterministic_view as _doc_view

    if not isinstance(config, Mapping):
        raise ConfigurationError(
            f"Config must be a JSON object; got {type(config).__name__}."
        )
    return _doc_view(dict(config))


def _section_list(prompts: Dict[str, Any], key: str) -> List[Any]:
    """One list-valued section, validated. Absent or null reads as empty."""
    value = prompts.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ConfigurationError(
            f"'{key}' must be a JSON array; got {type(value).__name__}."
        )
    return value


def _entry_str(value: Any, key: str) -> str:
    """One string entry of a list section, validated."""
    if not isinstance(value, str):
        raise ConfigurationError(f"Each '{key}' entry must be a string; got {value!r}.")
    return value


def apply_prompts(prompts: Dict[str, Any], builder: PromptBuilder) -> PromptBuilder:
    """Apply a prompt dict onto a PromptBuilder, replacing its content."""
    if not isinstance(prompts, dict):
        raise ConfigurationError(
            "Prompt content must be a JSON object mapping PromptBuilder "
            f"fields; got {type(prompts).__name__}."
        )
    legacy_tools = prompts.get(TOOL_INSTRUCTIONS_KEY)
    if legacy_tools:
        raise ConfigurationError(
            f"'{TOOL_INSTRUCTIONS_KEY}' in prompt content is not supported; "
            "tool descriptions are generated from the tool registry."
        )
    try:
        content = PromptContent.model_validate(prompts)
    except Exception as exc:
        raise ConfigurationError(f"Invalid prompt content: {exc}") from exc
    return content.apply_to(builder)


def parse_prompts_text(text: str, source: str) -> PromptBuilder:
    """Decode prompt-store JSON text into a fresh PromptBuilder."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Prompt content from {source} is not valid JSON: {exc}"
        ) from exc
    try:
        return apply_prompts(data, PromptBuilder())
    except ConfigurationError as exc:
        raise ConfigurationError(f"Prompt content from {source}: {exc}") from exc


def load_builder(path: Union[str, Path]) -> PromptBuilder:
    """Build a fresh PromptBuilder from a legacy prompt file in the store format."""
    return parse_prompts_text(Path(path).read_text(encoding="utf-8"), str(path))


def save_builder(builder: PromptBuilder, path: Union[str, Path]) -> Dict[str, Any]:
    """Write a PromptBuilder's loadable content to a legacy prompt file."""
    prompts = extract_prompts(builder)
    Path(path).write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return prompts
