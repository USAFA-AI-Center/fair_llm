"""Comma-separated key=value tool_input repair for small local models."""

from __future__ import annotations

import json
import re
from collections.abc import Set
from typing import TYPE_CHECKING, Optional

from fairlib.core.events import ToolInputRepairedEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.limits import bounded, limit
from fairlib.core.interfaces.tools import StringInput

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractToolRegistry



def _event_text(text: str) -> str:
    """Bound text carried on a repair event by limits.planner.max_event_text_chars."""
    return bounded(text, limit("limits", "planner", "max_event_text_chars"))

# Small local models sometimes pack several schema fields into one
# tool_input line (host=foo, port=502). Require >=2 pairs before repair.
_KV_FRAGMENT_RE = re.compile(r"(\w+)\s*=\s*([^,]+?)(?=,\s*\w+\s*=|$)")
_GAP_ONLY_RE = re.compile(r"^[\s,]*$")


def _strip_wrapping_quotes(value: str) -> str:
    return value.strip().strip("'\"")


def _normalize_kv_value(key: str, value: str) -> str:
    """Drop a redundant key= prefix models sometimes nest inside values."""
    cleaned = _strip_wrapping_quotes(value)
    prefix = f"{key}="
    if cleaned.lower().startswith(prefix.lower()):
        return _strip_wrapping_quotes(cleaned[len(prefix) :])
    return cleaned


def _kv_fragments_cover_input(stripped: str, matches: list[re.Match[str]]) -> bool:
    """True when matched key=value spans cover the whole input (gaps are commas/space)."""
    cursor = 0
    for match in matches:
        gap = stripped[cursor : match.start()]
        if gap and _GAP_ONLY_RE.fullmatch(gap) is None:
            return False
        cursor = match.end()
    trailing = stripped[cursor:]
    return not trailing or _GAP_ONLY_RE.fullmatch(trailing) is not None


def allowed_keys_for_tool(
    tool_name: str,
    tool_registry: Optional[AbstractToolRegistry],
) -> Optional[frozenset[str]]:
    """Return declared input_schema field names, or None when unavailable."""
    if tool_registry is None:
        return None
    tool = tool_registry.get_all_tools().get(tool_name)
    if tool is None:
        return None
    fields = getattr(tool.input_schema, "model_fields", None)
    if not fields:
        return None
    return frozenset(fields)


def repair_mangled_kv_tool_input(
    tool_input: object,
    *,
    event_bus: Optional[AbstractEventBus] = None,
    provider: str = "mal",
    tool_name: str = "",
    allowed_keys: Optional[Set[str]] = None,
) -> object:
    """Parse comma-separated key=value blobs into a dict when unambiguous.

    Intended for ICS-style scalar fields (host, port, timeout_s). Values stay
    strings; Pydantic model_validate owns numeric coercion. When matched
    fragments do not cover the whole input (for example a comma inside a
    value), repair is refused and the original string is returned unchanged.
    When allowed_keys is provided, only those keys are kept so attacker-
    influenceable extras cannot reach MCP tools that validate with
    extra=allow. Successful rewrites emit ToolInputRepairedEvent when an
    event bus is provided.
    """
    if not isinstance(tool_input, str):
        return tool_input
    stripped = tool_input.strip()
    if not stripped or "=" not in stripped:
        return tool_input
    matches = list(_KV_FRAGMENT_RE.finditer(stripped))
    if len(matches) < 2:
        return tool_input
    if not _kv_fragments_cover_input(stripped, matches):
        return tool_input
    repaired = {
        match.group(1): _normalize_kv_value(match.group(1), match.group(2))
        for match in matches
    }
    if allowed_keys is not None:
        repaired = {
            key: value for key, value in repaired.items() if key in allowed_keys
        }
        # Keep the filtered mapping even when only one in-schema key remains so
        # dropped extras are never restored into the returned value. Empty
        # after filter means refuse repair.
        if not repaired:
            return tool_input
    if event_bus is not None:
        event_bus.emit(
            ToolInputRepairedEvent(
                provider=provider,
                tool_name=tool_name,
                original_text=_event_text(stripped),
                repaired_text=_event_text(json.dumps(repaired, sort_keys=True)),
            )
        )
    return repaired


def filter_tool_input_to_schema(
    tool_input: object,
    allowed_keys: Optional[Set[str]],
) -> object:
    """Drop undeclared keys from a dict tool_input when a whitelist is set.

    Used for JSON-shaped tool_input so extras never reach Action, memory, or
    MCP even when KV repair did not run.
    """
    if allowed_keys is None or not isinstance(tool_input, dict):
        return tool_input
    return {key: value for key, value in tool_input.items() if key in allowed_keys}


def should_repair_kv_tool_input(
    tool_name: str,
    tool_registry: Optional[AbstractToolRegistry],
) -> bool:
    """Only repair KV blobs for tools with multiple required schema fields.

    Mirrors ToolExecutor._single_text_target: a schema with one required
    field (and optional defaults) is a free-text tool and must not be
    rewritten into a dict. Registry None refuses repair (callers that need
    repair must construct a real planner with a registry).
    """
    if tool_registry is None:
        return False
    tool = tool_registry.get_all_tools().get(tool_name)
    if tool is None:
        return False
    if tool.input_schema is StringInput:
        return False
    fields = getattr(tool.input_schema, "model_fields", None)
    if not fields:
        return False
    required = [name for name, field in fields.items() if field.is_required()]
    return len(required) >= 2
