"""Serialization of PromptBuilder state - the prompt store.

This is the canonical wire format for prompt content: a plain JSON-able dict
whose keys map to PromptBuilder fields (role_definition,
tool_instructions, worker_instructions, format_instructions, examples).
role_definition is omitted on export when empty; apply_prompts treats a
missing key as no role. extract_prompts and apply_prompts are the round-trip
pair; parse_prompts_text
decodes JSON text into a fresh builder with typed errors naming the source;
save_builder and load_builder are the file-level conveniences built on them.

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

from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts.builders import PromptBuilder
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    ToolInstruction,
    WorkerInstruction,
)

# The schema keys of the store format, one per PromptBuilder content field.
# Named constants rather than scattered literals: the agent factory reads the
# same section out of agent config files by these names.
ROLE_DEFINITION_KEY = "role_definition"
TOOL_INSTRUCTIONS_KEY = "tool_instructions"
WORKER_INSTRUCTIONS_KEY = "worker_instructions"
FORMAT_INSTRUCTIONS_KEY = "format_instructions"
EXAMPLES_KEY = "examples"

# Capture payload keys (issue #81).
APPLICATION_CONTENT_KEY = "application_content"

# Nested prompts section keys in agent config export.
PROMPTS_CONTENT_KEY = "content"
PROMPTS_RENDERED_KEY = "rendered"

# Rendered prompt surface fields (issue #81); ignored by apply_prompts on load.
MANDATORY_INSTRUCTIONS_KEY = "mandatory_instructions"
RENDERED_TOOL_CATALOG_KEY = "rendered_tool_catalog"
RENDERED_SYSTEM_PROMPT_KEY = "rendered_system_prompt"

DATE_CONTEXT_MARKER = "# --- Current Date Information ---"
_NON_DETERMINISTIC_KEYS = frozenset({"exported_at", "snapshot_id"})

CONFIG_RECURSION_MSG = (
    "config nesting exceeds the interpreter's recursion limit"
)
CAPTURE_NOT_SUPPORTED_MSG = (
    "Planner does not support prompt configuration capture; "
    "expected capture_prompt_configuration()."
)


def strip_date_context(text: str) -> str:
    """Remove the run-scoped date-context section from a rendered system prompt."""
    if DATE_CONTEXT_MARKER in text:
        return text.split(DATE_CONTEXT_MARKER, 1)[0]
    return text


def extract_prompts(builder: PromptBuilder) -> Dict[str, Any]:
    """Extract a PromptBuilder's content into the serializable prompt dict.

    The canonical serialization of PromptBuilder state; the inverse of
    apply_prompts. role_definition is included only when non-empty. An entry
    that does not expose the expected fields raises ConfigurationError rather
    than being silently dropped from the file.
    """
    role_def = builder.role_definition
    if role_def is None:
        role_definition_text = None
    elif hasattr(role_def, "text"):
        role_definition_text = role_def.text
    else:
        role_definition_text = str(role_def)

    tool_instructions = []
    for ti in builder.tool_instructions:
        if hasattr(ti, "name") and hasattr(ti, "description"):
            tool_instructions.append({"name": ti.name, "description": ti.description})
        else:
            raise ConfigurationError(
                f"Cannot serialize {TOOL_INSTRUCTIONS_KEY} entry {ti!r}: expected "
                "an item with 'name' and 'description' attributes."
            )

    worker_instructions = []
    for wi in builder.worker_instructions:
        if hasattr(wi, "name") and hasattr(wi, "role_description"):
            worker_instructions.append(
                {"name": wi.name, "role_description": wi.role_description}
            )
        else:
            raise ConfigurationError(
                f"Cannot serialize {WORKER_INSTRUCTIONS_KEY} entry {wi!r}: expected "
                "an item with 'name' and 'role_description' attributes."
            )

    format_instructions = []
    for fi in builder.format_instructions:
        format_instructions.append(fi.text if hasattr(fi, "text") else str(fi))

    examples = []
    for ex in builder.examples:
        examples.append(ex.text if hasattr(ex, "text") else str(ex))

    payload = {
        TOOL_INSTRUCTIONS_KEY: tool_instructions,
        WORKER_INSTRUCTIONS_KEY: worker_instructions,
        FORMAT_INSTRUCTIONS_KEY: format_instructions,
        EXAMPLES_KEY: examples,
    }
    if role_definition_text:
        payload[ROLE_DEFINITION_KEY] = role_definition_text
    return payload


def extract_rendered_prompt_document(planner: Any) -> Dict[str, Any]:
    """Extract application prompt content plus the rendered prompt surface.

    Returns the five store keys plus mandatory_instructions, rendered_tool_catalog,
    and rendered_system_prompt. apply_prompts ignores the rendered keys on load.
    """
    capture = getattr(planner, "capture_prompt_configuration", None)
    if not callable(capture):
        raise ConfigurationError(CAPTURE_NOT_SUPPORTED_MSG)
    captured = capture()
    if not isinstance(captured, dict):
        raise ConfigurationError(
            "capture_prompt_configuration() must return a JSON object; "
            f"got {type(captured).__name__}."
        )
    required = (
        APPLICATION_CONTENT_KEY,
        MANDATORY_INSTRUCTIONS_KEY,
        RENDERED_TOOL_CATALOG_KEY,
        RENDERED_SYSTEM_PROMPT_KEY,
    )
    for key in required:
        if key not in captured:
            raise ConfigurationError(
                f"capture_prompt_configuration() is missing required key {key!r}."
            )
    application_content = captured[APPLICATION_CONTENT_KEY]
    if not isinstance(application_content, dict):
        raise ConfigurationError(
            f"'{APPLICATION_CONTENT_KEY}' must be a JSON object; "
            f"got {type(application_content).__name__}."
        )
    rendered = {
        MANDATORY_INSTRUCTIONS_KEY: list(captured[MANDATORY_INSTRUCTIONS_KEY]),
        RENDERED_TOOL_CATALOG_KEY: str(captured[RENDERED_TOOL_CATALOG_KEY]),
        RENDERED_SYSTEM_PROMPT_KEY: str(captured[RENDERED_SYSTEM_PROMPT_KEY]),
    }
    return nest_prompts_for_export(dict(application_content), rendered)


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
        return content
    return prompts


def deterministic_view(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return an agent config with run-scoped noise removed for comparison.

    Strips snapshot_id, exported_at, metadata, and the date-context section from
    rendered_system_prompt at every nesting level in workers and manager maps.
    """
    if not isinstance(config, Mapping):
        raise ConfigurationError(
            f"Config must be a JSON object; got {type(config).__name__}."
        )
    try:
        return _strip_non_deterministic_config(dict(config), stack=())
    except RecursionError as exc:
        raise ConfigurationError(CONFIG_RECURSION_MSG) from exc


def _strip_non_deterministic_config(
    payload: Dict[str, Any],
    *,
    stack: tuple[int, ...],
) -> Dict[str, Any]:
    """Recursively strip run-scoped keys from an agent config tree."""
    data = dict(payload)
    for key in _NON_DETERMINISTIC_KEYS:
        data.pop(key, None)
    data.pop("metadata", None)
    prompts = data.get("prompts")
    if isinstance(prompts, dict):
        prompts_copy = dict(prompts)
        rendered_section = prompts_copy.get(PROMPTS_RENDERED_KEY)
        if isinstance(rendered_section, dict):
            rendered_copy = dict(rendered_section)
            rendered_text = rendered_copy.get(RENDERED_SYSTEM_PROMPT_KEY)
            if isinstance(rendered_text, str):
                rendered_copy[RENDERED_SYSTEM_PROMPT_KEY] = strip_date_context(
                    rendered_text
                )
            prompts_copy[PROMPTS_RENDERED_KEY] = rendered_copy
        elif isinstance(prompts_copy.get(RENDERED_SYSTEM_PROMPT_KEY), str):
            prompts_copy[RENDERED_SYSTEM_PROMPT_KEY] = strip_date_context(
                prompts_copy[RENDERED_SYSTEM_PROMPT_KEY]
            )
        data["prompts"] = prompts_copy
    workers = data.get("workers")
    if isinstance(workers, dict):
        stripped_workers: Dict[str, Any] = {}
        for name, worker in workers.items():
            if isinstance(worker, Mapping):
                worker_id = id(worker)
                if worker_id in stack:
                    raise ConfigurationError(
                        "Cycle detected while stripping non-deterministic "
                        "config keys; a nested section references an ancestor "
                        "node in the nesting tree."
                    )
                stripped_workers[name] = _strip_non_deterministic_config(
                    dict(worker),
                    stack=stack + (worker_id,),
                )
            else:
                stripped_workers[name] = worker
        data["workers"] = stripped_workers
    manager = data.get("manager")
    if isinstance(manager, Mapping):
        manager_id = id(manager)
        if manager_id in stack:
            raise ConfigurationError(
                "Cycle detected while stripping non-deterministic config keys; "
                "a nested section references an ancestor node in the nesting tree."
            )
        data["manager"] = _strip_non_deterministic_config(
            dict(manager),
            stack=stack + (manager_id,),
        )
    return data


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
    """Apply a prompt dict onto a PromptBuilder, replacing its content.

    The canonical deserialization; the inverse of extract_prompts. Every
    field is replaced: lists are cleared and refilled, and role_definition
    is set to None when the key is missing, null, or an empty string - the
    same file produces the same builder whether it lands on a fresh builder
    (load_builder) or a live one (load_prompts_into_agent hot-reload).
    Unknown keys (for example a version stamp) are ignored, so a prompt
    file may carry provenance metadata alongside the content.

    Validation is two-phase: the whole dict is validated and every typed
    item constructed BEFORE the builder is touched, so a malformed input
    never leaves the builder half-mutated. When applying onto a planner's
    live builder after its first plan call, re-assign the planner's
    prompt_builder property or call invalidate_prompt_cache() afterwards -
    the prepared-prompt cache cannot see in-place changes
    (the agent factory's load_prompts_into_agent does this automatically).

    Raises:
        ConfigurationError: when the content is not a JSON object, a section
            has the wrong shape, or an entry is missing a required field -
            hand-edited prompt files are the expected input here, so
            malformed shapes are reported as typed configuration failures,
            never raw KeyError or TypeError, and never a partial apply.
    """
    if not isinstance(prompts, dict):
        raise ConfigurationError(
            "Prompt content must be a JSON object mapping PromptBuilder "
            f"fields; got {type(prompts).__name__}."
        )

    role: Union[RoleDefinition, None] = None
    role_raw = prompts.get(ROLE_DEFINITION_KEY)
    if role_raw is not None:
        if not isinstance(role_raw, str):
            raise ConfigurationError(
                f"'{ROLE_DEFINITION_KEY}' must be a string; "
                f"got {type(role_raw).__name__}."
            )
        if role_raw:
            role = RoleDefinition(role_raw)

    tool_items = []
    for ti in _section_list(prompts, TOOL_INSTRUCTIONS_KEY):
        if not isinstance(ti, dict) or "name" not in ti or "description" not in ti:
            raise ConfigurationError(
                f"Each {TOOL_INSTRUCTIONS_KEY} entry must be an object with "
                f"'name' and 'description'; got {ti!r}."
            )
        tool_items.append(ToolInstruction(ti["name"], ti["description"]))

    worker_items = []
    for wi in _section_list(prompts, WORKER_INSTRUCTIONS_KEY):
        if not isinstance(wi, dict) or "name" not in wi or "role_description" not in wi:
            raise ConfigurationError(
                f"Each {WORKER_INSTRUCTIONS_KEY} entry must be an object with "
                f"'name' and 'role_description'; got {wi!r}."
            )
        worker_items.append(WorkerInstruction(wi["name"], wi["role_description"]))

    format_items = [
        FormatInstruction(_entry_str(fi, FORMAT_INSTRUCTIONS_KEY))
        for fi in _section_list(prompts, FORMAT_INSTRUCTIONS_KEY)
    ]
    example_items = [
        Example(_entry_str(ex, EXAMPLES_KEY))
        for ex in _section_list(prompts, EXAMPLES_KEY)
    ]

    # Everything validated - now mutate.
    builder.role_definition = role
    builder.tool_instructions.clear()
    builder.tool_instructions.extend(tool_items)
    builder.worker_instructions.clear()
    builder.worker_instructions.extend(worker_items)
    builder.format_instructions.clear()
    builder.format_instructions.extend(format_items)
    builder.examples.clear()
    builder.examples.extend(example_items)

    return builder


def parse_prompts_text(text: str, source: str) -> PromptBuilder:
    """Decode prompt-store JSON text into a fresh PromptBuilder.

    The single decode-and-apply path behind every prompt-file loader, so
    all of them fail identically. source names the origin in error
    messages.

    Raises:
        ConfigurationError: when the text is not valid JSON or its shape
            does not match the store format.
    """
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
    """Build a fresh PromptBuilder from a prompt file in the store format.

    The one-call path for loading a custom prompt file:
    planner.prompt_builder = load_builder("my_prompts.json"). Assignment
    through the planner property also invalidates its prepared-prompt cache.

    Raises:
        ConfigurationError: when the file is not valid JSON or its shape
            does not match the store format (hand-edited files are the
            expected input; a stray comma reports as a typed failure
            naming the file, not a raw JSONDecodeError).
        FileNotFoundError: when the file does not exist.
    """
    return parse_prompts_text(Path(path).read_text(encoding="utf-8"), str(path))


def save_builder(builder: PromptBuilder, path: Union[str, Path]) -> Dict[str, Any]:
    """Write a PromptBuilder's content to a prompt file; returns the dict.

    The export side of the round trip: the file a team edits, shares, or
    feeds to fair_prompt_optimizer, brought back with load_builder.
    """
    prompts = extract_prompts(builder)
    Path(path).write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return prompts
