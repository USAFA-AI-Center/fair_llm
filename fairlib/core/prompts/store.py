"""The prompt store: JSON serialization of PromptBuilder content.

The dict keys map 1:1 to the builder's content fields. extract_prompts and
apply_prompts are the round-trip pair; save_builder and load_builder are the
file conveniences. The same schema is the prompts section of agent config
files and the format fair_prompt_optimizer reads and writes. Hand-edited
files are expected input, so every malformed shape is a ConfigurationError.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.prompts.builders import PromptBuilder
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    ToolInstruction,
    WorkerInstruction,
)

# Store format keys, one per PromptBuilder content field; the agent factory
# reads the same section of agent config files by these names.
ROLE_DEFINITION_KEY = "role_definition"
TOOL_INSTRUCTIONS_KEY = "tool_instructions"
WORKER_INSTRUCTIONS_KEY = "worker_instructions"
FORMAT_INSTRUCTIONS_KEY = "format_instructions"
EXAMPLES_KEY = "examples"


def extract_prompts(builder: PromptBuilder) -> Dict[str, Any]:
    """Extract a PromptBuilder's content into the prompt dict; the inverse of apply_prompts.

    An entry without the expected attributes raises ConfigurationError rather
    than being dropped.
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

    return {
        ROLE_DEFINITION_KEY: role_definition_text,
        TOOL_INSTRUCTIONS_KEY: tool_instructions,
        WORKER_INSTRUCTIONS_KEY: worker_instructions,
        FORMAT_INSTRUCTIONS_KEY: format_instructions,
        EXAMPLES_KEY: examples,
    }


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
        raise ConfigurationError(
            f"Each '{key}' entry must be a string; got {value!r}."
        )
    return value


def apply_prompts(prompts: Dict[str, Any], builder: PromptBuilder) -> PromptBuilder:
    """Apply a prompt dict onto a PromptBuilder, replacing all of its content; the inverse of extract_prompts.

    Lists are cleared and refilled, role_definition becomes None when missing
    or empty, and unknown keys are ignored. The whole dict is validated before
    the builder is touched, so a malformed input never leaves it half-mutated.
    When applying onto a planner's live builder, re-assign the planner's
    prompt_builder or call invalidate_prompt_cache afterwards.

    Raises:
        ConfigurationError: when the content is not a JSON object, a section
            has the wrong shape, or an entry is missing a required field.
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

    # Everything is validated; mutate.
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
    """Decode prompt-store JSON text into a fresh PromptBuilder; source names the origin in errors.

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

    Raises:
        ConfigurationError: when the file is not valid JSON or its shape
            does not match the store format.
        FileNotFoundError: when the file does not exist.
    """
    return parse_prompts_text(Path(path).read_text(encoding="utf-8"), str(path))


def save_builder(builder: PromptBuilder, path: Union[str, Path]) -> Dict[str, Any]:
    """Write a PromptBuilder's content to a prompt file and return the dict."""
    prompts = extract_prompts(builder)
    Path(path).write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return prompts
