"""Serialization of PromptBuilder state - the prompt store.

This is the canonical wire format for prompt content: a plain JSON-able dict
whose keys map 1:1 to PromptBuilder fields (role_definition,
tool_instructions, worker_instructions, format_instructions, examples).
extract_prompts and apply_prompts are the round-trip pair; save_builder and
load_builder are the file-level conveniences built on them.

The same schema is the prompts section of the agent config JSON handled by
fairlib.utils.config_manager, and the format fair_prompt_optimizer reads and
writes. The shipped planner defaults under fairlib/modules/planning/prompts/
are files in this format, so a user customizes a planner by copying a shipped
file, editing the text, and loading it - no Python changes.

Lives in core: planners load their default prompts through this module, and
modules may import only core.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

from fairlib.core.prompts.builders import PromptBuilder
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    ToolInstruction,
    WorkerInstruction,
)


def extract_prompts(builder: PromptBuilder) -> Dict[str, Any]:
    """Extract a PromptBuilder's content into the serializable prompt dict.

    The canonical serialization of PromptBuilder state; the inverse of
    apply_prompts.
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
        elif isinstance(ti, dict):
            tool_instructions.append(ti)

    worker_instructions = []
    for wi in builder.worker_instructions:
        if hasattr(wi, "name") and hasattr(wi, "role_description"):
            worker_instructions.append(
                {"name": wi.name, "role_description": wi.role_description}
            )
        elif isinstance(wi, dict):
            worker_instructions.append(wi)

    format_instructions = []
    for fi in builder.format_instructions:
        if hasattr(fi, "text"):
            format_instructions.append(fi.text)
        else:
            format_instructions.append(str(fi))

    examples = []
    for ex in builder.examples:
        if hasattr(ex, "text"):
            examples.append(ex.text)
        else:
            examples.append(str(ex))

    return {
        "role_definition": role_definition_text,
        "tool_instructions": tool_instructions,
        "worker_instructions": worker_instructions,
        "format_instructions": format_instructions,
        "examples": examples,
    }


def apply_prompts(prompts: Dict[str, Any], builder: PromptBuilder) -> PromptBuilder:
    """Apply a prompt dict onto a PromptBuilder, replacing its content.

    The canonical deserialization; the inverse of extract_prompts. List
    fields are cleared and replaced; a missing key leaves that field empty.
    Unknown keys (for example a version stamp) are ignored, so a prompt file
    may carry provenance metadata alongside the content.
    """
    if prompts.get("role_definition"):
        builder.role_definition = RoleDefinition(prompts["role_definition"])

    builder.tool_instructions.clear()
    for ti in prompts.get("tool_instructions", []):
        builder.tool_instructions.append(ToolInstruction(ti["name"], ti["description"]))

    builder.worker_instructions.clear()
    for wi in prompts.get("worker_instructions", []):
        builder.worker_instructions.append(
            WorkerInstruction(wi["name"], wi["role_description"])
        )

    builder.format_instructions.clear()
    for fi_text in prompts.get("format_instructions", []):
        builder.format_instructions.append(FormatInstruction(fi_text))

    builder.examples.clear()
    for ex_text in prompts.get("examples", []):
        builder.examples.append(Example(ex_text))

    return builder


def load_builder(path: Union[str, Path]) -> PromptBuilder:
    """Build a fresh PromptBuilder from a prompt file in the store format.

    The one-call path for loading a custom prompt file:
    planner.prompt_builder = load_builder("my_prompts.json"). Assignment
    through the planner property also invalidates its prepared-prompt cache.
    """
    text = Path(path).read_text(encoding="utf-8")
    return apply_prompts(json.loads(text), PromptBuilder())


def save_builder(builder: PromptBuilder, path: Union[str, Path]) -> Dict[str, Any]:
    """Write a PromptBuilder's content to a prompt file; returns the dict.

    The starting point for customization: save a shipped default, edit the
    text, load it back with load_builder.
    """
    prompts = extract_prompts(builder)
    Path(path).write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return prompts
