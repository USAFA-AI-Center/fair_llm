"""Prompt construction: item value types, wire models, PromptBuilder, and schema rendering.

The package is split by concern: item value types in items, the wire models
(PromptContent, PromptRendered, PromptsSection, PromptCapture) in models,
PromptBuilder in builders, and schema-to-text rendering in schema_render.
Every public name, including History and AgentCapability from their own
modules, is lazily re-exported here so "from fairlib.core.prompts import X" works.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_LOAD_MAP = {
    # Prompt item value types
    "PromptItem": "fairlib.core.prompts.items",
    "RoleDefinition": "fairlib.core.prompts.items",
    "ToolInstruction": "fairlib.core.prompts.items",
    "ToolCatalogEntry": "fairlib.core.prompts.items",
    "WorkerInstruction": "fairlib.core.prompts.items",
    "FormatInstruction": "fairlib.core.prompts.items",
    "Example": "fairlib.core.prompts.items",
    # Schema-to-text rendering
    "render_schema_fields": "fairlib.core.prompts.schema_render",
    "render_schema_example": "fairlib.core.prompts.schema_render",
    "render_schema_hint": "fairlib.core.prompts.schema_render",
    "render_text_input_hint": "fairlib.core.prompts.schema_render",
    "render_side_effect_hint": "fairlib.core.prompts.schema_render",
    "render_scheduling_rule": "fairlib.core.prompts.schema_render",
    # Builders
    "PromptBuilder": "fairlib.core.prompts.builders",
    # Wire models
    "PromptContent": "fairlib.core.prompts.models",
    "PromptEntry": "fairlib.core.prompts.models",
    "PromptRendered": "fairlib.core.prompts.models",
    "PromptsSection": "fairlib.core.prompts.models",
    "PromptCapture": "fairlib.core.prompts.models",
    # Re-exports from sibling modules
    "History": "fairlib.core.history",
    "AgentCapability": "fairlib.core.capabilities",
}

__all__ = [
    "PromptItem",
    "RoleDefinition",
    "ToolInstruction",
    "ToolCatalogEntry",
    "WorkerInstruction",
    "FormatInstruction",
    "Example",
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
    "render_text_input_hint",
    "render_side_effect_hint",
    "render_scheduling_rule",
    "PromptBuilder",
    "PromptContent",
    "PromptEntry",
    "PromptRendered",
    "PromptsSection",
    "PromptCapture",
    "History",
    "AgentCapability",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve the public prompt package surface."""
    if name in _LAZY_LOAD_MAP:
        module = importlib.import_module(_LAZY_LOAD_MAP[name])
        attribute = getattr(module, name)
        globals()[name] = attribute
        return attribute
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the public prompt package names for tab completion and dir()."""
    return sorted(__all__)


if TYPE_CHECKING:
    from fairlib.core.capabilities import AgentCapability
    from fairlib.core.history import History
    from fairlib.core.prompts.builders import PromptBuilder
    from fairlib.core.prompts.items import (
        Example,
        FormatInstruction,
        PromptItem,
        RoleDefinition,
        ToolCatalogEntry,
        ToolInstruction,
        WorkerInstruction,
    )
    from fairlib.core.prompts.models import (
        PromptCapture,
        PromptContent,
        PromptEntry,
        PromptRendered,
        PromptsSection,
    )
    from fairlib.core.prompts.schema_render import (
        render_scheduling_rule,
        render_schema_example,
        render_schema_fields,
        render_schema_hint,
        render_side_effect_hint,
        render_text_input_hint,
    )
