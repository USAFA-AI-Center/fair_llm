"""Prompt construction: item value types, PromptBuilder, schema rendering, and the prompt store.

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
    "DateContextMixin": "fairlib.core.prompts.items",
    # Schema-to-text rendering
    "render_schema_fields": "fairlib.core.prompts.schema_render",
    "render_schema_example": "fairlib.core.prompts.schema_render",
    "render_schema_hint": "fairlib.core.prompts.schema_render",
    # Builders
    "PromptBuilder": "fairlib.core.prompts.builders",
    # Prompt store
    "extract_prompts": "fairlib.core.prompts.store",
    "apply_prompts": "fairlib.core.prompts.store",
    "load_builder": "fairlib.core.prompts.store",
    "save_builder": "fairlib.core.prompts.store",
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
    "DateContextMixin",
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
    "PromptBuilder",
    "extract_prompts",
    "apply_prompts",
    "load_builder",
    "save_builder",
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
        DateContextMixin,
        Example,
        FormatInstruction,
        PromptItem,
        RoleDefinition,
        ToolCatalogEntry,
        ToolInstruction,
        WorkerInstruction,
    )
    from fairlib.core.prompts.schema_render import (
        render_schema_example,
        render_schema_fields,
        render_schema_hint,
    )
    from fairlib.core.prompts.store import (
        apply_prompts,
        extract_prompts,
        load_builder,
        save_builder,
    )
