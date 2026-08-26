"""
Core prompt engineering infrastructure.

The package is split by concern:
- prompt item value types live in fairlib.core.prompts.items
- prompt wire models live in fairlib.core.prompts.models
- prompt builders live in fairlib.core.prompts.builders
- schema-to-text rendering lives in fairlib.core.prompts.schema_render
- conversation history lives in fairlib.core.history
- agent capabilities live in fairlib.core.capabilities

For backwards compatibility, every historical fairlib.core.prompts public
name is lazily re-exported here, so imports such as
"from fairlib.core.prompts import PromptBuilder, History" continue to work.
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
    # Schema-to-text rendering (shared by the catalog and the tool executor)
    "render_schema_fields": "fairlib.core.prompts.schema_render",
    "render_schema_example": "fairlib.core.prompts.schema_render",
    "render_schema_hint": "fairlib.core.prompts.schema_render",
    # Builders
    "PromptBuilder": "fairlib.core.prompts.builders",
    # Wire models
    "PromptContent": "fairlib.core.prompts.models",
    "PromptRendered": "fairlib.core.prompts.models",
    "PromptsSection": "fairlib.core.prompts.models",
    "PromptCapture": "fairlib.core.prompts.models",
    # Compatibility re-exports for relocated concerns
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
    "PromptContent",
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
    from fairlib.core.prompts.models import (
        PromptCapture,
        PromptContent,
        PromptRendered,
        PromptsSection,
    )
    from fairlib.core.prompts.schema_render import (
        render_schema_example,
        render_schema_fields,
        render_schema_hint,
    )
    from fairlib.core.history import History
