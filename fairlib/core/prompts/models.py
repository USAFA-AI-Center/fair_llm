# <REVIEWED_APPROVED>
# fairlib/core/prompts/models.py
"""Typed prompt wire models for agent config export and load."""

from __future__ import annotations

import keyword
from typing import Any, Dict, List, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from fairlib.core.prompts.builders import PromptBuilder
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    entry_name,
    repeated_names,
)


def _validate_mandatory_instructions_list(value: Any) -> Any:
    """Require a list of strings for mandatory_instructions wire fields."""
    if not isinstance(value, list):
        raise PydanticCustomError(
            "mandatory_instructions_type",
            "'mandatory_instructions' must be a JSON array; got {type_name}.",
            {"type_name": type(value).__name__},
        )
    for item in value:
        if not isinstance(item, str):
            raise PydanticCustomError(
                "mandatory_instructions_item",
                "Each 'mandatory_instructions' entry must be a string; got {item}.",
                {"item": repr(item)},
            )
    return value


# The constructor parameters a planner record never names: load passes the
# first two itself, and the document records the per-turn count on its own.
_UNRECORDED_PLANNER_KEYWORDS = ("llm", "tool_registry", "max_actions_per_turn")


def validate_planner_keywords(
    value: Dict[str, Union[StrictBool, StrictInt, StrictStr]],
) -> Dict[str, Union[StrictBool, StrictInt, StrictStr]]:
    """Require each planner keyword to be a parameter name load can pass back."""
    for name in value:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise PydanticCustomError(
                "planner_keyword_name",
                "'planner_keywords' names {name}, which is not a parameter name.",
                {"name": repr(name)},
            )
        if name in _UNRECORDED_PLANNER_KEYWORDS:
            raise PydanticCustomError(
                "planner_keyword_unrecorded",
                "'planner_keywords' names {name}, which load passes on its own; "
                "leave it out.",
                {"name": repr(name)},
            )
    return value


class PromptEntry(BaseModel):
    """One named format instruction or example in prompt content."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    text: str


def _entry_for(item: Union[FormatInstruction, Example]) -> Union[str, PromptEntry]:
    """The wire form of an item: its text, or a named entry when it has a name."""
    name = entry_name(item)
    if name is None:
        return item.text
    return PromptEntry(name=name, text=item.text)


class PromptContent(BaseModel):
    """Loadable prompt builder fields (no hand-written tool catalog).

    A format instruction or example is either a plain string or a named
    entry ({"name": ..., "text": ...}); both load, and a builder entry
    exports in the named form only when it carries a name.
    """

    model_config = ConfigDict(extra="forbid")

    role_definition: Optional[str] = None
    format_instructions: List[Union[str, PromptEntry]] = Field(default_factory=list)
    examples: List[Union[str, PromptEntry]] = Field(default_factory=list)
    temporal_context: Optional[StrictBool] = None
    """The builder's time-line switch; None follows the setting prompts.temporal_context."""

    constrained_decoding: Optional[StrictBool] = None
    """The planner's constrained-decoding switch; None records none.

    A planner's own switch, not the builder's: apply_to leaves it, and the
    planner's apply_prompt_configuration sets it when it is recorded and
    keeps the planner's own keyword when it is None. A planner keyword of
    None follows planner.constrained_decoding.
    """

    @model_validator(mode="after")
    def _reject_repeated_entry_names(self) -> PromptContent:
        """Refuse a name two entries of one section share."""
        for field_name in ("format_instructions", "examples"):
            repeated = repeated_names(
                entry.name
                for entry in getattr(self, field_name)
                if isinstance(entry, PromptEntry)
            )
            if repeated:
                raise PydanticCustomError(
                    "prompt_entry_name_repeated",
                    "'{field}' names more than one entry {names}; an entry "
                    "name must be unique within its section.",
                    {"field": field_name, "names": ", ".join(repeated)},
                )
        return self

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_lists(cls, data: Any) -> Any:
        """Treat null list fields as empty lists for load resilience."""
        if isinstance(data, dict):
            for key in ("format_instructions", "examples"):
                if data.get(key) is None:
                    data = dict(data)
                    data[key] = []
        return data

    @model_validator(mode="before")
    @classmethod
    def _reject_hand_written_tool_instructions(cls, data: Any) -> Any:
        """Forbid content-level tool_instructions; catalogs come from the registry."""
        if isinstance(data, dict) and "tool_instructions" in data:
            raise PydanticCustomError(
                "tool_instructions_forbidden",
                "tool_instructions in prompt content is not supported; "
                "tool descriptions are generated from the tool registry.",
                {},
            )
        return data

    @classmethod
    def from_builder(cls, builder: PromptBuilder) -> PromptContent:
        """Extract loadable content from a PromptBuilder."""
        role_text = None
        if builder.role_definition is not None:
            role_text = builder.role_definition.text or None
        return cls(
            role_definition=role_text,
            format_instructions=[_entry_for(fi) for fi in builder.format_instructions],
            examples=[_entry_for(ex) for ex in builder.examples],
            temporal_context=builder.temporal_context,
        )

    def apply_to(self, builder: PromptBuilder) -> PromptBuilder:
        """Replace builder content from this model."""
        role: Optional[RoleDefinition] = None
        if self.role_definition:
            role = RoleDefinition(self.role_definition)
        builder.role_definition = role
        builder.temporal_context = self.temporal_context
        builder.format_instructions.clear()
        builder.format_instructions.extend(
            FormatInstruction(entry)
            if isinstance(entry, str)
            else FormatInstruction(entry.text, name=entry.name)
            for entry in self.format_instructions
        )
        builder.examples.clear()
        builder.examples.extend(
            Example(entry)
            if isinstance(entry, str)
            else Example(entry.text, name=entry.name)
            for entry in self.examples
        )
        return builder


class PromptRendered(BaseModel):
    """Derived prompt surface for audit and diffing; ignored on load."""

    model_config = ConfigDict(extra="forbid")

    mandatory_instructions: List[str] = Field(default_factory=list)
    tool_instructions: str = ""
    system_prompt: str = ""

    @field_validator("mandatory_instructions", mode="before")
    @classmethod
    def _validate_mandatory_instructions(cls, value: Any) -> Any:
        """Validate rendered mandatory_instructions as a string list."""
        return _validate_mandatory_instructions_list(value)


class PromptsSection(BaseModel):
    """Nested prompts: loadable content plus optional rendered audit block."""

    model_config = ConfigDict(extra="forbid")

    content: PromptContent = Field(default_factory=PromptContent)
    rendered: Optional[PromptRendered] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_prompts_layout(cls, data: Any) -> Any:
        """Accept flat 1.0 prompt dicts or nested content/rendered layout."""
        if isinstance(data, dict):
            if "rendered" in data and "content" not in data:
                raise PydanticCustomError(
                    "prompts_content_required",
                    "'prompts.content' is required when the nested prompts layout is used.",
                    {},
                )
            if "content" not in data and "rendered" not in data:
                return {"content": data}
        return data


class PromptCapture(BaseModel):
    """Structured capture payload from a text planner."""

    model_config = ConfigDict(extra="forbid")

    content: PromptContent
    mandatory_instructions: List[str] = Field(default_factory=list)
    tool_instructions: str = ""
    system_prompt: str = ""
    planner_keywords: Dict[str, Union[StrictBool, StrictInt, StrictStr]] = Field(
        default_factory=dict
    )
    """The constructor keywords, beyond llm, tool_registry and max_actions_per_turn, that rebuild a planner of this configuration; an agent document records them."""

    stream_enabled: Optional[bool] = None
    temporal_context: Optional[bool] = None
    """The time-line switch the planner resolved; None when the planner reports none."""

    temporal_context_time: Optional[str] = None
    """The configured pinned instant in ISO-8601, or None when the clock is read."""

    constrained_decoding: Optional[bool] = None
    """The constrained-decoding switch the planner resolved; None when the planner reports none."""

    @model_validator(mode="before")
    @classmethod
    def _drop_or_refuse_the_retired_sanitizer(cls, data: Any) -> Any:
        """Drop a sanitizer_enabled that turns nothing on (false or None); refuse one that does.

        The degenerate-output recovery the field reported is removed.
        """
        if not isinstance(data, dict) or "sanitizer_enabled" not in data:
            return data
        if (
            data["sanitizer_enabled"] is not None
            and data["sanitizer_enabled"] is not False
        ):
            raise PydanticCustomError(
                "sanitizer_removed",
                "'sanitizer_enabled' turns on the degenerate-output recovery, "
                "which fairlib does not have; leave it out.",
                {},
            )
        return {key: value for key, value in data.items() if key != "sanitizer_enabled"}

    @field_validator("mandatory_instructions", mode="before")
    @classmethod
    def _validate_mandatory_instructions(cls, value: Any) -> Any:
        """Validate capture mandatory_instructions as a string list."""
        return _validate_mandatory_instructions_list(value)

    @field_validator("planner_keywords")
    @classmethod
    def _validate_keywords(
        cls, value: Dict[str, Union[StrictBool, StrictInt, StrictStr]]
    ) -> Dict[str, Union[StrictBool, StrictInt, StrictStr]]:
        """Require keyword names load can pass back."""
        return validate_planner_keywords(value)

    def to_prompts_section(self) -> PromptsSection:
        """Build the wire prompts section from this capture."""
        return PromptsSection(
            content=self.content,
            rendered=PromptRendered(
                mandatory_instructions=self.mandatory_instructions,
                tool_instructions=self.tool_instructions,
                system_prompt=self.system_prompt,
            ),
        )
