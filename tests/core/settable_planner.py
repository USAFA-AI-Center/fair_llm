# <NOT_REVIEWED>
# tests/core/settable_planner.py
"""A planner of a real AbstractPlanner type whose members a test sets.

fairlib takes a planner by its real type, so a test that scripts a planner's
replies and reads its calls subclasses the contract instead of passing a mock.
"""

from typing import Any, Mapping, Optional, Sequence, Union
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
from fairlib.core.types import ModelNeeds


class SettablePlanner(AbstractPlanner):
    """A planner whose every member is a mock on the instance, for a test to set and read.

    aplan is an AsyncMock and every other method of the contract a MagicMock,
    each an attribute of the instance a test replaces or configures. llm,
    tool_registry and max_actions_per_turn read what a test assigns, None
    until then, and model_needs is a text planner's. Keywords set any member
    at construction.
    """

    def __init__(self, **members: Any) -> None:
        self._llm: Any = None
        self._tool_registry: Any = None
        self._max_actions_per_turn: Any = None
        self.model_needs = ModelNeeds()
        self.aplan = AsyncMock()
        self.render_step = MagicMock()
        self.render_observation = MagicMock()
        self.bind_event_bus = MagicMock()
        self.capture_prompt_configuration = MagicMock()
        self.apply_prompt_configuration = MagicMock()
        self.stream_filter = MagicMock()
        for name, value in members.items():
            setattr(self, name, value)

    @property
    def llm(self) -> Any:
        return self._llm

    @llm.setter
    def llm(self, value: Any) -> None:
        self._llm = value

    @property
    def tool_registry(self) -> Any:
        return self._tool_registry

    @tool_registry.setter
    def tool_registry(self, value: Any) -> None:
        self._tool_registry = value

    @property
    def max_actions_per_turn(self) -> Any:
        return self._max_actions_per_turn

    @max_actions_per_turn.setter
    def max_actions_per_turn(self, value: Any) -> None:
        self._max_actions_per_turn = value

    async def aplan(
        self,
        messages: Sequence[Message],
        request: Optional[Message],
        *,
        step: int,
        generation_options: Mapping[str, Any],
    ) -> Union[ToolCallBatch, FinalAnswer]:
        raise ConfigurationError("SettablePlanner plans through the aplan a test sets.")

    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        raise ConfigurationError(
            "SettablePlanner renders through the member a test sets."
        )

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        raise ConfigurationError(
            "SettablePlanner renders through the member a test sets."
        )
