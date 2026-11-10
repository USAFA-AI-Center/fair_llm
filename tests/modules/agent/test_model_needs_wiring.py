# <NOT_REVIEWED>
# tests/modules/agent/test_model_needs_wiring.py
"""A planner needing more than its model declares is refused at wiring."""

from typing import Any, Optional

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.types import ModelNeeds
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.core.settable_planner import SettablePlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities

_REFUSED = [
    (ModelNeeds(tool_calling=True), {}, "tool_calling"),
    (ModelNeeds(tool_results=True), {}, "tool_results"),
    (
        ModelNeeds(generation_options=frozenset({"seed", "temperature"})),
        {"generation_options": frozenset({"temperature"})},
        "'seed'",
    ),
]


def _llm(**capabilities: Any) -> ChatModel:
    return ChatModel(FakeAdapter(capabilities=fake_capabilities(**capabilities)))


def _agent(llm: ChatModel, needs: Optional[ModelNeeds] = None) -> SimpleAgent:
    planner = SettablePlanner(llm=llm, model_needs=needs or ModelNeeds())
    return SimpleAgent(llm=llm, planner=planner)


@pytest.mark.parametrize(("needs", "capabilities", "named"), _REFUSED)
def test_construction_refuses_a_need_the_model_lacks(
    needs: ModelNeeds, capabilities: dict, named: str
) -> None:
    with pytest.raises(ConfigurationError) as caught:
        _agent(_llm(**capabilities), needs)
    assert type(caught.value) is ConfigurationError
    assert "SettablePlanner" in str(caught.value)
    assert named in str(caught.value)
    assert "ChatModel" in str(caught.value)


@pytest.mark.parametrize(("needs", "capabilities", "named"), _REFUSED)
def test_the_planner_setter_refuses_it_and_keeps_the_planner(
    needs: ModelNeeds, capabilities: dict, named: str
) -> None:
    llm = _llm(**capabilities)
    agent = _agent(llm)
    kept = agent.planner
    with pytest.raises(ConfigurationError, match=named):
        agent.planner = SettablePlanner(llm=llm, model_needs=needs)
    assert agent.planner is kept


@pytest.mark.parametrize(
    "capabilities",
    [
        {"tool_calling": True, "tool_results": True},
        {"tool_calling": True, "tool_results": None},
    ],
    ids=["declared", "not yet stated"],
)
def test_a_model_that_declares_the_needs_or_has_not_yet_stated_is_accepted(
    capabilities: dict,
) -> None:
    needs = ModelNeeds(
        tool_calling=True,
        tool_results=True,
        generation_options=frozenset({"temperature"}),
    )
    agent = _agent(_llm(**capabilities), needs)
    assert agent.planner.model_needs == needs
