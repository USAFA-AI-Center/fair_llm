# <NOT_REVIEWED>
"""Every place an adopter hands fairlib a model takes a ChatModel, and refuses anything else there.

A refusal comes at the line that passes the model: the rows run with no event
loop and read nothing the seam would go on to read. The one async seam of the
kind is run_load, and TraceRecorder.arun reads the agent's model, so those two
are driven through the first step of their coroutine, which needs no loop.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.budget import CostBudget
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import StreamSource
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.message import Message
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.trace import TraceRecorder
from fairlib.evaluation.composition import grid_builder
from fairlib.evaluation.load import LoadProfile, run_load
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.grading_tool import (
    GradeCodeFromRubricTool,
    GradeEssayFromRubricTool,
)
from fairlib.modules.agent.factory import (
    AgentFactory,
    load_agent,
    load_multi_agent,
    save_agent_config,
    save_multi_agent_config,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.compactors import SummarizingCompactor
from fairlib.modules.memory.summarization import SummarizingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter


def _model() -> ChatModel:
    return ChatModel(ScriptedAdapter(["a reply"] * 4))


def _agent(llm: ChatModel) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    return SimpleAgent(llm, ReActPlanner(llm, registry), WorkingMemory())


def _worker_tools() -> list:
    return [WorkerAgentTool(_agent(_model()), name="Worker", description="Works.")]


def _planner_for(value: object) -> ReActPlanner:
    """The planner a SimpleAgent row passes, on value when value is a model it can hold."""
    return ReActPlanner(value if type(value) is ChatModel else _model())


def _saved_agent(tmp_path: Path) -> str:
    path = tmp_path / "agent.yaml"
    save_agent_config(_agent(_model()), str(path))
    return str(path)


def _saved_team(tmp_path: Path) -> str:
    path = tmp_path / "team.yaml"
    save_multi_agent_config(build_worker_manager(_model(), _worker_tools()), str(path))
    return str(path)


def _set_planner_llm(value: object) -> None:
    ReActPlanner(_model()).llm = value  # type: ignore[assignment]


class _HoldsModel(AbstractAgent):
    """The shortest agent that declares a model, of any kind, to a recorder."""

    def __init__(self, llm: object, events: AgentEventBus) -> None:
        self.llm = llm  # type: ignore[assignment]
        self.events = events

    async def arun(self, user_input: Any, *, resume: bool = False) -> str:
        return "answered"


def _traced(value: object) -> Any:
    bus = AgentEventBus()
    return TraceRecorder(bus).arun(_HoldsModel(value, bus), "ask")


_PROFILE = LoadProfile(concurrency=1, calls_per_client=1, min_calls=1)
_MESSAGES = [Message.user("ask")]


@dataclass(frozen=True)
class _Seam:
    """One place a model is passed.

    owner is what its refusal names. takes_none says None is a model this seam
    allows. passes hands it value; a missing path stands in for a file a load
    would read, since a refusal comes before the file is opened. accepts hands
    it a real model, which reads whatever it needs.
    """

    owner: str
    passes: Callable[[object, Path], Any]
    accepts: Callable[[ChatModel, Path], Any]
    takes_none: bool = False


def _absent(tmp_path: Path) -> str:
    return str(tmp_path / "absent.yaml")


_SEAMS = {
    "SimpleAgent": _Seam(
        "SimpleAgent",
        lambda value, _: SimpleAgent(value, _planner_for(value), WorkingMemory()),  # type: ignore[arg-type]
        lambda llm, _: SimpleAgent(llm, ReActPlanner(llm), WorkingMemory()),
    ),
    "ReActPlanner": _Seam(
        "ReActPlanner",
        lambda value, _: ReActPlanner(value),  # type: ignore[arg-type]
        lambda llm, _: ReActPlanner(llm),
    ),
    "ReActPlanner.llm": _Seam(
        "ReActPlanner.llm",
        lambda value, _: _set_planner_llm(value),
        lambda llm, _: _set_planner_llm(llm),
    ),
    "SummarizingCompactor": _Seam(
        "SummarizingCompactor",
        lambda value, _: SummarizingCompactor(value),  # type: ignore[arg-type]
        lambda llm, _: SummarizingCompactor(llm),
    ),
    # The memory hands its model to the SummarizingCompactor it builds, so the
    # refusal names the compactor.
    "SummarizingMemory": _Seam(
        "SummarizingCompactor",
        lambda value, _: SummarizingMemory(value),  # type: ignore[arg-type]
        lambda llm, _: SummarizingMemory(llm),
    ),
    "GradeEssayFromRubricTool": _Seam(
        "GradeEssayFromRubricTool",
        lambda value, path: GradeEssayFromRubricTool(value, path),  # type: ignore[arg-type]
        lambda llm, path: GradeEssayFromRubricTool(llm, path),
    ),
    "GradeCodeFromRubricTool": _Seam(
        "GradeCodeFromRubricTool",
        lambda value, path: GradeCodeFromRubricTool(value, path),  # type: ignore[arg-type]
        lambda llm, path: GradeCodeFromRubricTool(llm, path),
    ),
    "build_worker_manager": _Seam(
        "build_worker_manager",
        lambda value, _: build_worker_manager(value, _worker_tools()),  # type: ignore[arg-type]
        lambda llm, _: build_worker_manager(llm, _worker_tools()),
    ),
    "run_load": _Seam(
        "run_load",
        lambda value, _: run_load(value, _PROFILE),  # type: ignore[arg-type]
        lambda llm, _: run_load(llm, _PROFILE),
    ),
    "grid_builder": _Seam(
        "grid_builder",
        lambda value, _: grid_builder(value, "json_action"),  # type: ignore[arg-type]
        lambda llm, _: grid_builder(llm, "json_action"),
    ),
    "AgentFactory": _Seam(
        "AgentFactory",
        lambda value, _: AgentFactory(value),  # type: ignore[arg-type]
        lambda llm, _: AgentFactory(llm),
        takes_none=True,
    ),
    "load_agent": _Seam(
        "load_agent",
        lambda value, path: load_agent(_absent(path), value),  # type: ignore[arg-type]
        lambda llm, path: load_agent(_saved_agent(path), llm),
    ),
    "load_multi_agent": _Seam(
        "load_multi_agent",
        lambda value, path: load_multi_agent(_absent(path), value),  # type: ignore[arg-type]
        lambda llm, path: load_multi_agent(_saved_team(path), llm),
    ),
    "TraceRecorder.arun": _Seam(
        "_HoldsModel.llm",
        lambda value, _: _traced(value),
        lambda llm, _: _traced(llm),
        takes_none=True,
    ),
    "WorkerAgentTool": _Seam(
        "_HoldsModel.llm",
        lambda value, _: WorkerAgentTool(
            _HoldsModel(value, AgentEventBus()), name="Worker", description="Works."
        ),
        lambda llm, _: WorkerAgentTool(
            _HoldsModel(llm, AgentEventBus()), name="Worker", description="Works."
        ),
        takes_none=True,
    ),
    "CostBudget.estimate_call_usd": _Seam(
        "CostBudget",
        lambda value, _: CostBudget().estimate_call_usd(value, _MESSAGES),  # type: ignore[arg-type]
        lambda llm, _: CostBudget().estimate_call_usd(llm, _MESSAGES),
    ),
    "CostBudget.gate_before_model": _Seam(
        "CostBudget",
        lambda value, _: CostBudget().gate_before_model(value, _MESSAGES),  # type: ignore[arg-type]
        lambda llm, _: CostBudget().gate_before_model(llm, _MESSAGES),
    ),
    "CostBudget.reserve_before_model": _Seam(
        "CostBudget",
        lambda value, _: CostBudget().reserve_before_model(value, _MESSAGES),  # type: ignore[arg-type]
        lambda llm, _: CostBudget().reserve_before_model(llm, _MESSAGES),
    ),
    "consume_model_stream": _Seam(
        "consume_model_stream",
        lambda value, _: consume_model_stream(
            value,  # type: ignore[arg-type]
            _MESSAGES,
            events=None,
            source=StreamSource.PLANNER,
        ),
        lambda llm, _: consume_model_stream(
            llm, _MESSAGES, events=None, source=StreamSource.PLANNER
        ),
    ),
}


@pytest.fixture(params=sorted(_SEAMS))
def seam(request: pytest.FixtureRequest) -> _Seam:
    return _SEAMS[request.param]


def _pass(seam: _Seam, value: object, tmp_path: Path) -> None:
    """Hand the seam value, up to where it would first wait on anything."""
    passed = seam.passes(value, tmp_path)
    if inspect.iscoroutine(passed):
        try:
            passed.send(None)
        except StopIteration:
            return
        finally:
            passed.close()


class _ClaimsChatModel:
    """Says it is a ChatModel when asked through its __class__."""

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return ChatModel


def test_every_seam_refuses_a_bare_adapter_and_says_to_wrap_it(
    seam: _Seam, tmp_path: Path
) -> None:
    adapter = FakeAdapter("a reply")
    with pytest.raises(ConfigurationError) as caught:
        _pass(seam, adapter, tmp_path)
    assert f"{seam.owner} takes a ChatModel" in str(caught.value)
    assert "wrap it, as ChatModel(adapter)" in str(caught.value)
    assert adapter.requests == []


def test_every_seam_refuses_an_object_that_is_no_model(
    seam: _Seam, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError) as caught:
        _pass(seam, object(), tmp_path)
    assert f"{seam.owner} takes a ChatModel; got object." in str(caught.value)


def test_every_seam_refuses_none_unless_it_declares_none(
    seam: _Seam, tmp_path: Path
) -> None:
    if seam.takes_none:
        _pass(seam, None, tmp_path)
        return
    with pytest.raises(ConfigurationError) as caught:
        _pass(seam, None, tmp_path)
    assert f"{seam.owner} takes a ChatModel; got NoneType." in str(caught.value)


def test_every_seam_refuses_an_object_whose_class_claims_chat_model(
    seam: _Seam, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError) as caught:
        _pass(seam, _ClaimsChatModel(), tmp_path)
    assert f"{seam.owner} takes a ChatModel" in str(caught.value)


def test_every_seam_accepts_a_chat_model(seam: _Seam, tmp_path: Path) -> None:
    accepted = seam.accepts(_model(), tmp_path)
    if inspect.iscoroutine(accepted):
        asyncio.run(asyncio.wait_for(accepted, 30))
