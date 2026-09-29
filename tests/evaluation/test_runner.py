"""The grid runner records every metric from the event it names, on a scripted model."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, List

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.evaluation.composition import GridComposition, load_routes
from fairlib.evaluation.conditions import condition_by_name
from fairlib.evaluation.runner import cell_directory, run_cell
from fairlib.evaluation.tasks import TaskSpec, task_by_id
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


def _call(expression: str) -> str:
    return (
        "Thought: compute it\nAction:\ntool_name: safe_calculator\n"
        f'tool_input: {{"expression": "{expression}"}}'
    )


def _final(text: str) -> str:
    return f"Thought: done\nAction:\ntool_name: final_answer\ntool_input: {text}"


class ScriptedChatModel(AbstractChatModel):
    """Replies from a script, publishing the request and accounting events."""

    def __init__(self, replies: List[object]) -> None:
        self.replies = list(replies)
        self.calls = 0

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            self._emit_request(
                messages,
                tuple(m.role for m in messages),
                rendered=f"PROMPT {self.calls}",
            )
            reply = self.replies[min(self.calls, len(self.replies) - 1)]
            self.calls += 1
            if isinstance(reply, BaseException):
                raise reply
            return call.completed(
                Message(
                    role="assistant",
                    content=str(reply),
                    usage=Usage(
                        prompt_tokens=10,
                        completion_tokens=3,
                        done_reason=DoneReason.STOP,
                    ),
                )
            )

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return asyncio.run(self.ainvoke(messages, **kwargs))

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages, **kwargs)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield await self.ainvoke(messages, **kwargs)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="scripted",
            model_name="scripted",
            provider="fake",
            adapter_kwargs={},
        )


class CalculatorComposition:
    """Builds a SimpleReAct agent over the calculator, publishing on the runner's bus."""

    def build_agent(
        self,
        *,
        llm: AbstractChatModel,
        planner_name: str,
        task: TaskSpec,
        root: Path,
        bus: AgentEventBus,
    ) -> BaseAgent:
        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())
        return SimpleAgent(
            llm=llm,
            planner=SimpleReActPlanner(llm, registry, stream=False),
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
            max_steps=6,
            events=bus,
        )


def _run(llm, tasks, out: Path, **kwargs):
    return asyncio.run(
        run_cell(
            CalculatorComposition(),
            llm,
            route="scripted",
            planner_name="simple_react",
            condition=condition_by_name("C0"),
            tasks=tasks,
            out_dir=out,
            **kwargs,
        )
    )


def _lines(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_a_cell_reads_every_count_from_its_event(tmp_path: Path) -> None:
    llm = ScriptedChatModel(["no labels at all", _call("100 - 3 * 17"), _final("49")])
    cell = _run(llm, [task_by_id("T01")], tmp_path)

    directory = cell_directory(tmp_path, "C0", "scripted", "simple_react", 1)
    assert cell.directory == directory
    (row,) = _lines(directory / "tasks.jsonl")
    assert row["task_id"] == "T01"
    assert row["success"] is True
    assert row["answer"] == "49"
    assert row["model_calls"] == 3
    assert row["parse_failures"] == 1
    assert row["first_attempt_parse_failures"] == 1
    assert row["parse_retries"] == 1
    assert row["tool_calls"] == 1
    assert row["tool_errors"] == 0
    assert row["refused_inputs"] == 0
    assert row["batch_sizes"] == [1]
    assert row["prompt_tokens"] == 30
    assert row["completion_tokens"] == 9
    assert row["gap"] is False
    calls = _lines(directory / "calls.jsonl")
    assert [call["rendered"] for call in calls] == ["PROMPT 0", "PROMPT 1", "PROMPT 2"]
    for call in calls:
        assert call["roles"][0] == "system"
        assert call["invocation"]["request_digest"] == call["request_digest"]
        assert call["invocation"]["outcome"] == "completed"
    failed = [e for e in calls[0]["events"] if e["event"] == "PlannerParseErrorEvent"]
    assert failed and failed[0]["raw_output"] == "no labels at all"
    assert any(e["event"] == "ToolCallPostEvent" for e in calls[1]["events"])
    cell_file = json.loads((directory / "cell.json").read_text())
    assert cell_file == {
        "condition": "C0",
        "planner": "simple_react",
        "repetition": 1,
        "route": "scripted",
        "successes": 1,
        "tasks": 1,
    }


def test_a_failing_tool_counts_as_a_tool_error(tmp_path: Path) -> None:
    llm = ScriptedChatModel([_call("10 / 0"), _call("10 / 2"), _final("5")])
    cell = _run(llm, [task_by_id("T17")], tmp_path)
    (result,) = cell.tasks
    assert result.success
    assert result.tool_calls == 2
    assert result.tool_errors == 1


def test_a_wrong_answer_is_a_miss_not_an_error(tmp_path: Path) -> None:
    llm = ScriptedChatModel([_final("48")])
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.success is False
    assert result.error_type is None


def test_a_provider_failure_is_a_gap_rerun_once(tmp_path: Path) -> None:
    down = DegradedResponse.classify(ConnectionError("down"), provider="fake")
    llm = ScriptedChatModel([down])
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.gap
    assert result.success is False
    assert result.error_type == "DegradedResponse"
    assert llm.calls == 2
    (row,) = _lines(
        cell_directory(tmp_path, "C0", "scripted", "simple_react", 1) / "tasks.jsonl"
    )
    assert row["gap"] is True


def test_the_condition_overlay_is_live_during_the_cell_and_restored(
    tmp_path: Path, restore_settings_singleton, monkeypatch
) -> None:
    import fairlib.core.config as config_mod
    from fairlib.evaluation import conditions as conditions_mod

    seen = []
    probe = conditions_mod.Condition("CX", "probe", {"llm.timeout": 77})
    monkeypatch.setattr(
        conditions_mod, "_BY_NAME", {**conditions_mod._BY_NAME, "CX": probe}
    )

    class Probe(CalculatorComposition):
        def build_agent(self, **kwargs):
            seen.append(config_mod.settings.llm.timeout)
            return super().build_agent(**kwargs)

    asyncio.run(
        run_cell(
            Probe(),
            ScriptedChatModel([_final("49")]),
            route="scripted",
            planner_name="simple_react",
            condition=probe,
            tasks=[task_by_id("T01")],
            out_dir=tmp_path,
        )
    )
    assert seen == [77]
    assert config_mod.settings.llm.timeout != 77


_ROUTES = """
api_keys: {}
default_model: fake-route
models:
  fake-route:
    provider: scripted-fake
    model_name: scripted
"""


@pytest.fixture
def fake_provider(monkeypatch):
    from fairlib.modules.mal import model_manager

    built: List[ScriptedChatModel] = []

    def factory(model_name: str, options=None, timeout=None):
        model = ScriptedChatModel([_final("49")])
        built.append(model)
        return model

    monkeypatch.setitem(model_manager._PROVIDERS, "scripted-fake", factory)
    return built


def test_routes_are_built_from_a_settings_document(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    composition = GridComposition(load_routes(routes))
    assert composition.route_names == ("fake-route",)
    first = composition.route("fake-route")
    assert composition.route("fake-route") is first
    assert fake_provider == [first]
    with pytest.raises(ConfigurationError, match="missing"):
        composition.route("missing")


def test_the_composition_builds_each_task_with_only_its_tools_rooted(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    composition = GridComposition(load_routes(routes))
    llm = composition.route("fake-route")
    root = tmp_path / "root"
    root.mkdir()
    agent = composition.build_agent(
        llm=llm,
        planner_name="react",
        task=task_by_id("T09"),
        root=root,
        bus=AgentEventBus(),
    )
    registry = agent.tool_executor.tool_registry
    assert sorted(registry.get_all_tools()) == ["read_file", "safe_calculator"]
    assert registry.get_all_tools()["read_file"].root == root.resolve()
    with pytest.raises(ConfigurationError, match="planner"):
        composition.build_agent(
            llm=llm,
            planner_name="nope",
            task=task_by_id("T01"),
            root=root,
            bus=AgentEventBus(),
        )


def test_the_packaged_routes_document_names_the_six_routes() -> None:
    routes = load_routes()
    assert list(routes.models) == [
        "hf-qwen25-14b",
        "hf-qwen25-7b",
        "hf-gemma3-12b",
        "ollama-qwen25-14b",
        "ollama-llama31-8b",
        "gemini-flash",
    ]
    for name in ("hf-qwen25-14b", "ollama-llama31-8b"):
        assert routes.models[name].kwargs["capture_rendered_prompt"] is True


def test_a_tool_that_declares_no_capability_is_granted_by_name(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    composition = GridComposition(load_routes(routes))
    root = tmp_path / "root"
    root.mkdir()
    agent = composition.build_agent(
        llm=composition.route("fake-route"),
        planner_name="react",
        task=task_by_id("T09"),
        root=root,
        bus=AgentEventBus(),
    )
    observation = asyncio.run(
        agent.tool_executor.aexecute("safe_calculator", {"expression": "2 + 3"})
    )
    assert "5" in str(observation)
    assert "not granted" not in str(observation)
