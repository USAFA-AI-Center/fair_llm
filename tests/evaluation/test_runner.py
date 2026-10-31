# <NOT_REVIEWED>
"""The evaluation runner records every metric from the event it names, on a scripted model."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    InvalidAgentInputError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.evaluation import AbstractEvaluationComposition
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
)
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ReplyFormat, TaskSpec
from fairlib.evaluation.composition import GridComposition, GridRoutes, load_routes
from fairlib.evaluation.conditions import applied, condition_by_name
from fairlib.evaluation.runner import arun_cell, cell_directory
from fairlib.evaluation.tasks import task_by_id
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.dispatching import dispatch_one
from tests.evaluation.conftest import (
    ScriptedChatModel,
    _call,
    _deadline,
    _DeclaringScriptedModel,
    _final,
)


class CalculatorComposition(AbstractEvaluationComposition):
    """Builds a key-value ReActPlanner agent over the calculator, on its own bus."""

    def __init__(self, llm: AbstractChatModel) -> None:
        self.llm = llm

    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())
        return SimpleAgent(
            llm=self.llm,
            planner=ReActPlanner(
                self.llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
            ),
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
            max_steps=6,
        )


def _run(llm, tasks, out: Path, **kwargs):
    return asyncio.run(
        arun_cell(
            CalculatorComposition(llm), tasks, out_dir=out, label="scripted", **kwargs
        )
    )


def _lines(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_a_cell_reads_every_count_from_its_event(tmp_path: Path) -> None:
    llm = ScriptedChatModel(["no labels at all", _call("100 - 3 * 17"), _final("49")])
    cell = _run(llm, [task_by_id("T01")], tmp_path)

    directory = cell_directory(tmp_path, "scripted")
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
    assert [call["request"]["payload"]["rendered"] for call in calls] == [
        "PROMPT 0",
        "PROMPT 1",
        "PROMPT 2",
    ]
    for call in calls:
        assert call["request"]["event_type"] == "ModelRequestEvent"
        assert call["request"]["payload"]["roles"][0] == "system"
        invocation = call["invocation"]
        assert invocation["event_type"] == "ModelInvocationEvent"
        assert invocation["payload"]["request_digest"] == call["request_digest"]
        assert invocation["payload"]["outcome"] == "completed"
    failed = [
        e["payload"]
        for e in calls[0]["events"]
        if e["event_type"] == "PlannerParseErrorEvent"
    ]
    assert failed and failed[0]["raw_output"] == "no labels at all"
    assert any(e["event_type"] == "ToolCallPostEvent" for e in calls[1]["events"])
    sequences = [
        record["sequence"]
        for call in calls
        for record in (call["request"], call["invocation"], *call["events"])
    ]
    assert sorted(sequences) == list(range(len(sequences)))
    assert (row["label"], row["condition"], row["repetition"]) == ("scripted", None, 1)
    assert "route" not in row and "planner" not in row
    cell_file = json.loads((directory / "cell.json").read_text())
    assert cell_file == {
        "condition": None,
        "label": "scripted",
        "repetition": 1,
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
    (row,) = _lines(cell_directory(tmp_path, "scripted") / "tasks.jsonl")
    assert row["gap"] is True


_KIND = DegradedResponse.Kind
_GAP_BY_KIND = {
    _KIND.RATE_LIMIT: True,
    _KIND.TIMEOUT: True,
    _KIND.CONNECTION: True,
    _KIND.SERVER_ERROR: True,
    _KIND.QUOTA: True,
    _KIND.AUTH: True,
    _KIND.CIRCUIT_OPEN: True,
    _KIND.BAD_REQUEST: False,
    _KIND.CONTEXT_LENGTH: False,
    _KIND.MALFORMED_RESPONSE: False,
    _KIND.NOT_FOUND: False,
    _KIND.RESOURCE_EXHAUSTED: False,
    _KIND.UNKNOWN: False,
}


def test_every_degraded_kind_is_ruled_gap_or_miss() -> None:
    assert set(_GAP_BY_KIND) == set(DegradedResponse.Kind)


@pytest.mark.parametrize("kind", list(_GAP_BY_KIND), ids=lambda k: k.value)
def test_only_an_operational_failure_is_a_gap(
    kind: DegradedResponse.Kind, tmp_path: Path, monkeypatch
) -> None:
    _record_sleeps(monkeypatch)
    failure = DegradedResponse.for_kind(kind, "failed", provider="fake")
    llm = ScriptedChatModel([failure, failure])
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.success is False
    assert result.degraded >= 1
    assert result.gap is _GAP_BY_KIND[kind]
    assert llm.calls == (2 if _GAP_BY_KIND[kind] else 1)
    (row,) = _lines(cell_directory(tmp_path, "scripted") / "tasks.jsonl")
    assert row["gap"] is _GAP_BY_KIND[kind]


def test_an_adopters_overlay_is_live_during_the_build_and_restored_after(
    tmp_path: Path, restore_settings_singleton
) -> None:
    import fairlib.core.config as config_mod
    from fairlib.core.config import settings_overlay

    seen = []

    class Probe(CalculatorComposition):
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            seen.append(config_mod.settings.llm.timeout)
            return super().build_agent(task, workspace)

    with settings_overlay({"llm.timeout": 77}):
        asyncio.run(
            arun_cell(
                Probe(ScriptedChatModel([_final("49")])),
                [task_by_id("T01")],
                out_dir=tmp_path,
                label="variant",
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


def test_routes_are_built_from_a_settings_document(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    grid = GridRoutes(load_routes(routes))
    assert grid.route_names == ("fake-route",)
    first = grid.route("fake-route")
    assert grid.route("fake-route") is first
    assert fake_provider.built == [first]
    with pytest.raises(ConfigurationError, match="missing"):
        grid.route("missing")


def test_the_composition_builds_each_task_with_only_its_tools_rooted(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    llm = GridRoutes(load_routes(routes)).route("fake-route")
    root = tmp_path / "root"
    root.mkdir()
    agent = GridComposition(llm, "json_action").build_agent(task_by_id("T09"), root)
    registry = agent.tool_executor.tool_registry
    assert sorted(registry.get_all_tools()) == ["read_file", "safe_calculator"]
    assert registry.get_all_tools()["read_file"].root == root.resolve()
    with pytest.raises(ConfigurationError, match="planner"):
        GridComposition(llm, "nope")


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
    llm = GridRoutes(load_routes(routes)).route("fake-route")
    root = tmp_path / "root"
    root.mkdir()
    agent = GridComposition(llm, "json_action").build_agent(task_by_id("T09"), root)
    observation = asyncio.run(
        dispatch_one(agent.tool_executor, "safe_calculator", {"expression": "2 + 3"})
    )
    assert "5" in str(observation)
    assert "not granted" not in str(observation)


def test_each_call_holds_the_step_event_of_its_own_step(tmp_path: Path) -> None:
    llm = ScriptedChatModel([_call("100 - 3 * 17"), _final("49")])
    _run(llm, [task_by_id("T01")], tmp_path)
    calls = _lines(cell_directory(tmp_path, "scripted") / "calls.jsonl")
    steps = [
        [
            e["payload"]["step"]
            for e in call["events"]
            if e["event_type"] == "AgentStepEvent"
        ]
        for call in calls
    ]
    assert steps == [[0], [1]]


def test_a_schema_refused_input_counts_as_refused_not_as_a_tool_error(
    tmp_path: Path,
) -> None:
    refused = (
        "Thought: compute\nAction:\ntool_name: safe_calculator\n"
        'tool_input: {"formula": "1 + 1"}'
    )
    llm = ScriptedChatModel([refused, _final("48")])
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.refused_inputs == 1
    assert result.tool_errors == 0


def _rate_limited(retry_after: float) -> DegradedResponse:
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.RATE_LIMIT,
        "slow down",
        provider="fake",
        retry_after=retry_after,
    )


def _record_sleeps(monkeypatch) -> List[float]:
    from fairlib.evaluation import runner as runner_mod

    slept: List[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(runner_mod.asyncio, "sleep", fake_sleep)
    return slept


def test_a_provider_failure_then_success_keeps_both_attempts(
    tmp_path: Path, monkeypatch
) -> None:
    slept = _record_sleeps(monkeypatch)
    llm = ScriptedChatModel([_rate_limited(2.5), _final("49")])
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.success is True
    assert result.gap is False
    assert slept == [2.5]
    directory = cell_directory(tmp_path, "scripted")
    (row,) = _lines(directory / "tasks.jsonl")
    assert row["attempts"] == 2
    assert row["first_attempt_error_type"] == "DegradedResponse"
    attempts = [call["attempt"] for call in _lines(directory / "calls.jsonl")]
    assert attempts == [1, 2]


def test_a_provider_wait_is_capped(tmp_path: Path, monkeypatch) -> None:
    from fairlib.evaluation.runner import MAX_RERUN_WAIT_SECONDS

    slept = _record_sleeps(monkeypatch)
    llm = ScriptedChatModel([_rate_limited(10_000.0), _final("49")])
    _run(llm, [task_by_id("T01")], tmp_path)
    assert slept == [MAX_RERUN_WAIT_SECONDS]


def test_task_delay_paces_between_tasks_only(tmp_path: Path, monkeypatch) -> None:
    slept = _record_sleeps(monkeypatch)
    llm = ScriptedChatModel([_final("49")])
    _run(llm, [task_by_id("T01"), task_by_id("T02")], tmp_path, task_delay_seconds=1.5)
    assert slept == [1.5]


class _SilentScriptedModel(ScriptedChatModel):
    def _emit_request(self, messages, roles, rendered=None) -> None:
        return None


def test_a_model_that_publishes_no_request_event_gets_one_record_per_call(
    tmp_path: Path,
) -> None:
    llm = _SilentScriptedModel([_call("100 - 3 * 17"), _final("49")])
    _run(llm, [task_by_id("T01")], tmp_path)
    calls = _lines(cell_directory(tmp_path, "scripted") / "calls.jsonl")
    assert len(calls) == 2
    assert all(call["request"] is None and call["invocation"] for call in calls)


def test_a_checker_that_raises_is_a_miss_with_the_error_recorded(
    tmp_path: Path,
) -> None:
    def broken(answer: str, root: Path) -> bool:
        raise OSError("the agent removed the file")

    task = TaskSpec(
        task_id="T01", prompt="anything", check=broken, tools=("safe_calculator",)
    )
    (result,) = _run(ScriptedChatModel([_final("49")]), [task], tmp_path).tasks
    assert result.success is False
    assert result.error_type == "OSError"


def test_a_composition_error_aborts_the_cell(tmp_path: Path) -> None:
    class Broken(CalculatorComposition):
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            raise ConfigurationError("the composition is wrong")

    with pytest.raises(ConfigurationError, match="composition is wrong"):
        _run_with(
            Broken(ScriptedChatModel([_final("49")])), [task_by_id("T01")], tmp_path
        )


class _SlowScriptedModel(ScriptedChatModel):
    async def ainvoke(self, messages, **kwargs):
        await asyncio.sleep(5)
        return await super().ainvoke(messages, **kwargs)


def test_a_task_past_its_deadline_is_a_timed_out_miss(tmp_path: Path) -> None:
    (result,) = _run(
        _SlowScriptedModel([_final("49")]),
        [task_by_id("T01")],
        tmp_path,
        task_timeout_seconds=0.2,
    ).tasks
    assert result.success is False
    assert result.error_type == "TimeoutError"
    assert result.gap is False


_NOT_PLAIN = ["../escape", "a/b", "", ".hidden", "evil\n", "x\r", "a|b", "T1."]


@pytest.mark.parametrize("name", _NOT_PLAIN)
def test_a_cell_path_component_must_be_a_plain_name(tmp_path: Path, name) -> None:
    with pytest.raises(ConfigurationError, match="label must be a plain name"):
        cell_directory(tmp_path, name)
    with pytest.raises(ConfigurationError, match="condition must be a plain name"):
        cell_directory(tmp_path, "scripted", condition=name)


def test_a_cell_path_component_that_is_not_text_is_refused_typed(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigurationError, match="label must be a plain name"):
        cell_directory(tmp_path, 7)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "name", ["SUMMARY.md", "DIFF.md", "plan_C0_hf.json", "summary.md", "Plan_C0.JSON"]
)
def test_a_label_or_condition_named_like_a_report_file_is_refused(
    tmp_path: Path, name: str
) -> None:
    with pytest.raises(ConfigurationError, match="report"):
        cell_directory(tmp_path, name)
    with pytest.raises(ConfigurationError, match="report"):
        cell_directory(tmp_path, "scripted", condition=name)


def test_a_cell_directory_nests_its_condition_and_repetition(tmp_path: Path) -> None:
    assert cell_directory(tmp_path, "calc") == tmp_path / "calc" / "rep1"
    assert (
        cell_directory(tmp_path, "calc", condition="C2", repetition=3)
        == tmp_path / "C2" / "calc" / "rep3"
    )


def test_a_route_alias_that_is_not_a_plain_name_is_refused(tmp_path: Path) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES.replace("fake-route", "../escape"))
    with pytest.raises(ConfigurationError, match="plain name"):
        GridRoutes(load_routes(routes))


def test_the_planner_table_is_read_only() -> None:
    from fairlib.evaluation.composition import PLANNERS

    with pytest.raises(TypeError):
        PLANNERS["extra"] = object()  # type: ignore[index]


def _grid_agent(tmp_path: Path, planner_name: str) -> BaseAgent:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    llm = GridRoutes(load_routes(routes)).route("fake-route")
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    return GridComposition(llm, planner_name).build_agent(task_by_id("T01"), root)


@pytest.mark.parametrize(
    "label, reply_format, count",
    [
        ("key_value", ReplyFormat.KEY_VALUE, 1),
        ("json_action", ReplyFormat.JSON_ACTION, 1),
        ("json_action_batch", ReplyFormat.JSON_ACTION, 16),
    ],
)
def test_each_planner_label_builds_its_configuration(
    tmp_path: Path, fake_provider, label, reply_format, count
) -> None:
    from fairlib.evaluation.composition import PLANNERS

    assert list(PLANNERS) == ["key_value", "json_action", "json_action_batch"]
    planner = _grid_agent(tmp_path, label).planner
    assert type(planner) is ReActPlanner
    assert planner.reply_format is reply_format
    assert planner.max_actions_per_turn == count


def test_the_batch_label_reads_the_count_when_the_agent_is_built(
    tmp_path: Path, fake_provider
) -> None:
    from fairlib.core.config import settings_overlay

    with settings_overlay({"tool_dispatch.max_actions_per_turn": 5}):
        planner = _grid_agent(tmp_path, "json_action_batch").planner
    assert planner.max_actions_per_turn == 5


@pytest.mark.parametrize("label", ["simple_react", "react", "multi_action"])
def test_a_removed_planner_label_is_refused(
    tmp_path: Path, fake_provider, label
) -> None:
    with pytest.raises(ConfigurationError, match=f"Unknown planner '{label}'"):
        _grid_agent(tmp_path, label)


@pytest.mark.parametrize(
    "section",
    [
        "tool_dispatch:\n  max_parallel_tools: 2\n",
        "security:\n  allowed_egress: []\n",
        "logging:\n  safe_logs: true\n",
    ],
)
def test_a_routes_document_with_a_section_the_grid_never_reads_is_refused(
    tmp_path: Path, section: str
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES + section)
    with pytest.raises(ConfigurationError, match="FAIR_LLM_SETTINGS"):
        GridRoutes(load_routes(routes))


def test_a_routes_document_may_set_the_llm_section(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES + "llm:\n  timeout: 45\n")
    assert GridRoutes(load_routes(routes)).route_names == ("fake-route",)


class _LyingError(Exception):
    """An error whose __class__ claims DegradedResponse; its real type is not."""

    @property  # type: ignore[misc]
    def __class__(self):  # type: ignore[override]
        return DegradedResponse


def test_an_error_that_claims_to_be_a_degraded_response_is_a_miss(
    tmp_path: Path,
) -> None:
    llm = ScriptedChatModel([_LyingError("pretend")])
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.success is False
    assert result.gap is False
    assert result.attempts == 1
    assert llm.calls == 1


def test_a_timed_out_task_keeps_the_calls_recorded_before_its_deadline(
    tmp_path: Path,
) -> None:
    class _SlowSecondCall(ScriptedChatModel):
        async def ainvoke(self, messages, **kwargs):
            if self.calls >= 1:
                await asyncio.sleep(5)
            return await super().ainvoke(messages, **kwargs)

    (result,) = _run(
        _SlowSecondCall([_call("100 - 3 * 17"), _final("49")]),
        [task_by_id("T01")],
        tmp_path,
        task_timeout_seconds=0.5,
    ).tasks
    assert result.error_type == "TimeoutError"
    assert result.model_calls == 1
    calls = _lines(cell_directory(tmp_path, "scripted") / "calls.jsonl")
    assert calls[0]["invocation"]["payload"]["outcome"] == "completed"
    assert any(e["event_type"] == "ToolCallPostEvent" for e in calls[0]["events"])


def test_a_degraded_call_is_recorded_on_its_call_with_its_retry_after(
    tmp_path: Path, monkeypatch
) -> None:
    _record_sleeps(monkeypatch)
    llm = ScriptedChatModel([_rate_limited(2.5), _final("49")])
    _run(llm, [task_by_id("T01")], tmp_path)
    calls = _lines(cell_directory(tmp_path, "scripted") / "calls.jsonl")
    first = [call for call in calls if call["attempt"] == 1]
    degraded = [
        e["payload"]
        for call in first
        for e in call["events"]
        if e["event_type"] == "DegradedResponseEvent"
    ]
    assert degraded and degraded[0]["retry_after"] == 2.5
    assert degraded[0]["kind"] == "rate_limit"


def test_the_package_advertises_the_grid_and_load_entry_points() -> None:
    import fairlib.evaluation as evaluation

    assert sorted(evaluation.__all__) == sorted(
        [
            "arun_cell",
            "CellResult",
            "TaskResult",
            "TASKS",
            "select_tasks",
            "task_by_id",
            "CONDITIONS",
            "Condition",
            "condition_by_name",
            "write_report",
            "LoadProfile",
            "LoadReport",
            "run_load",
        ]
    )


def test_an_interrupted_rerun_into_the_same_cell_loads_as_incomplete(
    tmp_path: Path,
) -> None:
    from fairlib.evaluation.report import load_cells

    _run(
        ScriptedChatModel([_call("100 - 17 * 3"), _final("49")]),
        [task_by_id("T01")],
        tmp_path,
    )

    class _Interrupted(ScriptedChatModel):
        async def ainvoke(self, messages, **kwargs):
            if self.calls >= 2:
                raise KeyboardInterrupt
            return await super().ainvoke(messages, **kwargs)

    llm = _Interrupted([_call("100 - 17 * 3"), _final("49")])
    with pytest.raises(KeyboardInterrupt):
        _run(llm, [task_by_id("T01"), task_by_id("T02")], tmp_path)
    (cell,) = load_cells(tmp_path)
    assert cell.incomplete


def _json_call(tool_name: str, tool_input: object) -> str:
    return json.dumps(
        {"thought": "t", "action": {"tool_name": tool_name, "tool_input": tool_input}}
    )


def test_a_route_that_does_not_declare_response_schema_carries_no_schema(
    tmp_path: Path,
) -> None:
    llm = ScriptedChatModel([_call("2 + 3"), _final("5")])
    with applied(condition_by_name("C3")):
        asyncio.run(
            arun_cell(
                CalculatorComposition(llm),
                [task_by_id("T01")],
                out_dir=tmp_path,
                label="scripted",
                condition="C3",
            )
        )
    directory = cell_directory(tmp_path, "scripted", condition="C3")
    (row,) = _lines(directory / "tasks.jsonl")
    assert row["schema_calls"] == 0
    assert row["declined_calls"] == 0


def test_a_declaring_route_counts_the_calls_that_carried_the_schema(
    tmp_path: Path,
) -> None:
    llm = _DeclaringScriptedModel(
        [
            _json_call("safe_calculator", {"expression": "100 - 3 * 17"}),
            _json_call("final_answer", {"text": "49"}),
        ]
    )
    with applied(condition_by_name("C3")):
        cell = asyncio.run(
            arun_cell(
                CalculatorComposition(llm),
                [task_by_id("T01")],
                out_dir=tmp_path,
                label="scripted",
                condition="C3",
            )
        )
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["success"] is True
    assert row["schema_calls"] == row["model_calls"] == 2


def test_a_tool_input_copying_its_example_placeholder_is_counted(
    tmp_path: Path,
) -> None:
    from fairlib.core.prompts.schema_render import render_schema_example

    # The placeholder is the one the catalog's Example call writes.
    shown = json.loads(render_schema_example(SafeCalculatorTool.input_schema))
    placeholder = shown["expression"]
    llm = ScriptedChatModel([_call(placeholder), _call("2 + 3"), _final("5")])
    cell = _run(llm, [task_by_id("T01")], tmp_path)
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["tool_calls"] == 2
    assert row["placeholder_inputs"] == 1


def test_a_cut_final_answer_and_a_declined_call_are_counted(tmp_path: Path) -> None:
    from fairlib.core.events import (
        ConstrainedDecodingDeclinedEvent,
        TruncatedFinalAnswerEvent,
    )
    from fairlib.evaluation.runner import COUNTED_EVENTS

    class _CutAnswer(ScriptedChatModel):
        async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
            reply = await super().ainvoke(messages, **kwargs)
            return dataclasses.replace(
                reply,
                usage=Usage(
                    prompt_tokens=10, completion_tokens=3, done_reason=DoneReason.LENGTH
                ),
            )

    assert TruncatedFinalAnswerEvent in COUNTED_EVENTS
    assert ConstrainedDecodingDeclinedEvent in COUNTED_EVENTS
    cell = _run(_CutAnswer([_final("4")]), [task_by_id("T01")], tmp_path)
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["truncated_final_answers"] == 1

    declining = _DeclaringScriptedModel([_call("2 + 3"), _final("5")])
    declining.response_schema_refusal = lambda schema: "no recursion"  # type: ignore[method-assign]
    other = tmp_path / "declined"
    cell = _run(declining, [task_by_id("T01")], other)
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["declined_calls"] == row["model_calls"] == 2
    assert row["schema_calls"] == 0


def test_placeholder_copies_that_cannot_be_judged_are_recorded_as_none() -> None:
    from fairlib.evaluation import runner

    class _NoExecutor:
        tool_executor = object()

    assert runner._tool_fields(_NoExecutor()) is None
    result = runner._task_result(
        task_by_id("T01"), [], "49", None, True, 0.1, tool_fields=None
    )
    assert result.placeholder_inputs is None
    judged = runner._task_result(
        task_by_id("T01"), [], "49", None, True, 0.1, tool_fields={}
    )
    assert judged.placeholder_inputs == 0


def test_a_tool_whose_schema_cannot_be_read_leaves_the_copies_unjudged(
    monkeypatch,
) -> None:
    from fairlib.evaluation import runner

    def unreadable(schema: Any) -> Any:
        raise ConfigurationError("no JSON Schema")

    monkeypatch.setattr(runner, "input_json_schema", unreadable)
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())

    class _Agent:
        tool_executor = ToolExecutor(registry)

    assert runner._tool_fields(_Agent()) is None


def test_the_report_shows_an_unjudged_placeholder_total_as_unknown() -> None:
    from fairlib.evaluation import report

    rows = [{"placeholder_inputs": 1}, {"placeholder_inputs": None}]
    assert report._optional_total(rows, "placeholder_inputs") is None
    assert report._optional_total(rows[:1], "placeholder_inputs") == 1


def test_the_strict_condition_reaches_the_planner_of_a_real_cell(
    tmp_path: Path,
) -> None:
    bare = "Thought: t\nAction:\ntool_name: safe_calculator\ntool_input: 2 + 3"
    script = [bare, _call("2 + 3"), _final("5")]

    def run(condition: str) -> dict:
        with applied(condition_by_name(condition)):
            cell = asyncio.run(
                arun_cell(
                    CalculatorComposition(ScriptedChatModel(list(script))),
                    [task_by_id("T01")],
                    out_dir=tmp_path,
                    label="scripted",
                    condition=condition,
                )
            )
        (row,) = _lines(cell.directory / "tasks.jsonl")
        assert row["condition"] == condition
        return row

    strict = run("C2")
    assert strict["parse_failures"] == 1
    assert strict["first_attempt_parse_failures"] == 1


class _RecordingComposition(CalculatorComposition):
    """Records, for every agent it builds, the files its workspace starts with."""

    def __init__(self) -> None:
        super().__init__(ScriptedChatModel([_final("49")]))
        self.seen: List[List[str]] = []

    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        self.seen.append(
            sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob("*"))
        )
        return super().build_agent(task, workspace)


def _calc_task(task_id: str = "T01", **fields: Any) -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        prompt="anything",
        check=lambda answer, root: True,
        tools=("safe_calculator",),
        **fields,
    )


def _run_with(composition, tasks, out: Path, **kwargs):
    return asyncio.run(
        arun_cell(composition, tasks, out_dir=out, label="scripted", **kwargs)
    )


def _fixture_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "fixtures"
    (tree / "notes").mkdir(parents=True)
    (tree / "notes" / "a.txt").write_text("alpha\n")
    return tree


def test_a_task_without_fixtures_starts_in_an_empty_workspace(tmp_path: Path) -> None:
    composition = _RecordingComposition()
    _run_with(composition, [_calc_task()], tmp_path)
    assert composition.seen == [[]]


def test_each_run_gets_a_fresh_copy_of_its_fixtures(tmp_path: Path) -> None:
    tree = _fixture_tree(tmp_path)

    def writes_into_the_workspace(answer: str, root: Path) -> bool:
        (root / "notes" / "a.txt").write_text("changed by the first run\n")
        (root / "leak.txt").write_text("leak\n")
        return True

    first = TaskSpec(
        task_id="T01",
        prompt="anything",
        check=writes_into_the_workspace,
        tools=("safe_calculator",),
        fixtures=tree,
    )
    composition = _RecordingComposition()
    _run_with(composition, [first, _calc_task("T02", fixtures=tree)], tmp_path / "out")
    assert composition.seen == [["notes", "notes/a.txt"], ["notes", "notes/a.txt"]]
    assert sorted(p.name for p in tree.rglob("*")) == ["a.txt", "notes"]
    assert (tree / "notes" / "a.txt").read_text() == "alpha\n"


@pytest.mark.parametrize("link", ["file", "directory", "dangling"])
def test_a_fixture_tree_holding_a_link_is_refused_before_any_agent_is_built(
    tmp_path: Path, link: str
) -> None:
    tree = _fixture_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside the tree\n")
    if link == "file":
        (tree / "notes" / "secret.txt").symlink_to(outside / "secret.txt")
    elif link == "directory":
        (tree / "elsewhere").symlink_to(outside, target_is_directory=True)
    else:
        (tree / "gone").symlink_to(tmp_path / "missing")
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="link"):
        _run_with(composition, [_calc_task(fixtures=tree)], tmp_path / "out")
    assert composition.seen == []
    assert not (tmp_path / "out").exists()


def test_a_fixture_tree_holding_a_pipe_is_refused_with_a_typed_error(
    tmp_path: Path,
) -> None:
    tree = _fixture_tree(tmp_path)
    pipe = tree / "notes" / "pipe"
    os.mkfifo(pipe)
    composition = _RecordingComposition()
    try:
        with pytest.raises(ConfigurationError, match="special file at 'notes/pipe'"):
            _run_with(composition, [_calc_task(fixtures=tree)], tmp_path / "out")
    finally:
        # A pipe left behind blocks whatever later reads the temp tree.
        pipe.unlink()
    assert composition.seen == []


def test_a_fixture_tree_holding_a_socket_is_refused(tmp_path: Path) -> None:
    import socket
    import tempfile

    composition = _RecordingComposition()
    # A short directory: a socket path is limited to about a hundred bytes.
    with tempfile.TemporaryDirectory() as short:
        tree = _fixture_tree(Path(short))
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(tree / "notes" / "sock"))
            with pytest.raises(
                ConfigurationError, match="special file at 'notes/sock'"
            ):
                _run_with(composition, [_calc_task(fixtures=tree)], tmp_path / "out")
        finally:
            listener.close()
    assert composition.seen == []


@pytest.mark.parametrize("kind", ["file", "missing"])
def test_a_fixtures_path_that_is_not_a_directory_is_refused(
    tmp_path: Path, kind: str
) -> None:
    fixtures = tmp_path / "fixtures"
    if kind == "file":
        fixtures.write_text("not a tree\n")
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="fixtures"):
        _run_with(composition, [_calc_task(fixtures=fixtures)], tmp_path / "out")
    assert composition.seen == []


def test_every_tasks_fixtures_are_checked_before_any_evidence_is_touched(
    tmp_path: Path,
) -> None:
    _run_with(_RecordingComposition(), [_calc_task()], tmp_path)
    directory = cell_directory(tmp_path, "scripted")
    before = {
        name: (directory / name).read_bytes()
        for name in ("calls.jsonl", "tasks.jsonl", "cell.json")
    }
    tree = _fixture_tree(tmp_path / "bad")
    (tree / "link").symlink_to(tree / "notes")
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="link"):
        _run_with(
            composition, [_calc_task(), _calc_task("T02", fixtures=tree)], tmp_path
        )
    assert composition.seen == []
    assert {name: (directory / name).read_bytes() for name in before} == before


def _evidence(directory: Path) -> dict:
    return {
        name: (directory / name).read_bytes()
        for name in ("calls.jsonl", "tasks.jsonl", "cell.json")
    }


skip_as_root = pytest.mark.skipif(
    os.geteuid() == 0, reason="root reads a file whatever its mode"
)


@skip_as_root
def test_an_unreadable_fixture_file_is_refused_before_any_evidence_is_touched(
    tmp_path: Path,
) -> None:
    _run_with(_RecordingComposition(), [_calc_task()], tmp_path)
    directory = cell_directory(tmp_path, "scripted")
    before = _evidence(directory)
    tree = _fixture_tree(tmp_path / "bad")
    secret = tree / "notes" / "secret.txt"
    secret.write_text("unreadable\n")
    secret.chmod(0)
    composition = _RecordingComposition()
    try:
        with pytest.raises(
            ConfigurationError, match="cannot be read at 'notes/secret.txt'"
        ):
            _run_with(composition, [_calc_task(fixtures=tree)], tmp_path)
    finally:
        secret.chmod(0o644)
    assert composition.seen == []
    assert _evidence(directory) == before


@skip_as_root
def test_an_unreadable_fixture_directory_is_refused(tmp_path: Path) -> None:
    tree = _fixture_tree(tmp_path)
    locked = tree / "locked"
    locked.mkdir()
    locked.chmod(0)
    composition = _RecordingComposition()
    try:
        with pytest.raises(ConfigurationError, match="cannot be read"):
            _run_with(composition, [_calc_task(fixtures=tree)], tmp_path / "out")
    finally:
        locked.chmod(0o755)
    assert composition.seen == []


@pytest.mark.parametrize("inside", ["root", "below"])
def test_an_output_directory_inside_a_fixture_tree_is_refused(
    tmp_path: Path, inside: str
) -> None:
    tree = _fixture_tree(tmp_path)
    out = tree if inside == "root" else tree / "notes" / "out"
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="evidence"):
        _run_with(composition, [_calc_task(fixtures=tree)], out)
    assert composition.seen == []
    assert sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*")) == [
        "notes",
        "notes/a.txt",
    ]


def test_a_linked_fixtures_root_is_resolved_and_copied(tmp_path: Path) -> None:
    tree = _fixture_tree(tmp_path)
    link = tmp_path / "linked"
    link.symlink_to(tree, target_is_directory=True)
    composition = _RecordingComposition()
    cell = _run_with(composition, [_calc_task(fixtures=link)], tmp_path / "out")
    assert composition.seen == [["notes", "notes/a.txt"]]
    assert cell.successes == 1


def test_a_fixture_copy_that_fails_raises_a_typed_error(
    tmp_path: Path, monkeypatch
) -> None:
    from fairlib.evaluation import runner

    def fails(*args: Any, **kwargs: Any) -> None:
        raise PermissionError("denied mid-copy")

    monkeypatch.setattr(runner.shutil, "copytree", fails)
    tree = _fixture_tree(tmp_path)
    with pytest.raises(ConfigurationError, match="cannot be copied: PermissionError"):
        _run_with(
            _RecordingComposition(), [_calc_task(fixtures=tree)], tmp_path / "out"
        )


def test_a_fixtures_root_that_is_a_link_loop_is_refused(tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="do not resolve"):
        _run_with(composition, [_calc_task(fixtures=loop)], tmp_path / "out")
    assert composition.seen == []


def test_a_link_planted_after_the_first_check_is_refused_by_the_next_run(
    tmp_path: Path,
) -> None:
    tree = _fixture_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside the tree\n")

    def plants_a_link(answer: str, root: Path) -> bool:
        (tree / "planted").symlink_to(outside, target_is_directory=True)
        return True

    first = TaskSpec(
        task_id="T01",
        prompt="anything",
        check=plants_a_link,
        tools=("safe_calculator",),
        fixtures=tree,
    )
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="link at 'planted'"):
        _run_with(
            composition, [first, _calc_task("T02", fixtures=tree)], tmp_path / "out"
        )
    assert composition.seen == [["notes", "notes/a.txt"]]


def test_a_fixture_tree_shared_by_tasks_is_walked_once_up_front(
    tmp_path: Path, monkeypatch
) -> None:
    from fairlib.evaluation import runner

    tree = _fixture_tree(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(tree, target_is_directory=True)
    walked: List[Path] = []
    check = runner._check_fixture_tree

    def counting(task: TaskSpec, root: Path) -> None:
        walked.append(root)
        check(task, root)

    monkeypatch.setattr(runner, "_check_fixture_tree", counting)
    tasks = [
        _calc_task("T01", fixtures=tree),
        _calc_task("T02", fixtures=alias),
        _calc_task("T03", fixtures=tree),
    ]
    _run_with(_RecordingComposition(), tasks, tmp_path / "out")
    # One walk before the evidence is touched, then one per run's workspace.
    assert walked == [tree.resolve()] * 4


class _NoExecutorAgent(BaseAgent):
    """An agent with no tool executor: its placeholder copies cannot be judged."""

    def __init__(self, bus: Optional[AgentEventBus] = None) -> None:
        self.events = bus if bus is not None else AgentEventBus()

    async def arun(self, user_input, **kwargs) -> str:
        return "49"


class _NoExecutorComposition(AbstractEvaluationComposition):
    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        return _NoExecutorAgent()


def test_an_agent_without_a_tool_executor_reports_unjudged_placeholders(
    tmp_path: Path,
) -> None:
    from fairlib.evaluation.report import load_cells, render_summary

    cell = _run_with(_NoExecutorComposition(), [task_by_id("T01")], tmp_path)
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["placeholder_inputs"] is None
    lines = [
        line
        for line in render_summary(load_cells(tmp_path)).splitlines()
        if line.startswith("|")
    ]
    header = [part.strip() for part in lines[0].strip("|").split("|")]
    values = [part.strip() for part in lines[2].strip("|").split("|")]
    assert values[header.index("placeholder_inputs")] == "-"
    assert values[header.index("success")] == "1/1"


def _change_is_correct(answer: str, workspace: Path) -> bool:
    return "49" in answer


class _AnswerAgents(AbstractEvaluationComposition):
    """An adopter's composition: a plain BaseAgent with no tool executor."""

    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        return _NoExecutorAgent()


def test_an_adopter_evaluates_its_own_agent_on_its_own_tasks(
    tmp_path: Path, restore_settings_singleton
) -> None:
    from fairlib.core.config import settings_overlay
    from fairlib.evaluation.report import write_report

    tasks = [TaskSpec(task_id="change", prompt="How much?", check=_change_is_correct)]
    cell = asyncio.run(
        arun_cell(_AnswerAgents(), tasks, out_dir=tmp_path, label="calculator")
    )
    with settings_overlay({"planner.constrained_decoding": False}):
        asyncio.run(
            arun_cell(_AnswerAgents(), tasks, out_dir=tmp_path, label="text-path")
        )
    assert cell.directory == tmp_path / "calculator" / "rep1"
    assert (cell.successes, len(cell.tasks)) == (1, 1)
    (summary,) = write_report(tmp_path)
    rows = [line for line in summary.read_text().splitlines() if line.startswith("| ")]
    header = [part.strip() for part in rows[0].strip("|").split("|")]
    by_label = {
        values[0]: dict(zip(header, values))
        for values in (
            [part.strip() for part in line.strip("|").split("|")] for line in rows[1:]
        )
    }
    assert sorted(by_label) == ["calculator", "text-path"]
    for values in by_label.values():
        assert values["condition"] == "-"
        assert values["success"] == "1/1"
        assert values["placeholder_inputs"] == "-"


class _TrackingBus(AgentEventBus):
    """A bus that remembers which of its subscriptions are still live."""

    def __init__(self) -> None:
        super().__init__()
        self.live: set = set()

    def subscribe(self, event_type, callback):  # type: ignore[override]
        handle = super().subscribe(event_type, callback)
        self.live.add(handle)
        return handle

    def unsubscribe(self, handle) -> None:
        super().unsubscribe(handle)
        self.live.discard(handle)


def test_a_bus_shared_by_every_agent_is_counted_once_per_task_and_left_clean(
    tmp_path: Path,
) -> None:
    shared = _TrackingBus()

    class SharedBus(CalculatorComposition):
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            registry = ToolRegistry()
            registry.register_tool(SafeCalculatorTool())
            return SimpleAgent(
                llm=self.llm,
                planner=ReActPlanner(
                    self.llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
                ),
                tool_executor=ToolExecutor(registry),
                memory=WorkingMemory(),
                max_steps=6,
                events=shared,
            )

    llm = ScriptedChatModel([_final("49")])
    cell = _run_with(SharedBus(llm), [_calc_task("T01"), _calc_task("T02")], tmp_path)
    assert [task.model_calls for task in cell.tasks] == [1, 1]
    assert [task.steps for task in cell.tasks] == [1, 1]
    assert shared.live == set()


def test_a_composition_that_returns_no_base_agent_is_refused(tmp_path: Path) -> None:
    class NotAnAgent(AbstractEvaluationComposition):
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            return object()  # type: ignore[return-value]

    with pytest.raises(ConfigurationError, match="BaseAgent; got object"):
        _run_with(NotAnAgent(), [_calc_task()], tmp_path)


class _Pool(AbstractEvaluationComposition):
    """Hands out agents from a fixed rotation, which the runner must refuse."""

    def __init__(self, size: int) -> None:
        self.agents = [_NoExecutorAgent() for _ in range(size)]
        self.calls = 0

    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        agent = self.agents[self.calls % len(self.agents)]
        self.calls += 1
        return agent


@pytest.mark.parametrize("size", [1, 2], ids=["same-agent", "alternating-pool"])
def test_an_agent_returned_before_in_the_cell_is_refused(
    tmp_path: Path, size: int
) -> None:
    pool = _Pool(size)
    tasks = [_calc_task(f"T{n}") for n in range(1, size + 2)]
    with pytest.raises(ConfigurationError, match="returned before"):
        _run_with(pool, tasks, tmp_path)
    assert pool.calls == size + 1


def test_the_gap_rerun_refuses_the_agent_of_the_first_attempt(
    tmp_path: Path, monkeypatch
) -> None:
    _record_sleeps(monkeypatch)
    down = DegradedResponse.classify(ConnectionError("down"), provider="fake")
    llm = ScriptedChatModel([down])
    first: List[BaseAgent] = []

    class SameAgentTwice(CalculatorComposition):
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            if not first:
                first.append(super().build_agent(task, workspace))
            return first[0]

    with pytest.raises(ConfigurationError, match="returned before"):
        _run_with(SameAgentTwice(llm), [task_by_id("T01")], tmp_path)
    assert llm.calls == 1


def test_an_agent_without_an_event_bus_is_refused(tmp_path: Path) -> None:
    class Busless(BaseAgent):
        async def arun(self, user_input, **kwargs) -> str:
            return "49"

    class BuildsBusless(AbstractEvaluationComposition):
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            return Busless()

    with pytest.raises(ConfigurationError, match="no event bus"):
        _run_with(BuildsBusless(), [_calc_task()], tmp_path)


class _TraceAgent(_NoExecutorAgent):
    """Its traced run returns, or raises after leaving, what the test gives it."""

    def __init__(
        self,
        *,
        returns: object = None,
        raises: Optional[Exception] = None,
        leaves: object = None,
    ) -> None:
        super().__init__()
        self._returns = returns
        self._raises = raises
        self.last_trace = leaves  # type: ignore[assignment]  # the wrong type is the point

    async def arun_with_trace(self, user_input, **kwargs) -> Any:
        if self._raises is not None:
            raise self._raises
        return self._returns


class _FirstTaskAgent(AbstractEvaluationComposition):
    """Builds the given agent for T01 and a plain working agent for the rest."""

    def __init__(self, first: BaseAgent) -> None:
        self._first = first

    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        return self._first if task.task_id == "T01" else _NoExecutorAgent()


_TWO_TASKS = [_calc_task("T01"), _calc_task("T02")]


def test_a_run_that_returns_no_trace_is_that_tasks_failure(tmp_path: Path) -> None:
    # It reads like a trace up to its events, which the runner reads last.
    agent = _TraceAgent(returns=SimpleNamespace(output="49"))

    cell = _run_with(_FirstTaskAgent(agent), _TWO_TASKS, tmp_path)

    first, second = _lines(cell.directory / "tasks.jsonl")
    assert first["success"] is False
    assert first["answer"] is None
    assert first["error_type"] == "ConfigurationError"
    assert "_TraceAgent" in first["error_text"]
    assert "SimpleNamespace" in first["error_text"]
    assert "AgentRunTrace" in first["error_text"]
    assert second["success"] is True
    assert second["error_type"] is None


def test_a_failed_run_that_leaves_no_trace_is_that_tasks_failure(
    tmp_path: Path,
) -> None:
    agent = _TraceAgent(raises=InvalidAgentInputError("boom"), leaves={"events": []})

    cell = _run_with(_FirstTaskAgent(agent), _TWO_TASKS, tmp_path)

    first, second = _lines(cell.directory / "tasks.jsonl")
    assert first["success"] is False
    assert first["error_type"] == "ConfigurationError"
    assert "dict" in first["error_text"]
    assert "AgentRunTrace" in first["error_text"]
    # The run's own failure stays on the row beside the refusal.
    assert "InvalidAgentInputError" in first["error_text"]
    assert "boom" in first["error_text"]
    assert second["success"] is True


def test_a_failed_run_with_no_stored_trace_records_its_own_failure(
    tmp_path: Path,
) -> None:
    agent = _TraceAgent(raises=InvalidAgentInputError("boom"))

    cell = _run_with(_FirstTaskAgent(agent), [_calc_task("T01")], tmp_path)

    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["error_type"] == "InvalidAgentInputError"
    assert row["error_text"] == "boom"


def test_a_composition_that_does_not_implement_the_interface_is_refused(
    tmp_path: Path,
) -> None:
    class DuckTyped:
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            return _NoExecutorAgent()

    with pytest.raises(ConfigurationError, match="AbstractEvaluationComposition"):
        _run_with(DuckTyped(), [_calc_task()], tmp_path)
    assert not (tmp_path / "scripted").exists()


def _non_plain_task() -> TaskSpec:
    task = _calc_task()
    # A frozen record changed behind its back: the runner checks again.
    object.__setattr__(task, "task_id", "../escape")
    return task


@pytest.mark.parametrize(
    "tasks, kwargs, message",
    [
        ([], {}, "no tasks"),
        ("T01", {}, "sequence of TaskSpec"),
        ([object()], {}, "item 0 is object"),
        ([_calc_task("T01"), _calc_task("T01")], {}, "T01 twice"),
        ([_non_plain_task()], {}, "task_id must be a plain name"),
        ([_calc_task()], {"label": "a|b"}, "label must be a plain name"),
        ([_calc_task()], {"label": "SUMMARY.md"}, "report"),
        ([_calc_task()], {"condition": "../C0"}, "condition must be a plain name"),
        ([_calc_task()], {"repetition": 0}, "repetition"),
        ([_calc_task()], {"repetition": True}, "repetition"),
        ([_calc_task()], {"repetition": "1"}, "repetition"),
        *(
            ([_calc_task()], {name: value}, name)
            for name in ("task_delay_seconds", "task_timeout_seconds")
            for value in (-1, float("nan"), float("inf"), True, "1")
        ),
    ],
    ids=[
        "empty",
        "a-str",
        "not-a-task",
        "duplicate-id",
        "non-plain-id",
        "non-plain-label",
        "report-file-label",
        "non-plain-condition",
        "repetition-0",
        "repetition-bool",
        "repetition-str",
        *(
            f"{name}-{shown}"
            for name in ("delay", "timeout")
            for shown in ("negative", "nan", "inf", "bool", "str")
        ),
    ],
)
def test_a_refused_cell_leaves_the_earlier_evidence_untouched(
    tmp_path: Path, tasks, kwargs, message
) -> None:
    _run_with(_RecordingComposition(), [_calc_task()], tmp_path)
    directory = cell_directory(tmp_path, "scripted")
    before = _evidence(directory)
    composition = _RecordingComposition()
    call = {"label": "scripted", **kwargs}
    with pytest.raises(ConfigurationError, match=message):
        asyncio.run(arun_cell(composition, tasks, out_dir=tmp_path, **call))
    assert composition.seen == []
    assert _evidence(directory) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scripted"]


class _BrokenUnsubscribeBus(AgentEventBus):
    """A bus whose unsubscribe raises for the runner's own subscriptions."""

    def __init__(self, broken: int) -> None:
        super().__init__()
        self.broken = broken
        self.handles: List[object] = []

    def subscribe(self, event_type, callback):  # type: ignore[override]
        handle = super().subscribe(event_type, callback)
        self.handles.append(handle)
        return handle

    def unsubscribe(self, handle) -> None:
        super().unsubscribe(handle)
        if handle in self.handles[: self.broken]:
            raise RuntimeError("the plugin bus broke")


def test_an_unsubscribe_that_raises_is_logged_and_never_masks_the_run(
    tmp_path: Path, caplog
) -> None:
    import logging

    from fairlib.evaluation.runner import COUNTED_EVENTS

    class FailingRun(BaseAgent):
        def __init__(self) -> None:
            self.events = _BrokenUnsubscribeBus(len(COUNTED_EVENTS))

        async def arun(self, user_input, **kwargs) -> str:
            raise ConfigurationError("the run failed")

    class BuildsFailingRun(AbstractEvaluationComposition):
        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            return FailingRun()

    caplog.set_level(logging.WARNING, logger="fairlib.evaluation.runner")
    cell = _run_with(BuildsFailingRun(), [_calc_task()], tmp_path)
    (result,) = cell.tasks
    assert result.error_type == "ConfigurationError"
    assert result.error_text == "the run failed"
    unsubscribed = [
        record.getMessage()
        for record in caplog.records
        if "unsubscribe" in record.getMessage()
    ]
    assert len(unsubscribed) == len(COUNTED_EVENTS)
    assert "RuntimeError: the plugin bus broke" in unsubscribed[0]


def test_an_output_directory_that_is_a_link_loop_is_refused_typed(
    tmp_path: Path,
) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="does not resolve"):
        _run_with(composition, [_calc_task()], loop)
    assert composition.seen == []


def test_an_out_dir_that_is_not_a_path_is_refused_typed(tmp_path: Path) -> None:
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="out_dir must be a str or"):
        asyncio.run(
            arun_cell(composition, [_calc_task()], out_dir=7, label="scripted")  # type: ignore[arg-type]
        )
    assert composition.seen == []


class _RaisesOnBuild(AbstractEvaluationComposition):
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        raise self.error


def test_a_raw_build_failure_is_wrapped_as_a_configuration_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ConfigurationError,
        match="_RaisesOnBuild.build_agent raised ValueError: no such model",
    ) as caught:
        _run_with(_RaisesOnBuild(ValueError("no such model")), [_calc_task()], tmp_path)
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize(
    "error",
    [
        ImportError("the extra is missing"),
        DegradedResponse.classify(ConnectionError("down"), provider="fake"),
    ],
    ids=["import-error", "fairlib-error"],
)
def test_a_typed_build_failure_propagates_as_it_is(
    tmp_path: Path, error: BaseException
) -> None:
    with pytest.raises(type(error)) as caught:
        _run_with(_RaisesOnBuild(error), [_calc_task()], tmp_path)
    assert caught.value is error


class _AlwaysEqualAgent(_NoExecutorAgent):
    """An agent equal to every object and unhashable: only identity tells two apart."""

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        return True


def test_an_unhashable_agent_equal_to_every_other_runs_its_cell(
    tmp_path: Path,
) -> None:
    class BuildsAlwaysEqual(AbstractEvaluationComposition):
        # Holding every agent keeps the runner's weak record of them alive.
        def __init__(self) -> None:
            self.built: List[BaseAgent] = []

        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            self.built.append(_AlwaysEqualAgent())
            return self.built[-1]

    composition = BuildsAlwaysEqual()
    cell = _run_with(composition, [_calc_task("T1"), _calc_task("T2")], tmp_path)
    assert [task.task_id for task in cell.tasks] == ["T1", "T2"]
    assert len(composition.built) == 2


@pytest.mark.parametrize("name", ["calls.jsonl", "tasks.jsonl", "cell.json"])
def test_an_evidence_file_that_is_a_link_is_refused_and_its_target_untouched(
    tmp_path: Path, name: str
) -> None:
    out = tmp_path / "out"
    _run_with(_RecordingComposition(), [_calc_task()], out)
    directory = cell_directory(out, "scripted")
    victim = tmp_path / "victim.txt"
    victim.write_text("precious\n")
    (directory / name).unlink()
    (directory / name).symlink_to(victim)
    before = {
        other: (directory / other).read_bytes()
        for other in ("calls.jsonl", "tasks.jsonl", "cell.json")
        if other != name
    }
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="not a regular file"):
        _run_with(composition, [_calc_task()], out)
    assert composition.seen == []
    assert victim.read_text() == "precious\n"
    assert {other: (directory / other).read_bytes() for other in before} == before


def test_a_pipe_in_place_of_calls_jsonl_is_refused_without_blocking(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    _run_with(_RecordingComposition(), [_calc_task()], out)
    directory = cell_directory(out, "scripted")
    before = _evidence(directory)
    (directory / "calls.jsonl").unlink()
    os.mkfifo(directory / "calls.jsonl")
    try:
        with _deadline(5), pytest.raises(ConfigurationError, match="not a regular"):
            _run_with(_RecordingComposition(), [_calc_task()], out)
    finally:
        (directory / "calls.jsonl").unlink()
    assert (directory / "tasks.jsonl").read_bytes() == before["tasks.jsonl"]
    assert (directory / "cell.json").read_bytes() == before["cell.json"]


@pytest.mark.parametrize("linked", ["label", "condition", "repetition"])
def test_a_cell_directory_reached_through_a_link_is_refused(
    tmp_path: Path, linked: str
) -> None:
    out, outside = tmp_path / "out", tmp_path / "outside"
    outside.mkdir()
    out.mkdir()
    if linked == "condition":
        (out / "C0").symlink_to(outside, target_is_directory=True)
    elif linked == "label":
        (out / "C0").mkdir()
        (out / "C0" / "scripted").symlink_to(outside, target_is_directory=True)
    else:
        (out / "C0" / "scripted").mkdir(parents=True)
        (out / "C0" / "scripted" / "rep1").symlink_to(outside, target_is_directory=True)
    composition = _RecordingComposition()
    with pytest.raises(ConfigurationError, match="through a link"):
        _run_with(composition, [_calc_task()], out, condition="C0")
    assert composition.seen == []
    assert sorted(p.name for p in outside.rglob("*")) == []


def test_an_out_dir_that_is_itself_a_link_is_followed(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)
    cell = _run_with(_RecordingComposition(), [_calc_task()], tmp_path / "linked")
    assert (real / "scripted" / "rep1" / "cell.json").is_file()
    assert cell.successes == 1


@pytest.mark.parametrize("name", ["calls.jsonl", "tasks.jsonl"])
def test_a_link_raced_in_after_the_check_is_never_written_through(
    tmp_path: Path, monkeypatch, name: str
) -> None:
    from fairlib.evaluation import runner as runner_mod

    out = tmp_path / "out"
    directory = cell_directory(out, "scripted")
    directory.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("precious\n")
    (directory / name).symlink_to(victim)
    # The up-front check is bypassed, as if the link landed just after it.
    monkeypatch.setattr(runner_mod, "_check_evidence_paths", lambda out, d: None)
    with pytest.raises(ConfigurationError, match="became a link or a special file"):
        _run_with(_RecordingComposition(), [_calc_task()], out)
    assert victim.read_text() == "precious\n"


def test_the_adopters_path_imports_from_the_root_alone(
    tmp_path: Path, restore_settings_singleton
) -> None:
    """The README's calculator path runs on names the package root exports."""
    from fairlib import (
        AbstractEvaluationComposition,
        ReActPlanner,
        ReplyFormat,
        SafeCalculatorTool,
        SimpleAgent,
        TaskSpec,
        ToolRegistry,
        WorkingMemory,
        arun_cell,
        settings_overlay,
        write_report,
    )

    def change_is_correct(answer: str, workspace: Path) -> bool:
        return "49" in answer

    class CalculatorAgents(AbstractEvaluationComposition):
        def __init__(self, llm: AbstractChatModel) -> None:
            self.llm = llm

        def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
            registry = ToolRegistry()
            registry.register_tool(SafeCalculatorTool())
            planner = ReActPlanner(
                self.llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
            )
            return SimpleAgent(llm=self.llm, planner=planner, memory=WorkingMemory())

    async def main() -> object:
        tasks = [
            TaskSpec(task_id="change", prompt="How much?", check=change_is_correct)
        ]
        script = [_call("60 - 3 * 3 - 2 * 1"), _final("49")]
        cell = await arun_cell(
            CalculatorAgents(ScriptedChatModel(script)),
            tasks,
            out_dir=tmp_path,
            label="calculator",
        )
        with settings_overlay({"planner.constrained_decoding": False}):
            await arun_cell(
                CalculatorAgents(ScriptedChatModel(script)),
                tasks,
                out_dir=tmp_path,
                label="text-path",
            )
        return cell

    cell = asyncio.run(main())
    assert cell.directory == tmp_path / "calculator" / "rep1"
    (result,) = cell.tasks
    assert (result.success, result.answer, result.tool_calls) == (True, "49", 1)
    (summary,) = write_report(tmp_path)
    labels = [
        line.strip("|").split("|")[0].strip()
        for line in summary.read_text().splitlines()
        if line.startswith("| ")
    ][1:]
    assert sorted(labels) == ["calculator", "text-path"]
