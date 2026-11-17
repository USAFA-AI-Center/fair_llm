# tests/evaluation/test_runner.py
"""The evaluation runner records every metric from the event it names, on a scripted model."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Awaitable, List, Optional

import pytest

from fairlib.conformance import AgentBuilderCase, CheckerCase, check_conformance
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    InvalidAgentInputError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.session_records import InputRequest, NeedsInput
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.trace import AgentRunTrace, TraceEventRecord, TraceStepRecord
from fairlib.core.types import CheckContext, CheckResult, TaskSpec
from fairlib.evaluation.composition import GridRoutes, grid_builder, load_routes
from fairlib.evaluation.conditions import applied, condition_by_name
from fairlib.evaluation.runner import CellResult, arun_cell, cell_directory
from fairlib.evaluation.tasks import task_by_id
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
    SimpleCalculatorTool,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.dispatching import dispatch_one
from tests.evaluation.conftest import (
    ScriptedProvider,
    _call,
    _deadline,
    _declaring_scripted_model,
    _final,
    scripted_adapter,
    scripted_chat_model,
)
from tests.fake_adapter import FakeAdapter
from tests.modules.mal.adapter_access import adapter_of


def _calculator_agent(llm: ChatModel) -> AbstractAgent:
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(
            llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
        ),
        tool_executor=ToolExecutor(registry),
        max_steps=6,
    )


class CalculatorBuilder:
    """Builds a key-value ReActPlanner agent over the calculator, on its own bus."""

    def __init__(self, llm: ChatModel) -> None:
        self.llm = llm

    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        return _calculator_agent(self.llm)


def _run(llm, tasks, out: Path, **kwargs):
    return asyncio.run(
        arun_cell(
            CalculatorBuilder(llm), tasks, out_dir=out, label="scripted", **kwargs
        )
    )


def _lines(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_a_cell_reads_every_count_from_its_event(tmp_path: Path) -> None:
    llm = scripted_chat_model(["no labels at all", _call("100 - 3 * 17"), _final("49")])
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
    llm = scripted_chat_model([_call("10 / 0"), _call("10 / 2"), _final("5")])
    cell = _run(llm, [task_by_id("T17")], tmp_path)
    (result,) = cell.tasks
    assert result.success
    assert result.tool_calls == 2
    assert result.tool_errors == 1


def test_a_wrong_answer_is_a_miss_not_an_error(tmp_path: Path) -> None:
    llm = scripted_chat_model([_final("48")])
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.success is False
    assert result.error_type is None


def test_a_provider_failure_is_a_gap_rerun_once(tmp_path: Path) -> None:
    down = DegradedResponse.classify(ConnectionError("down"), provider="fake")
    adapter = scripted_adapter([down])
    llm = ChatModel(adapter, capture_rendered_prompt=True)
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.gap
    assert result.success is False
    assert result.error_type == "DegradedResponse"
    assert len(adapter.requests) == 2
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
    adapter = scripted_adapter([failure, failure])
    llm = ChatModel(adapter, capture_rendered_prompt=True)
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.success is False
    assert result.degraded >= 1
    assert result.gap is _GAP_BY_KIND[kind]
    assert len(adapter.requests) == (2 if _GAP_BY_KIND[kind] else 1)
    (row,) = _lines(cell_directory(tmp_path, "scripted") / "tasks.jsonl")
    assert row["gap"] is _GAP_BY_KIND[kind]


def test_an_adopters_overlay_is_live_during_the_build_and_restored_after(
    tmp_path: Path, restore_settings_singleton
) -> None:
    import fairlib.core.config as config_mod
    from fairlib.core.config import settings_overlay

    seen = []

    class Probe(CalculatorBuilder):
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            seen.append(config_mod.settings.llm.timeout)
            return await super().__call__(task, workspace)

    with settings_overlay({"llm.timeout": 77}):
        asyncio.run(
            arun_cell(
                Probe(scripted_chat_model([_final("49")])),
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
    kwargs:
      capture_rendered_prompt: true
"""


def test_routes_are_built_from_a_settings_document(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    grid = GridRoutes(load_routes(routes), providers={"scripted-fake": fake_provider})
    assert grid.route_names == ("fake-route",)
    first = grid.route("fake-route")
    assert grid.route("fake-route") is first
    assert fake_provider.built == [adapter_of(first)]
    with pytest.raises(ConfigurationError, match="missing"):
        grid.route("missing")


async def _built(building: Awaitable[AbstractAgent]) -> SimpleAgent:
    """The agent a grid builder builds, a SimpleAgent."""
    agent = await building
    assert isinstance(agent, SimpleAgent)
    return agent


def test_the_builder_builds_each_task_with_only_its_tools_rooted(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    llm = GridRoutes(
        load_routes(routes), providers={"scripted-fake": fake_provider}
    ).route("fake-route")
    root = tmp_path / "root"
    root.mkdir()
    agent = asyncio.run(
        _built(grid_builder(llm, "json_action")(task_by_id("T09"), root))
    )
    registry = agent.tool_executor.tool_registry
    assert sorted(registry.get_all_tools()) == ["read_file", "simple_calculator"]
    read_file = registry.get_all_tools()["read_file"]
    assert isinstance(read_file, ReadFileTool) and read_file.root == root.resolve()
    with pytest.raises(ConfigurationError, match="planner"):
        grid_builder(llm, "nope")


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
    llm = GridRoutes(
        load_routes(routes), providers={"scripted-fake": fake_provider}
    ).route("fake-route")
    root = tmp_path / "root"
    root.mkdir()
    agent = asyncio.run(
        _built(grid_builder(llm, "json_action")(task_by_id("T09"), root))
    )
    observation = asyncio.run(
        dispatch_one(agent.tool_executor, "simple_calculator", {"expression": "2 + 3"})
    )
    assert "5" in str(observation)
    assert "not granted" not in str(observation)


class StreamingCalculatorBuilder:
    """Builds the calculator agent with a planner that streams each call."""

    def __init__(self, llm: ChatModel) -> None:
        self.llm = llm

    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        registry = ToolRegistry()
        registry.register_tool(SimpleCalculatorTool())
        return SimpleAgent(
            llm=self.llm,
            planner=ReActPlanner(
                self.llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=True
            ),
            tool_executor=ToolExecutor(registry),
            max_steps=6,
        )


def test_a_streamed_call_is_counted_by_its_record(tmp_path: Path) -> None:
    def usage(prompt: int, completion: int) -> Usage:
        return Usage(prompt_tokens=prompt, completion_tokens=completion)

    adapter = FakeAdapter(
        [
            Message.assistant(_call("100 - 3 * 17"), usage=usage(10, 3)),
            Message.assistant(_final("49"), usage=usage(12, 5)),
        ]
    )
    llm = ChatModel(adapter)
    asyncio.run(
        arun_cell(
            StreamingCalculatorBuilder(llm),
            [task_by_id("T01")],
            out_dir=tmp_path,
            label="streamed",
        )
    )

    assert adapter.streamed == [True, True]
    (row,) = _lines(cell_directory(tmp_path, "streamed") / "tasks.jsonl")
    assert row["success"] is True
    assert row["model_calls"] == 2
    assert row["prompt_tokens"] == 22
    assert row["completion_tokens"] == 8


def test_each_call_holds_the_step_event_of_its_own_step(tmp_path: Path) -> None:
    llm = scripted_chat_model([_call("100 - 3 * 17"), _final("49")])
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
        "Thought: compute\nAction:\ntool_name: simple_calculator\n"
        'tool_input: {"formula": "1 + 1"}'
    )
    llm = scripted_chat_model([refused, _final("48")])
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
    llm = scripted_chat_model([_rate_limited(2.5), _final("49")])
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
    llm = scripted_chat_model([_rate_limited(10_000.0), _final("49")])
    _run(llm, [task_by_id("T01")], tmp_path)
    assert slept == [MAX_RERUN_WAIT_SECONDS]


def test_task_delay_paces_between_tasks_only(tmp_path: Path, monkeypatch) -> None:
    slept = _record_sleeps(monkeypatch)
    llm = scripted_chat_model([_final("49")])
    _run(llm, [task_by_id("T01"), task_by_id("T02")], tmp_path, task_delay_seconds=1.5)
    assert slept == [1.5]


def test_a_call_that_fails_before_its_request_event_gets_one_record(
    tmp_path: Path,
) -> None:
    """A prepare that refuses ends the call with an invocation and no request."""
    adapter = scripted_adapter([_final("49")])

    def refuses(request: object, *, stream: bool) -> object:
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.CONTEXT_LENGTH, "too long", provider="fake"
        )

    adapter.prepare = refuses  # pyright: ignore[reportAttributeAccessIssue]
    _run(ChatModel(adapter), [task_by_id("T01")], tmp_path)
    calls = _lines(cell_directory(tmp_path, "scripted") / "calls.jsonl")
    assert len(calls) == 1
    assert calls[0]["request"] is None and calls[0]["invocation"]


def test_a_checker_that_raises_is_a_miss_with_the_error_recorded(
    tmp_path: Path,
) -> None:
    async def broken(context: CheckContext) -> CheckResult:
        raise OSError("the agent removed the file")

    task = TaskSpec(
        task_id="T01", prompt="anything", check=broken, tools=("simple_calculator",)
    )
    (result,) = _run(scripted_chat_model([_final("49")]), [task], tmp_path).tasks
    assert result.success is False
    assert result.error_type == "OSError"


def test_a_builder_error_aborts_the_cell(tmp_path: Path) -> None:
    class Broken(CalculatorBuilder):
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            raise ConfigurationError("the builder is wrong")

    with pytest.raises(ConfigurationError, match="builder is wrong"):
        _run_with(
            Broken(scripted_chat_model([_final("49")])), [task_by_id("T01")], tmp_path
        )


async def _slow_call(index: int) -> None:
    await asyncio.sleep(5)


def test_a_task_past_its_deadline_is_a_timed_out_miss(tmp_path: Path) -> None:
    (result,) = _run(
        scripted_chat_model([_final("49")], before=_slow_call),
        [task_by_id("T01")],
        tmp_path,
        task_timeout_seconds=0.2,
    ).tasks
    assert result.success is False
    assert result.error_type == "TimeoutError"
    assert result.gap is False


class _HungBuilder(CalculatorBuilder):
    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        await asyncio.sleep(60)
        return await super().__call__(task, workspace)


def test_a_builder_past_the_bound_stops_the_cell_naming_the_bound(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigurationError, match=r"task_timeout_seconds \(0\.1\)"):
        asyncio.run(
            asyncio.wait_for(
                arun_cell(
                    _HungBuilder(scripted_chat_model([_final("49")])),
                    [task_by_id("T01")],
                    out_dir=tmp_path,
                    label="scripted",
                    task_timeout_seconds=0.1,
                ),
                timeout=10,
            )
        )
    assert not (cell_directory(tmp_path, "scripted") / "cell.json").exists()


def test_a_builders_own_timeout_error_is_wrapped_and_does_not_blame_the_bound(
    tmp_path: Path,
) -> None:
    class TimesOutOnItsOwn(CalculatorBuilder):
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            raise TimeoutError("the model server did not answer")

    with pytest.raises(ConfigurationError) as caught:
        _run_with(
            TimesOutOnItsOwn(scripted_chat_model([_final("49")])),
            [task_by_id("T01")],
            tmp_path,
            task_timeout_seconds=30.0,
        )
    assert "TimeoutError: the model server did not answer" in str(caught.value)
    assert "task_timeout_seconds" not in str(caught.value)


def test_a_checker_past_the_bound_is_a_recorded_miss_and_the_cell_goes_on(
    tmp_path: Path,
) -> None:
    entered = []

    async def hangs(context: CheckContext) -> CheckResult:
        entered.append(context.answer)
        await asyncio.sleep(60)
        return CheckResult(passed=True)

    async def passes(context: CheckContext) -> CheckResult:
        return CheckResult(passed=True)

    tasks = [
        TaskSpec(task_id="T01", prompt="anything", check=hangs),
        TaskSpec(task_id="T02", prompt="anything", check=passes),
    ]
    cell = asyncio.run(
        asyncio.wait_for(
            arun_cell(
                CalculatorBuilder(scripted_chat_model([_final("49"), _final("50")])),
                tasks,
                out_dir=tmp_path,
                label="scripted",
                task_timeout_seconds=1.0,
            ),
            timeout=30,
        )
    )
    assert entered == ["49"]
    first, second = cell.tasks
    assert (first.success, first.error_type) == (False, "TimeoutError")
    assert first.answer == "49"
    assert first.gap is False
    assert first.wall_seconds < 1.0
    assert second.success is True


def test_a_checker_stuck_in_a_thread_is_a_miss_and_the_cell_moves_on(
    tmp_path: Path,
) -> None:
    async def blocks_in_a_thread(context: CheckContext) -> CheckResult:
        await asyncio.to_thread(time.sleep, 1.5)
        return CheckResult(passed=True)

    task = TaskSpec(task_id="T01", prompt="anything", check=blocks_in_a_thread)
    (result,) = _run(
        scripted_chat_model([_final("49")]),
        [task],
        tmp_path,
        task_timeout_seconds=1.0,
    ).tasks
    assert (result.success, result.error_type) == (False, "TimeoutError")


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
        cell_directory(tmp_path, 7)  # pyright: ignore[reportArgumentType]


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
        PLANNERS["extra"] = object()  # pyright: ignore[reportIndexIssue]


def _grid_agent(
    tmp_path: Path, provider: ScriptedProvider, planner_name: str
) -> SimpleAgent:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    llm = GridRoutes(load_routes(routes), providers={"scripted-fake": provider}).route(
        "fake-route"
    )
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    return asyncio.run(_built(grid_builder(llm, planner_name)(task_by_id("T01"), root)))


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
    planner = _grid_agent(tmp_path, fake_provider, label).planner
    assert type(planner) is ReActPlanner
    assert planner.reply_format is reply_format
    assert planner.max_actions_per_turn == count


def test_the_batch_label_reads_the_count_when_the_agent_is_built(
    tmp_path: Path, fake_provider
) -> None:
    from fairlib.core.config import settings_overlay

    with settings_overlay({"tool_dispatch.max_actions_per_turn": 5}):
        planner = _grid_agent(tmp_path, fake_provider, "json_action_batch").planner
    assert planner.max_actions_per_turn == 5


@pytest.mark.parametrize("label", ["simple_react", "react", "multi_action"])
def test_a_removed_planner_label_is_refused(
    tmp_path: Path, fake_provider, label
) -> None:
    with pytest.raises(ConfigurationError, match=f"Unknown planner '{label}'"):
        _grid_agent(tmp_path, fake_provider, label)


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
    assert GridRoutes(
        load_routes(routes), providers={"scripted-fake": fake_provider}
    ).route_names == ("fake-route",)


class _LyingError(Exception):
    """An error whose __class__ claims DegradedResponse; its real type is not."""

    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return DegradedResponse


def test_an_error_that_claims_to_be_a_degraded_response_is_a_miss(
    tmp_path: Path,
) -> None:
    adapter = scripted_adapter([_LyingError("pretend")])
    llm = ChatModel(adapter, capture_rendered_prompt=True)
    (result,) = _run(llm, [task_by_id("T01")], tmp_path).tasks
    assert result.success is False
    assert result.gap is False
    assert result.attempts == 1
    assert len(adapter.requests) == 1


def test_a_timed_out_task_keeps_the_calls_recorded_before_its_deadline(
    tmp_path: Path,
) -> None:
    async def slow_second_call(index: int) -> None:
        if index >= 1:
            await asyncio.sleep(5)

    (result,) = _run(
        scripted_chat_model(
            [_call("100 - 3 * 17"), _final("49")], before=slow_second_call
        ),
        [task_by_id("T01")],
        tmp_path,
        task_timeout_seconds=0.5,
    ).tasks
    assert result.error_type == "TimeoutError"
    # The second call opened and never finished, so it counts as a call too.
    assert result.model_calls == 2
    calls = _lines(cell_directory(tmp_path, "scripted") / "calls.jsonl")
    assert calls[1]["invocation"]["payload"]["outcome"] == "failed"
    assert calls[0]["invocation"]["payload"]["outcome"] == "completed"
    assert any(e["event_type"] == "ToolCallPostEvent" for e in calls[0]["events"])


def test_a_degraded_call_is_recorded_on_its_call_with_its_retry_after(
    tmp_path: Path, monkeypatch
) -> None:
    _record_sleeps(monkeypatch)
    llm = scripted_chat_model([_rate_limited(2.5), _final("49")])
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
            "AgentBuilder",
            "CellResult",
            "CheckContext",
            "CheckResult",
            "Checker",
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
        scripted_chat_model([_call("100 - 17 * 3"), _final("49")]),
        [task_by_id("T01")],
        tmp_path,
    )

    async def interrupted(index: int) -> None:
        if index >= 2:
            raise KeyboardInterrupt

    llm = scripted_chat_model([_call("100 - 17 * 3"), _final("49")], before=interrupted)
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
    llm = scripted_chat_model([_call("2 + 3"), _final("5")])
    with applied(condition_by_name("C3")):
        asyncio.run(
            arun_cell(
                CalculatorBuilder(llm),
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
    llm = _declaring_scripted_model(
        [
            _json_call("simple_calculator", {"expression": "100 - 3 * 17"}),
            _json_call("final_answer", {"text": "49"}),
        ]
    )
    with applied(condition_by_name("C3")):
        cell = asyncio.run(
            arun_cell(
                CalculatorBuilder(llm),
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
    shown = json.loads(render_schema_example(SimpleCalculatorTool.input_schema))
    placeholder = shown["expression"]
    llm = scripted_chat_model([_call(placeholder), _call("2 + 3"), _final("5")])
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

    assert TruncatedFinalAnswerEvent in COUNTED_EVENTS
    assert ConstrainedDecodingDeclinedEvent in COUNTED_EVENTS
    cell = _run(
        scripted_chat_model([_final("4")], done_reason=DoneReason.LENGTH),
        [task_by_id("T01")],
        tmp_path,
    )
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["truncated_final_answers"] == 1

    declining = _declaring_scripted_model(
        [_call("2 + 3"), _final("5")], refusal="no recursion"
    )
    other = tmp_path / "declined"
    cell = _run(declining, [task_by_id("T01")], other)
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["declined_calls"] == row["model_calls"] == 2
    assert row["schema_calls"] == 0


def test_placeholder_copies_that_cannot_be_judged_are_recorded_as_none() -> None:
    from fairlib.evaluation import runner

    assert runner._tool_fields(_NoExecutorAgent()) is None
    result = runner._task_result(
        task_by_id("T01"),
        [],
        "49",
        None,
        CheckResult(passed=True),
        0.1,
        tool_fields=None,
    )
    assert result.placeholder_inputs is None
    judged = runner._task_result(
        task_by_id("T01"), [], "49", None, CheckResult(passed=True), 0.1, tool_fields={}
    )
    assert judged.placeholder_inputs == 0


def test_a_step_event_whose_step_is_not_an_int_is_not_counted() -> None:
    from fairlib.core.events import AgentStepEvent
    from fairlib.evaluation import runner

    events = [
        AgentStepEvent(step=step, max_steps=5, history_length=1)  # pyright: ignore[reportArgumentType]
        for step in ("9", True, 2.5, 1)
    ]
    result = runner._task_result(
        task_by_id("T01"), events, "49", None, None, 0.1, tool_fields=None
    )
    assert result.steps == 2


def test_a_tool_whose_schema_cannot_be_read_leaves_the_copies_unjudged(
    monkeypatch,
) -> None:
    from fairlib.evaluation import runner

    def unreadable(schema: Any) -> Any:
        raise ConfigurationError("no JSON Schema")

    monkeypatch.setattr(runner, "input_json_schema", unreadable)
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())

    agent = _NoExecutorAgent()
    agent.tool_executor = ToolExecutor(registry)
    assert runner._tool_fields(agent) is None


def test_the_report_shows_an_unjudged_placeholder_total_as_unknown() -> None:
    from fairlib.evaluation import report

    rows = [{"placeholder_inputs": 1}, {"placeholder_inputs": None}]
    assert report._optional_total(rows, "placeholder_inputs") is None
    assert report._optional_total(rows[:1], "placeholder_inputs") == 1


def test_the_strict_condition_reaches_the_planner_of_a_real_cell(
    tmp_path: Path,
) -> None:
    bare = "Thought: t\nAction:\ntool_name: simple_calculator\ntool_input: 2 + 3"
    script = [bare, _call("2 + 3"), _final("5")]

    def run(condition: str) -> dict:
        with applied(condition_by_name(condition)):
            cell = asyncio.run(
                arun_cell(
                    CalculatorBuilder(scripted_chat_model(list(script))),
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


class _RecordingBuilder(CalculatorBuilder):
    """Records, for every agent it builds, the files its workspace starts with."""

    def __init__(self) -> None:
        super().__init__(scripted_chat_model([_final("49")]))
        self.seen: List[List[str]] = []

    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        self.seen.append(
            sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob("*"))
        )
        return await super().__call__(task, workspace)


async def _passes(context: CheckContext) -> CheckResult:
    return CheckResult(passed=True)


def _calc_task(task_id: str = "T01", **fields: Any) -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        prompt="anything",
        check=_passes,
        tools=("simple_calculator",),
        **fields,
    )


def _run_with(builder, tasks, out: Path, **kwargs):
    return asyncio.run(
        arun_cell(builder, tasks, out_dir=out, label="scripted", **kwargs)
    )


def _fixture_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "fixtures"
    (tree / "notes").mkdir(parents=True)
    (tree / "notes" / "a.txt").write_text("alpha\n")
    return tree


def test_a_task_without_fixtures_starts_in_an_empty_workspace(tmp_path: Path) -> None:
    builder = _RecordingBuilder()
    _run_with(builder, [_calc_task()], tmp_path)
    assert builder.seen == [[]]


def test_each_run_gets_a_fresh_copy_of_its_fixtures(tmp_path: Path) -> None:
    tree = _fixture_tree(tmp_path)

    async def writes_into_the_workspace(context: CheckContext) -> CheckResult:
        root = context.workspace
        (root / "notes" / "a.txt").write_text("changed by the first run\n")
        (root / "leak.txt").write_text("leak\n")
        return CheckResult(passed=True)

    first = TaskSpec(
        task_id="T01",
        prompt="anything",
        check=writes_into_the_workspace,
        tools=("simple_calculator",),
        fixtures=tree,
    )
    builder = _RecordingBuilder()
    _run_with(builder, [first, _calc_task("T02", fixtures=tree)], tmp_path / "out")
    assert builder.seen == [["notes", "notes/a.txt"], ["notes", "notes/a.txt"]]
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
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="link"):
        _run_with(builder, [_calc_task(fixtures=tree)], tmp_path / "out")
    assert builder.seen == []
    assert not (tmp_path / "out").exists()


def test_a_fixture_tree_holding_a_pipe_is_refused_with_a_typed_error(
    tmp_path: Path,
) -> None:
    tree = _fixture_tree(tmp_path)
    pipe = tree / "notes" / "pipe"
    os.mkfifo(pipe)
    builder = _RecordingBuilder()
    try:
        with pytest.raises(ConfigurationError, match="special file at 'notes/pipe'"):
            _run_with(builder, [_calc_task(fixtures=tree)], tmp_path / "out")
    finally:
        # A pipe left behind blocks whatever later reads the temp tree.
        pipe.unlink()
    assert builder.seen == []


def test_a_fixture_tree_holding_a_socket_is_refused(tmp_path: Path) -> None:
    import socket
    import tempfile

    builder = _RecordingBuilder()
    # A short directory: a socket path is limited to about a hundred bytes.
    with tempfile.TemporaryDirectory() as short:
        tree = _fixture_tree(Path(short))
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(tree / "notes" / "sock"))
            with pytest.raises(
                ConfigurationError, match="special file at 'notes/sock'"
            ):
                _run_with(builder, [_calc_task(fixtures=tree)], tmp_path / "out")
        finally:
            listener.close()
    assert builder.seen == []


@pytest.mark.parametrize("kind", ["file", "missing"])
def test_a_fixtures_path_that_is_not_a_directory_is_refused(
    tmp_path: Path, kind: str
) -> None:
    fixtures = tmp_path / "fixtures"
    if kind == "file":
        fixtures.write_text("not a tree\n")
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="fixtures"):
        _run_with(builder, [_calc_task(fixtures=fixtures)], tmp_path / "out")
    assert builder.seen == []


def test_every_tasks_fixtures_are_checked_before_any_evidence_is_touched(
    tmp_path: Path,
) -> None:
    _run_with(_RecordingBuilder(), [_calc_task()], tmp_path)
    directory = cell_directory(tmp_path, "scripted")
    before = {
        name: (directory / name).read_bytes()
        for name in ("calls.jsonl", "tasks.jsonl", "cell.json")
    }
    tree = _fixture_tree(tmp_path / "bad")
    (tree / "link").symlink_to(tree / "notes")
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="link"):
        _run_with(builder, [_calc_task(), _calc_task("T02", fixtures=tree)], tmp_path)
    assert builder.seen == []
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
    _run_with(_RecordingBuilder(), [_calc_task()], tmp_path)
    directory = cell_directory(tmp_path, "scripted")
    before = _evidence(directory)
    tree = _fixture_tree(tmp_path / "bad")
    secret = tree / "notes" / "secret.txt"
    secret.write_text("unreadable\n")
    secret.chmod(0)
    builder = _RecordingBuilder()
    try:
        with pytest.raises(
            ConfigurationError, match="cannot be read at 'notes/secret.txt'"
        ):
            _run_with(builder, [_calc_task(fixtures=tree)], tmp_path)
    finally:
        secret.chmod(0o644)
    assert builder.seen == []
    assert _evidence(directory) == before


@skip_as_root
def test_an_unreadable_fixture_directory_is_refused(tmp_path: Path) -> None:
    tree = _fixture_tree(tmp_path)
    locked = tree / "locked"
    locked.mkdir()
    locked.chmod(0)
    builder = _RecordingBuilder()
    try:
        with pytest.raises(ConfigurationError, match="cannot be read"):
            _run_with(builder, [_calc_task(fixtures=tree)], tmp_path / "out")
    finally:
        locked.chmod(0o755)
    assert builder.seen == []


@pytest.mark.parametrize("inside", ["root", "below"])
def test_an_output_directory_inside_a_fixture_tree_is_refused(
    tmp_path: Path, inside: str
) -> None:
    tree = _fixture_tree(tmp_path)
    out = tree if inside == "root" else tree / "notes" / "out"
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="evidence"):
        _run_with(builder, [_calc_task(fixtures=tree)], out)
    assert builder.seen == []
    assert sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*")) == [
        "notes",
        "notes/a.txt",
    ]


def test_a_linked_fixtures_root_is_resolved_and_copied(tmp_path: Path) -> None:
    tree = _fixture_tree(tmp_path)
    link = tmp_path / "linked"
    link.symlink_to(tree, target_is_directory=True)
    builder = _RecordingBuilder()
    cell = _run_with(builder, [_calc_task(fixtures=link)], tmp_path / "out")
    assert builder.seen == [["notes", "notes/a.txt"]]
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
        _run_with(_RecordingBuilder(), [_calc_task(fixtures=tree)], tmp_path / "out")


def test_a_fixtures_root_that_is_a_link_loop_is_refused(tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="do not resolve"):
        _run_with(builder, [_calc_task(fixtures=loop)], tmp_path / "out")
    assert builder.seen == []


def test_a_link_planted_after_the_first_check_is_refused_by_the_next_run(
    tmp_path: Path,
) -> None:
    tree = _fixture_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside the tree\n")

    async def plants_a_link(context: CheckContext) -> CheckResult:
        (tree / "planted").symlink_to(outside, target_is_directory=True)
        return CheckResult(passed=True)

    first = TaskSpec(
        task_id="T01",
        prompt="anything",
        check=plants_a_link,
        tools=("simple_calculator",),
        fixtures=tree,
    )
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="link at 'planted'"):
        _run_with(builder, [first, _calc_task("T02", fixtures=tree)], tmp_path / "out")
    assert builder.seen == [["notes", "notes/a.txt"]]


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
    _run_with(_RecordingBuilder(), tasks, tmp_path / "out")
    # One walk before the evidence is touched, then one per run's workspace.
    assert walked == [tree.resolve()] * 4


class _NoExecutorAgent(AbstractAgent):
    """An agent with no tool executor: its placeholder copies cannot be judged."""

    def __init__(self, bus: Optional[AgentEventBus] = None) -> None:
        self.events = bus if bus is not None else AgentEventBus()

    async def arun(self, user_input, **kwargs) -> str:
        return "49"


class _NoExecutorBuilder:
    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        return _NoExecutorAgent()


def test_an_agent_without_a_tool_executor_reports_unjudged_placeholders(
    tmp_path: Path,
) -> None:
    from fairlib.evaluation.report import load_cells, render_summary

    cell = _run_with(_NoExecutorBuilder(), [task_by_id("T01")], tmp_path)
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


class _WrongExecutorAgent(_NoExecutorAgent):
    """An agent whose declared tool_executor holds a value of another type."""

    def __init__(self) -> None:
        super().__init__()
        self.tool_executor = object()  # pyright: ignore[reportAttributeAccessIssue]
        self.runs = 0

    async def arun(self, user_input, **kwargs) -> str:
        self.runs += 1
        return "49"


def test_a_tool_executor_of_another_type_is_refused_before_the_run(
    tmp_path: Path,
) -> None:
    built: List[_WrongExecutorAgent] = []

    class _Builder:
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            built.append(_WrongExecutorAgent())
            return built[-1]

    with pytest.raises(
        ConfigurationError,
        match="_WrongExecutorAgent.tool_executor takes a ToolExecutor; got object",
    ):
        _run_with(_Builder(), [task_by_id("T01")], tmp_path)
    assert len(built) == 1 and built[0].runs == 0


async def _change_is_correct(context: CheckContext) -> CheckResult:
    return CheckResult(passed="49" in context.answer)


class _AnswerAgents:
    """An adopter's builder: a plain AbstractAgent with no tool executor."""

    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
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

    def subscribe(self, event_type, callback):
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

    class SharedBus(CalculatorBuilder):
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            registry = ToolRegistry()
            registry.register_tool(SimpleCalculatorTool())
            return SimpleAgent(
                llm=self.llm,
                planner=ReActPlanner(
                    self.llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
                ),
                tool_executor=ToolExecutor(registry),
                max_steps=6,
                events=shared,
            )

    llm = scripted_chat_model([_final("49")])
    cell = _run_with(SharedBus(llm), [_calc_task("T01"), _calc_task("T02")], tmp_path)
    assert [task.model_calls for task in cell.tasks] == [1, 1]
    assert [task.steps for task in cell.tasks] == [1, 1]
    assert shared.live == set()


def test_a_builder_that_returns_no_agent_is_refused(tmp_path: Path) -> None:
    class NotAnAgent:
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            return object()  # pyright: ignore[reportReturnType]

    with pytest.raises(ConfigurationError, match="AbstractAgent; got object"):
        _run_with(NotAnAgent(), [_calc_task()], tmp_path)


class _Pool:
    """Hands out agents from a fixed rotation, which the runner must refuse."""

    def __init__(self, size: int) -> None:
        self.agents = [_NoExecutorAgent() for _ in range(size)]
        self.calls = 0

    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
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
    adapter = scripted_adapter([down])
    llm = ChatModel(adapter, capture_rendered_prompt=True)
    first: List[AbstractAgent] = []

    class SameAgentTwice(CalculatorBuilder):
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            if not first:
                first.append(await super().__call__(task, workspace))
            return first[0]

    with pytest.raises(ConfigurationError, match="returned before"):
        _run_with(SameAgentTwice(llm), [task_by_id("T01")], tmp_path)
    assert len(adapter.requests) == 1


def test_an_agent_without_an_event_bus_is_refused(tmp_path: Path) -> None:
    class Busless(AbstractAgent):
        async def arun(self, user_input, **kwargs) -> str:
            return "49"

    class BuildsBusless:
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            return Busless()

    with pytest.raises(ConfigurationError, match="not an AgentEventBus"):
        _run_with(BuildsBusless(), [_calc_task()], tmp_path)


class _TraceAgent(_NoExecutorAgent):
    """Its run returns or raises what the test gives it."""

    def __init__(
        self,
        *,
        returns: object = None,
        raises: Optional[Exception] = None,
    ) -> None:
        super().__init__()
        self._returns = returns
        self._raises = raises

    async def arun(self, user_input, **kwargs) -> Any:
        if self._raises is not None:
            raise self._raises
        return self._returns


class _FirstTaskAgent:
    """Builds the given agent for T01 and a plain working agent for the rest."""

    def __init__(self, first: AbstractAgent) -> None:
        self._first = first

    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        return self._first if task.task_id == "T01" else _NoExecutorAgent()


_TWO_TASKS = [_calc_task("T01"), _calc_task("T02")]


def test_a_run_that_returns_a_pause_is_that_tasks_failure(tmp_path: Path) -> None:
    pause = NeedsInput((InputRequest(prompt="Which region?"),))
    agent = _TraceAgent(returns=pause)

    cell = _run_with(_FirstTaskAgent(agent), _TWO_TASKS, tmp_path)

    first, second = _lines(cell.directory / "tasks.jsonl")
    assert first["success"] is False
    assert first["answer"] is None
    assert first["error_type"] == "ConfigurationError"
    assert "NeedsInput" in first["error_text"]
    assert second["success"] is True
    assert second["error_type"] is None


def test_a_failed_run_records_its_own_failure(
    tmp_path: Path,
) -> None:
    agent = _TraceAgent(raises=InvalidAgentInputError("boom"))

    cell = _run_with(_FirstTaskAgent(agent), [_calc_task("T01")], tmp_path)

    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["error_type"] == "InvalidAgentInputError"
    assert row["error_text"] == "boom"


def test_an_agent_that_cannot_be_written_on_keeps_its_own_failure(
    tmp_path: Path,
) -> None:
    class _ReadOnlyAgent(_TraceAgent):
        @property
        def last_trace(self) -> None:
            return None

    agent = _ReadOnlyAgent(raises=InvalidAgentInputError("boom"))

    cell = _run_with(_FirstTaskAgent(agent), [_calc_task("T01")], tmp_path)

    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["error_type"] == "InvalidAgentInputError"
    assert row["error_text"] == "boom"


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
    _run_with(_RecordingBuilder(), [_calc_task()], tmp_path)
    directory = cell_directory(tmp_path, "scripted")
    before = _evidence(directory)
    builder = _RecordingBuilder()
    call = {"label": "scripted", **kwargs}
    with pytest.raises(ConfigurationError, match=message):
        asyncio.run(arun_cell(builder, tasks, out_dir=tmp_path, **call))
    assert builder.seen == []
    assert _evidence(directory) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scripted"]


class _BrokenUnsubscribeBus(AgentEventBus):
    """A bus whose unsubscribe raises for the runner's own subscriptions."""

    def __init__(self, broken: int) -> None:
        super().__init__()
        self.broken = broken
        self.handles: List[object] = []

    def subscribe(self, event_type, callback):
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

    class FailingRun(AbstractAgent):
        def __init__(self) -> None:
            self.events = _BrokenUnsubscribeBus(len(COUNTED_EVENTS))

        async def arun(self, user_input, **kwargs) -> str:
            raise ConfigurationError("the run failed")

    class BuildsFailingRun:
        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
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
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="leads into a link loop"):
        _run_with(builder, [_calc_task()], loop)
    assert builder.seen == []


def test_a_link_loop_of_two_links_is_refused_for_that_reason(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.symlink_to(second)
    second.symlink_to(first)
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="leads into a link loop"):
        _run_with(builder, [_calc_task()], first)
    assert builder.seen == []


def test_a_directory_beneath_a_link_loop_is_refused_for_that_reason(
    tmp_path: Path,
) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="leads into a link loop"):
        _run_with(builder, [_calc_task()], loop / "deeper" / "out")
    assert builder.seen == []


def test_an_output_directory_that_does_not_exist_yet_is_written(
    tmp_path: Path,
) -> None:
    out = tmp_path / "not" / "yet" / "there"
    _run_with(_RecordingBuilder(), [_calc_task()], out)
    assert (out / "scripted" / "rep1" / "cell.json").is_file()


def test_an_out_dir_that_is_not_a_path_is_refused_typed(tmp_path: Path) -> None:
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="out_dir must be a str or"):
        asyncio.run(
            arun_cell(builder, [_calc_task()], out_dir=7, label="scripted")  # pyright: ignore[reportArgumentType]
        )
    assert builder.seen == []


class _RaisesOnBuild:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
        raise self.error


def test_a_raw_build_failure_is_wrapped_as_a_configuration_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ConfigurationError,
        match="The agent builder raised ValueError: no such model",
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

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        return True


def test_an_unhashable_agent_equal_to_every_other_runs_its_cell(
    tmp_path: Path,
) -> None:
    class BuildsAlwaysEqual:
        # Holding every agent keeps the runner's weak record of them alive.
        def __init__(self) -> None:
            self.built: List[AbstractAgent] = []

        async def __call__(self, task: TaskSpec, workspace: Path) -> AbstractAgent:
            self.built.append(_AlwaysEqualAgent())
            return self.built[-1]

    builder = BuildsAlwaysEqual()
    cell = _run_with(builder, [_calc_task("T1"), _calc_task("T2")], tmp_path)
    assert [task.task_id for task in cell.tasks] == ["T1", "T2"]
    assert len(builder.built) == 2


@pytest.mark.parametrize("name", ["calls.jsonl", "tasks.jsonl", "cell.json"])
def test_an_evidence_file_that_is_a_link_is_refused_and_its_target_untouched(
    tmp_path: Path, name: str
) -> None:
    out = tmp_path / "out"
    _run_with(_RecordingBuilder(), [_calc_task()], out)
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
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="not a regular file"):
        _run_with(builder, [_calc_task()], out)
    assert builder.seen == []
    assert victim.read_text() == "precious\n"
    assert {other: (directory / other).read_bytes() for other in before} == before


def test_a_pipe_in_place_of_calls_jsonl_is_refused_without_blocking(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    _run_with(_RecordingBuilder(), [_calc_task()], out)
    directory = cell_directory(out, "scripted")
    before = _evidence(directory)
    (directory / "calls.jsonl").unlink()
    os.mkfifo(directory / "calls.jsonl")
    try:
        with _deadline(5), pytest.raises(ConfigurationError, match="not a regular"):
            _run_with(_RecordingBuilder(), [_calc_task()], out)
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
    builder = _RecordingBuilder()
    with pytest.raises(ConfigurationError, match="through a link"):
        _run_with(builder, [_calc_task()], out, condition="C0")
    assert builder.seen == []
    assert sorted(p.name for p in outside.rglob("*")) == []


def test_an_out_dir_that_is_itself_a_link_is_followed(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)
    cell = _run_with(_RecordingBuilder(), [_calc_task()], tmp_path / "linked")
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
        _run_with(_RecordingBuilder(), [_calc_task()], out)
    assert victim.read_text() == "precious\n"


def test_the_adopters_path_imports_from_the_root_alone(
    tmp_path: Path, restore_settings_singleton
) -> None:
    """The README's calculator path runs on names the package root exports."""
    from fairlib import (
        AgentBuilder,
        CheckResult,
        ReActPlanner,
        ReplyFormat,
        SimpleAgent,
        SimpleCalculatorTool,
        TaskSpec,
        ToolRegistry,
        arun_cell,
        settings_overlay,
        write_report,
    )

    async def change_is_correct(context: CheckContext) -> CheckResult:
        return CheckResult(passed="49" in context.answer)

    def calculator_agents(llm: ChatModel) -> AgentBuilder:
        async def build(task: TaskSpec, workspace: Path) -> AbstractAgent:
            registry = ToolRegistry()
            registry.register_tool(SimpleCalculatorTool())
            planner = ReActPlanner(
                llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
            )
            return SimpleAgent(llm=llm, planner=planner)

        return build

    async def main() -> CellResult:
        tasks = [
            TaskSpec(task_id="change", prompt="How much?", check=change_is_correct)
        ]
        script: list[object] = [_call("60 - 3 * 3 - 2 * 1"), _final("49")]
        cell = await arun_cell(
            calculator_agents(scripted_chat_model(script)),
            tasks,
            out_dir=tmp_path,
            label="calculator",
        )
        with settings_overlay({"planner.constrained_decoding": False}):
            await arun_cell(
                calculator_agents(scripted_chat_model(script)),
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


def _rows(cell) -> List[dict]:
    return _lines(cell.directory / "tasks.jsonl")


def test_a_checker_receives_the_answer_the_workspace_and_the_runs_trace(
    tmp_path: Path,
) -> None:
    seen = []

    async def check(context: CheckContext) -> CheckResult:
        seen.append((context, context.workspace.is_dir()))
        return CheckResult(passed=True)

    task = TaskSpec(task_id="T01", prompt="anything", check=check)
    _run(scripted_chat_model([_final("49")]), [task], tmp_path)
    ((context, was_a_directory),) = seen
    assert was_a_directory
    assert context.answer == "49"
    assert context.trace.status == "ok"
    assert context.trace.output == "49"
    assert context.trace.input == "anything"
    assert context.trace.events


def test_a_verdicts_score_and_reason_are_evidence_on_the_row(tmp_path: Path) -> None:
    async def check(context: CheckContext) -> CheckResult:
        return CheckResult(passed=False, score=0.25, reason="one of four")

    task = TaskSpec(task_id="T01", prompt="anything", check=check)
    cell = _run(scripted_chat_model([_final("49")]), [task], tmp_path)
    (result,) = cell.tasks
    assert (result.success, result.score, result.reason) == (
        False,
        0.25,
        "one of four",
    )
    (row,) = _rows(cell)
    assert (row["success"], row["score"], row["reason"]) == (
        False,
        0.25,
        "one of four",
    )
    assert row["error_type"] is None


def test_a_run_with_no_verdict_records_no_score_and_no_reason(tmp_path: Path) -> None:
    async def check(context: CheckContext) -> CheckResult:
        raise ConfigurationError("this checker has broken")

    task = TaskSpec(task_id="T01", prompt="anything", check=check)
    cell = _run(scripted_chat_model([_final("49")]), [task], tmp_path)
    (row,) = _rows(cell)
    assert row["success"] is False
    assert row["score"] is None
    assert row["reason"] == ""
    assert row["error_type"] == "ConfigurationError"


class _ForgedResult(CheckResult):
    """A CheckResult subclass that skips the refusals, so passed holds text."""

    def __post_init__(self) -> None:
        pass


@pytest.mark.parametrize(
    "answer",
    [True, None, "passed", {"passed": True}, _ForgedResult(passed="yes")],  # pyright: ignore[reportArgumentType]
    ids=["bool", "none", "text", "dict", "forged"],
)
def test_a_checker_answering_anything_but_a_check_result_is_refused_typed(
    answer: object, tmp_path: Path
) -> None:
    async def check(context: CheckContext) -> Any:
        return answer

    async def passes(context: CheckContext) -> CheckResult:
        return CheckResult(passed=True)

    tasks = [
        TaskSpec(task_id="T01", prompt="anything", check=check),
        TaskSpec(task_id="T02", prompt="anything", check=passes),
    ]
    cell = _run(scripted_chat_model([_final("49"), _final("50")]), tasks, tmp_path)
    (first, second) = _rows(cell)
    assert first["success"] is False
    assert first["error_type"] == "ConfigurationError"
    assert "CheckResult" in first["error_text"]
    assert second["success"] is True


def test_a_checker_that_is_not_async_is_refused_typed(tmp_path: Path) -> None:
    def check(context: CheckContext) -> CheckResult:
        return CheckResult(passed=True)

    task = TaskSpec(task_id="T01", prompt="anything", check=check)  # pyright: ignore[reportArgumentType]
    cell = _run(scripted_chat_model([_final("49")]), [task], tmp_path)
    (row,) = _rows(cell)
    assert row["success"] is False
    assert row["error_type"] == "ConfigurationError"
    assert "async" in row["error_text"]


@pytest.mark.parametrize(
    "builder",
    ["a function", None, 7],
    ids=["text", "none", "number"],
)
def test_a_builder_that_is_not_callable_is_refused_before_any_evidence(
    builder: object, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError, match="builder"):
        asyncio.run(
            arun_cell(
                builder,  # pyright: ignore[reportArgumentType]
                [task_by_id("T01")],
                out_dir=tmp_path,
                label="refused",
            )
        )
    assert not cell_directory(tmp_path, "refused").exists()


def test_a_builder_that_is_not_async_is_refused_typed(tmp_path: Path) -> None:
    llm = scripted_chat_model([])

    def build(task: TaskSpec, workspace: Path) -> AbstractAgent:
        return _calculator_agent(llm)

    with pytest.raises(ConfigurationError, match="builder"):
        asyncio.run(
            arun_cell(
                build,  # pyright: ignore[reportArgumentType]
                [task_by_id("T01")],
                out_dir=tmp_path,
                label="sync",
            )
        )


def test_a_plain_async_function_is_a_builder(tmp_path: Path) -> None:
    llm = scripted_chat_model([_final("49")])
    seen = []

    async def build(task: TaskSpec, workspace: Path) -> AbstractAgent:
        seen.append((task.task_id, workspace.is_dir()))
        return _calculator_agent(llm)

    cell = asyncio.run(
        arun_cell(build, [task_by_id("T01")], out_dir=tmp_path, label="plain")
    )
    assert seen == [("T01", True)]
    assert cell.successes == 1


def test_the_grid_builder_conforms_and_a_shipped_checker_survives_the_workspace() -> (
    None
):
    """A matrix row: what the grid ships, through the contracts' own suites."""
    llm = scripted_chat_model([_json_call("final_answer", {"text": "49"})])
    builder = asyncio.run(
        check_conformance(
            AgentBuilderCase(
                make=lambda: grid_builder(llm, "json_action"),
                task=task_by_id("T01"),
                failing_arguments=(
                    TaskSpec(
                        task_id="T99",
                        prompt="p",
                        check=task_by_id("T01").check,
                        tools=("no_such_tool",),
                    ),
                    Path("."),
                ),
            )
        )
    )
    assert builder.ok, builder.render()
    checker = asyncio.run(
        check_conformance(
            CheckerCase(
                make=lambda: task_by_id("T15").check,
                answer="hello agent",
                checked_path="out/hello.txt",
                checked_text="hello agent",
                never_fails=True,
            )
        )
    )
    assert checker.ok, checker.render()


def test_the_evaluation_runner_reads_a_trace_through_its_members() -> None:
    from fairlib.evaluation.runner import _trace_records

    when = "2026-01-01T00:00:00+00:00"
    event = TraceEventRecord(
        sequence=0, event_type="AgentStepEvent", timestamp=when, payload={}, run_id="r1"
    )
    trace = AgentRunTrace(
        run_id="r1",
        status="completed",
        started_at=when,
        ended_at=when,
        input="go",
        output="done",
        events=(event,),
        steps=(TraceStepRecord(run_id=None, step=1, events=(event,)),),
    )
    records = _trace_records(trace)
    assert [(r["sequence"], r["event_type"]) for r in records] == [
        (0, "AgentStepEvent")
    ]
