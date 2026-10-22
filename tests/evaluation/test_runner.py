# <NOT_REVIEWED>
"""The grid runner records every metric from the event it names, on a scripted model."""

from __future__ import annotations

import asyncio
import dataclasses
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
from fairlib.core.interfaces.planner import ReplyFormat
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
from fairlib.modules.planning.react_planner import ReActPlanner


def _call(expression: str) -> str:
    return (
        "Thought: compute it\nAction:\ntool_name: safe_calculator\n"
        f'tool_input: {{"expression": "{expression}"}}'
    )


def _final(text: str) -> str:
    return (
        "Thought: done\nAction:\ntool_name: final_answer\n"
        f"tool_input: {json.dumps({'text': text})}"
    )


class ScriptedChatModel(AbstractChatModel):
    """Replies from a script, publishing the request and accounting events."""

    capture_rendered_prompt = True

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
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="scripted",
            model_name="scripted",
            provider="fake",
            adapter_kwargs={},
        )


class CalculatorComposition:
    """Builds a key-value ReActPlanner agent over the calculator, publishing on the runner's bus."""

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
            planner=ReActPlanner(
                llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=False
            ),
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
            planner_name="key_value",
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

    directory = cell_directory(tmp_path, "C0", "scripted", "key_value", 1)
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
    cell_file = json.loads((directory / "cell.json").read_text())
    assert cell_file == {
        "condition": "C0",
        "planner": "key_value",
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
        cell_directory(tmp_path, "C0", "scripted", "key_value", 1) / "tasks.jsonl"
    )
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
    (row,) = _lines(
        cell_directory(tmp_path, "C0", "scripted", "key_value", 1) / "tasks.jsonl"
    )
    assert row["gap"] is _GAP_BY_KIND[kind]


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
            planner_name="key_value",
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
        planner_name="json_action",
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
        planner_name="json_action",
        task=task_by_id("T09"),
        root=root,
        bus=AgentEventBus(),
    )
    observation = asyncio.run(
        agent.tool_executor.aexecute("safe_calculator", {"expression": "2 + 3"})
    )
    assert "5" in str(observation)
    assert "not granted" not in str(observation)


def test_each_call_holds_the_step_event_of_its_own_step(tmp_path: Path) -> None:
    llm = ScriptedChatModel([_call("100 - 3 * 17"), _final("49")])
    _run(llm, [task_by_id("T01")], tmp_path)
    calls = _lines(
        cell_directory(tmp_path, "C0", "scripted", "key_value", 1) / "calls.jsonl"
    )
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
    directory = cell_directory(tmp_path, "C0", "scripted", "key_value", 1)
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
    calls = _lines(
        cell_directory(tmp_path, "C0", "scripted", "key_value", 1) / "calls.jsonl"
    )
    assert len(calls) == 2
    assert all(call["request"] is None and call["invocation"] for call in calls)


def test_a_checker_that_raises_is_a_miss_with_the_error_recorded(
    tmp_path: Path,
) -> None:
    def broken(answer: str, root: Path) -> bool:
        raise OSError("the agent removed the file")

    task = TaskSpec(
        "T01",
        task_by_id("T01").category,
        "anything",
        ("safe_calculator",),
        broken,
        "49",
    )
    (result,) = _run(ScriptedChatModel([_final("49")]), [task], tmp_path).tasks
    assert result.success is False
    assert result.error_type == "OSError"


def test_a_composition_error_aborts_the_cell(tmp_path: Path) -> None:
    class Broken(CalculatorComposition):
        def build_agent(self, **kwargs):
            raise ConfigurationError("the composition is wrong")

    with pytest.raises(ConfigurationError, match="composition is wrong"):
        asyncio.run(
            run_cell(
                Broken(),
                ScriptedChatModel([_final("49")]),
                route="scripted",
                planner_name="key_value",
                condition=condition_by_name("C0"),
                tasks=[task_by_id("T01")],
                out_dir=tmp_path,
            )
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


@pytest.mark.parametrize("name", ["../escape", "a/b", "", ".hidden", "evil\n", "x\r"])
def test_a_cell_path_component_must_be_a_plain_name(tmp_path: Path, name) -> None:
    with pytest.raises(ConfigurationError):
        cell_directory(tmp_path, "C0", name, "json_action", 1)


def test_a_route_alias_that_is_not_a_plain_name_is_refused(tmp_path: Path) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES.replace("fake-route", "../escape"))
    with pytest.raises(ConfigurationError, match="plain name"):
        GridComposition(load_routes(routes))


def test_the_planner_table_is_read_only() -> None:
    from fairlib.evaluation.composition import PLANNERS

    with pytest.raises(TypeError):
        PLANNERS["extra"] = object()  # type: ignore[index]


def _grid_agent(tmp_path: Path, planner_name: str) -> BaseAgent:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    composition = GridComposition(load_routes(routes))
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    return composition.build_agent(
        llm=composition.route("fake-route"),
        planner_name=planner_name,
        task=task_by_id("T01"),
        root=root,
        bus=AgentEventBus(),
    )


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
        GridComposition(load_routes(routes))


def test_a_routes_document_may_set_the_llm_section(
    tmp_path: Path, fake_provider
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES + "llm:\n  timeout: 45\n")
    composition = GridComposition(load_routes(routes))
    assert composition.route_names == ("fake-route",)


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
    calls = _lines(
        cell_directory(tmp_path, "C0", "scripted", "key_value", 1) / "calls.jsonl"
    )
    assert calls[0]["invocation"]["payload"]["outcome"] == "completed"
    assert any(e["event_type"] == "ToolCallPostEvent" for e in calls[0]["events"])


def test_a_degraded_call_is_recorded_on_its_call_with_its_retry_after(
    tmp_path: Path, monkeypatch
) -> None:
    _record_sleeps(monkeypatch)
    llm = ScriptedChatModel([_rate_limited(2.5), _final("49")])
    _run(llm, [task_by_id("T01")], tmp_path)
    calls = _lines(
        cell_directory(tmp_path, "C0", "scripted", "key_value", 1) / "calls.jsonl"
    )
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
            "run_cell",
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


def test_a_run_cell_refused_by_an_active_overlay_leaves_the_cell_untouched(
    tmp_path: Path,
) -> None:
    from fairlib.core.config import settings_overlay

    _run(
        ScriptedChatModel([_call("100 - 17 * 3"), _final("49")]),
        [task_by_id("T01")],
        tmp_path,
    )
    directory = cell_directory(tmp_path, "C0", "scripted", "key_value", 1)
    before = {
        name: (directory / name).read_bytes()
        for name in ("calls.jsonl", "tasks.jsonl", "cell.json")
    }
    with settings_overlay({}):
        with pytest.raises(ConfigurationError, match="already active"):
            _run(ScriptedChatModel([_final("49")]), [task_by_id("T01")], tmp_path)
    after = {name: (directory / name).read_bytes() for name in before}
    assert after == before


class _DeclaringScriptedModel(ScriptedChatModel):
    """A scripted route that declares response_schema and carries any schema."""

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        schema = kwargs.get("response_schema")
        with self._invocation(messages) as call:
            self._emit_request(
                messages, tuple(m.role for m in messages), response_schema=schema
            )
            reply = self.replies[min(self.calls, len(self.replies) - 1)]
            self.calls += 1
            return call.completed(Message(role="assistant", content=str(reply)))

    def get_model_capabilities(self) -> ModelCapabilities:
        return dataclasses.replace(
            super().get_model_capabilities(),
            generation_options=frozenset(GENERATION_OPTION_NAMES) | {"response_schema"},
        )

    def response_schema_refusal(self, schema: Any) -> Any:
        return None


def _json_call(tool_name: str, tool_input: object) -> str:
    return json.dumps(
        {"thought": "t", "action": {"tool_name": tool_name, "tool_input": tool_input}}
    )


def test_a_route_that_does_not_declare_response_schema_is_recorded_not_declared(
    tmp_path: Path,
) -> None:
    llm = ScriptedChatModel([_call("2 + 3"), _final("5")])
    asyncio.run(
        run_cell(
            CalculatorComposition(),
            llm,
            route="scripted",
            planner_name="key_value",
            tasks=[task_by_id("T01")],
            condition=condition_by_name("C3"),
            out_dir=tmp_path,
        )
    )
    directory = cell_directory(tmp_path, "C3", "scripted", "key_value", 1)
    (row,) = _lines(directory / "tasks.jsonl")
    assert row["schema_declared"] is False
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
    cell = asyncio.run(
        run_cell(
            CalculatorComposition(),
            llm,
            route="scripted",
            planner_name="key_value",
            condition=condition_by_name("C3"),
            tasks=[task_by_id("T01")],
            out_dir=tmp_path,
        )
    )
    (row,) = _lines(cell.directory / "tasks.jsonl")
    assert row["success"] is True
    assert row["schema_declared"] is True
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
        cell = asyncio.run(
            run_cell(
                CalculatorComposition(),
                ScriptedChatModel(list(script)),
                route="scripted",
                planner_name="key_value",
                condition=condition_by_name(condition),
                tasks=[task_by_id("T01")],
                out_dir=tmp_path / condition,
            )
        )
        (row,) = _lines(cell.directory / "tasks.jsonl")
        return row

    strict = run("C2")
    assert strict["parse_failures"] == 1
    assert strict["first_attempt_parse_failures"] == 1
