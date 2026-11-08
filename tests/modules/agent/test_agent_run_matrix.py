# <NOT_REVIEWED>
"""The agent-run matrix: SimpleAgent over its runnable planner, compactor and model levels crossed, every other pair of levels on a runnable row, free of models.

Each row of ROWS names one level of each factor, and each cell runs one
scenario on it; REFUSED holds one pairing per cause the agent refuses. The
planners are ReActPlanner in its JSON (two calls a turn) and key-value
forms, MinimalPlanner and MinimalNativePlanner; the models a ScriptedAdapter
declaring the least, one declaring native tool turns and image input, and
OpenAIAdapter on a fake client. The oracle reads only what every planner
shares: the answer the script gives, one settled call per scripted call and
one step per scripted step of calls, a parse failure and a cut step each
read as their own kind, every request a well-formed tool turn, one model
call per scripted reply, streamed when the planner streams, each run's
start and end, a compaction by the cell's compactor when the long session
runs under one, no failed compaction and no loop-guard trip, and the typed
outcome of a refused pairing or a failed model.
"""

import asyncio
import dataclasses
import json
from typing import Any, Dict, List, Optional, Tuple

import pytest

from fairlib.conformance._runner import Asker
from fairlib.conformance._with_partners import calls
from fairlib.conformance.partners import (
    MinimalAgent,
    MinimalCompactor,
    MinimalContextProvider,
    MinimalCostLedger,
    MinimalDurableExecutor,
    MinimalInputChannel,
    MinimalNativePlanner,
    MinimalPlanner,
    MinimalTool,
    MinimalToolSource,
    MinimalWorkspace,
    ScriptedAdapter,
    minimal_action_verifier,
    minimal_post_tool_hook,
    minimal_pre_model_hook,
    minimal_pricing,
)
from fairlib.core.budget import CostBudget
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
)
from fairlib.core.events import (
    AgentRunEndEvent,
    AgentRunStartEvent,
    CompactionFailedEvent,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    ModelInvocationEvent,
    ModelStreamStartEvent,
    PlannerParseErrorEvent,
    ToolCallPostEvent,
)
from fairlib.core.lifecycle_hooks import LifecycleHooks
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    DoneReason,
    Message,
    ToolCallBlock,
    Usage,
    tool_turn_violation,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputResponse, NeedsInput, ResumeInput
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.media_tool import Snapshot


def _table(lines: str) -> Tuple[Tuple[str, ...], ...]:
    return tuple(tuple(line.split()) for line in lines.strip().splitlines())


# planner compactor model stream tool security extras
ROWS = _table(
    """
json none least stream source open hooks
json none rich stream worker open budget
json none openai once source asker budget
json window least once worker minimal none
json window rich once source asker none
json window openai once worker open none
json summary least once source asker none
json summary rich stream media open hooks
json summary openai once tool asker budget
json minimal least once source local hooks
json minimal rich stream media local none
json minimal openai stream tool open none
kv none least once tool open hooks
kv none rich stream tool local budget
kv none openai stream source asker budget
kv window least once source open budget
kv window rich once tool minimal none
kv window openai stream worker local none
kv summary least once source asker none
kv summary rich stream source open budget
kv summary openai stream source local budget
kv minimal least stream tool open budget
kv minimal rich stream source minimal none
kv minimal openai once tool asker hooks
text none least once source minimal hooks
text none rich once media minimal none
text none openai once tool asker hooks
text window least once source local budget
text window rich once source local hooks
text window openai once tool minimal hooks
text summary least once worker asker hooks
text summary rich once media minimal budget
text summary openai once source asker budget
text minimal least once tool open budget
text minimal rich once source open hooks
text minimal openai once source local budget
native none rich once source asker none
native window rich once tool minimal hooks
native summary rich once source local hooks
native minimal rich once tool local none
native minimal rich once worker open budget
kv window rich stream media asker hooks
"""
)
# One pairing per refusal cause: a native planner on a model declaring no tool
# turns, media under a native planner, and media for a model reading none.
REFUSED = _table(
    """
native none least once tool open none
native none rich once media open none
text none least once media open none
"""
)

ANSWER = "Done."
BAD = "bad"
PAUSE = "pause"
# The step a reply states: an answer, calls on these inputs, the same cut off
# by the output budget, or what no planner reads.
SCENARIOS: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "answer_only": (("answer",),),
    "one_tool_then_answer": (("call", "a"), ("answer",)),
    "batch_where_declared": (("call", "a", "b"), ("answer",)),
    "parse_failure_then_retry": (("garbage",), ("answer",)),
    "length_cut_step": (("cut", "a"), ("answer",)),
    "tool_failure_observed": (("call", BAD), ("answer",)),
    "degraded_model_propagates": (("degraded",),),
    "long_session_compacts": (*(("call", f"x{i}") for i in range(6)), ("answer",)),
    "pause_then_resume": (("call", PAUSE), ("answer",)),
}
_TOOL_NAMES = {"tool": "minimal_echo", "source": "minimal_echo", "media": "snapshot"}
CUT = Usage(prompt_tokens=1, completion_tokens=1, done_reason=DoneReason.LENGTH)


def _applies(row: Tuple[str, ...], scenario: str) -> bool:
    if scenario == "batch_where_declared":
        return row[0] in ("json", "native")
    if scenario == "parse_failure_then_retry":
        return row[0] != "native"
    return scenario != "pause_then_resume" or row[5] == "asker"


def _input(tool: str, text: str) -> Dict[str, Any]:
    """The tool's input for text: BAD is one it fails on, and a media call names its media type."""
    if tool == "worker":
        return {} if text == BAD else {"subtask": text}
    if tool == "media":
        text = {BAD: "text/plain", PAUSE: ""}.get(text, "image/png")
    return {"input": "" if text == BAD else text}


def _written(row: Tuple[str, ...], step: Tuple[str, ...]) -> Any:
    """The reply stating step in the form the row's planner asks; a step no planner reads is not one.

    A ReAct planner on a model that takes a response schema asks for its JSON
    action object whatever its reply format.
    """
    planner, tool = row[0], row[4]
    if planner == "kv" and row[2] == "openai":
        planner = "json_one"
    if step[0] not in ("answer", "call", "cut"):
        return "Not a step."
    name = _TOOL_NAMES.get(tool, tool)
    inputs = [_input(tool, text) for text in step[1:]]
    if planner == "native":
        if step[0] == "answer":
            return Message.assistant(ANSWER)
        blocks = (ToolCallBlock(f"call_{i}", name, x) for i, x in enumerate(inputs))
        return Message("assistant", tuple(blocks))
    if step[0] == "answer":
        name, inputs = FINAL_ANSWER_TOOL, [{"text": ANSWER}]
    if planner == "text":
        return f"ANSWER\n{ANSWER}" if step[0] == "answer" else calls(name, inputs[0])
    if planner == "kv":
        return f"Thought: t\nAction:\ntool_name: {name}\ntool_input: {json.dumps(inputs[0])}"
    actions = [{"tool_name": name, "tool_input": x} for x in inputs]
    if planner == "json_one":
        return json.dumps({"thought": "t", "action": actions[0]})
    return json.dumps({"thought": "t", "actions": actions})


def _scripted(kind: str, reply: Any) -> Any:
    """What a ScriptedAdapter answers for one reply of the given step kind."""
    if kind == "degraded":
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.AUTH, "invalid api key", provider="scripted"
        )
    if kind != "cut":
        return reply
    if type(reply) is str:
        return Message.assistant(reply, usage=CUT)
    return dataclasses.replace(reply, usage=CUT)


def _model(
    level: str, replies: List[Tuple[str, Any]], requests: List[Any]
) -> ChatModel:
    """The row's model on (step kind, reply) pairs, recording each request it prepares into requests."""
    if level == "openai":
        import openai

        from tests.modules.mal.openai_fake import (
            completion,
            openai_adapter,
            status_error,
            streamed,
        )

        pending = list(replies)

        async def create(**arguments: Any) -> Any:
            kind, text = pending.pop(0)
            if kind == "degraded":
                raise status_error(openai.AuthenticationError, 401, "invalid api key")
            finish = "length" if kind == "cut" else "stop"
            return (streamed if arguments.get("stream") else completion)(text, finish)

        adapter: Any = openai_adapter(create)
    else:
        rich = fake_capabilities(
            tool_calling=True, tool_results=True, input_media=frozenset({"image/png"})
        )
        adapter = ScriptedAdapter(
            [_scripted(kind, reply) for kind, reply in replies],
            capabilities=rich if level == "rich" else None,
        )
    prepare = adapter.prepare

    def recorded(request: Any, *, stream: bool) -> Any:
        requests.append(request)
        return prepare(request, stream=stream)

    adapter.prepare = recorded
    return ChatModel(adapter)


def _agent(row: Tuple[str, ...], model: ChatModel) -> SimpleAgent:
    """The agent the row names, building only the levels it names."""
    planner, compactor, _, stream, tool, security, extras = row
    registry = ToolRegistry()
    if tool == "source":
        registry.add_source(MinimalToolSource([MinimalTool()]))
    else:
        registry.register_tool(
            MinimalTool()
            if tool == "tool"
            else Snapshot()
            if tool == "media"
            else WorkerAgentTool(MinimalAgent(), name="worker", description="Works.")
        )
    streams = stream == "stream"
    planners = {
        "json": lambda: ReActPlanner(
            model, registry, max_actions_per_turn=2, stream=streams
        ),
        "kv": lambda: ReActPlanner(
            model, registry, reply_format=ReplyFormat.KEY_VALUE, stream=streams
        ),
        "text": lambda: MinimalPlanner(model, registry),
        "native": lambda: MinimalNativePlanner(model, registry),
    }
    summary = "A summary of the earlier turns."
    compactors = {
        "none": lambda: None,
        "window": lambda: WindowCompactor(4),
        "summary": lambda: SummarizingCompactor(ChatModel(FakeAdapter(summary)), 4, 2),
        "minimal": MinimalCompactor,
    }
    manager = None
    if security != "open":
        asks = security == "asker"
        manager = SecurityManager(
            LocalWorkspace() if security == "local" else MinimalWorkspace(),
            authorizers=[Asker("asker", "May it go on?", only=_input(tool, PAUSE))]
            if asks
            else (),
            input_channel=MinimalInputChannel() if asks else None,
        )
    keywords = {
        "none": dict,
        "hooks": lambda: {
            "context_providers": [MinimalContextProvider()],
            "lifecycle_hooks": LifecycleHooks(
                pre_model=minimal_pre_model_hook, post_tool=minimal_post_tool_hook
            ),
            "action_verifier": minimal_action_verifier,
        },
        "budget": lambda: {
            "budget": CostBudget(pricing=minimal_pricing, ledger=MinimalCostLedger()),
            "durable_executor": MinimalDurableExecutor(),
        },
    }
    return SimpleAgent(
        model,
        planners[planner](),
        tool_executor=ToolExecutor(registry, manager),
        stream=streams,
        compactor=compactors[compactor](),
        # Every media call names image/png, so its repeats are not loops.
        repeated_call_threshold=0 if tool == "media" else None,
        **keywords[extras](),
    )


async def _ran(
    row: Tuple[str, ...], scenario: str
) -> Tuple[List[Any], List[Any], List[Any], Optional[SimpleAgent]]:
    """Each outcome of the cell's runs, every event the agent's bus carried, every request its model prepared, and the agent."""
    requests: List[Any] = []
    replies = [(step[0], _written(row, step)) for step in SCENARIOS[scenario]]
    model = _model(row[2], replies, requests)
    events: List[Any] = []
    outcomes: List[Any] = []
    agent = None
    try:
        agent = _agent(row, model)
        agent.events.subscribe_all(events.append)
        outcome = await asyncio.wait_for(agent.arun("Do the task."), 10)
        while type(outcome) is NeedsInput:
            outcomes.append(outcome)
            answers = (InputResponse(r.request_id, True) for r in outcome.requests)
            outcome = await asyncio.wait_for(
                agent.arun(ResumeInput(tuple(answers))), 10
            )
        outcomes.append(outcome)
    except FairlibError as exc:
        outcomes.append(exc)
    return outcomes, events, requests, agent


CELLS = [(row, s) for row in ROWS for s in SCENARIOS if _applies(row, s)]
CELLS += [(row, "answer_only") for row in REFUSED]


@pytest.mark.parametrize(
    ("row", "scenario"), CELLS, ids=[f"{' '.join(r)}-{s}" for r, s in CELLS]
)
def test_every_cell_runs_as_its_script_says(
    row: Tuple[str, ...], scenario: str
) -> None:
    if row[2] == "openai":
        pytest.importorskip("openai")
    outcomes, events, requests, agent = asyncio.run(_ran(row, scenario))

    def of(kind: type) -> List[Any]:
        return [e for e in events if type(e) is kind]

    invoked = [e for e in of(ModelInvocationEvent) if e.provider != "fake"]
    if row in REFUSED:
        assert (type(outcomes[-1]), invoked) == (ConfigurationError, []), outcomes
        return
    script = SCENARIOS[scenario]
    if scenario == "degraded_model_propagates":
        assert type(outcomes[-1]) is DegradedResponse, outcomes
    else:
        assert outcomes[-1] == ANSWER, outcomes
    assert [type(o) for o in outcomes[:-1]] == [NeedsInput] * (
        scenario == "pause_then_resume"
    )
    called = [step for step in script if step[0] == "call"]
    posts = [p for p in of(ToolCallPostEvent) if not p.paused]
    assert len(posts) == sum(len(step) - 1 for step in called)
    assert len({p.step for p in posts}) == len(called)
    assert all(p.succeeded is (scenario != "tool_failure_observed") for p in posts)
    assert [e.truncated for e in of(PlannerParseErrorEvent)] == {
        "parse_failure_then_retry": [False],
        "length_cut_step": [True],
    }.get(scenario, [])
    assert [tool_turn_violation(r.messages) for r in requests] == [None] * len(requests)
    assert len(invoked) == len(script)
    assert len(of(ModelStreamStartEvent)) == len(invoked) * (row[3] == "stream")
    assert len(of(AgentRunStartEvent)) == len(of(AgentRunEndEvent)) == len(outcomes)
    assert of(CompactionFailedEvent) == of(LoopGuardTrippedEvent) == []
    if scenario == "long_session_compacts" and row[1] != "none":
        assert {e.compactor_id for e in of(MemorySummarizedEvent)} == {
            agent.compactor.id
        }
