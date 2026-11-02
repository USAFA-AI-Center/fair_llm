# <NOT_REVIEWED>
"""The enclosing security manager's bag is the ceiling of an agent run and of a dispatch.

An executor with no manager of its own runs under the manager of the
enclosing security_manager_scope; one with a manager runs under it only when
its bag lies inside the enclosing bag. A refused call settles in the batch
as a failed result carrying the refusal, and the agent raises it before the
model or memory sees it.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, List

import pytest

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    BudgetExceededError,
    CapabilityAttenuationError,
    ConfigurationError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent, ToolCallPreEvent
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.security_context import security_manager_scope
from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from tests.dispatching import dispatch_batch, dispatch_one
from tests.fake_adapter import FakeAdapter
from tests.modules.planning.scripted_model import gated_adapter, gated_script_model

MODEL = "ceiling-model"
REFUSAL_TEXT = "widens parent grants"


def _inputs(adapter: FakeAdapter) -> List[str]:
    """The text of every request that reached the transport.

    A call the capability gate denied never reaches it, so it is not here.
    """
    return [
        "\n".join(str(m.text) for m in request.messages) for request in adapter.requests
    ]


def _turn(*calls: tuple) -> str:
    return json.dumps(
        {
            "thought": "act",
            "actions": [
                {"tool_name": name, "tool_input": tool_input}
                for name, tool_input in calls
            ],
        }
    )


def _final(text: str) -> str:
    return _turn(("final_answer", {"text": text}))


def _react(name: str, tool_input: object) -> str:
    return json.dumps(
        {"thought": "act", "action": {"tool_name": name, "tool_input": tool_input}}
    )


class _Recorded(AbstractTool):
    """A READ_ONLY tool that records each run."""

    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str, reply: str = "ok") -> None:
        self.name = name
        self.description = f"The {name} tool."
        self.reply = reply
        self.runs: List[str] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.runs.append(tool_input.input)
        return TextResult(result=self.reply)


class _Slow(_Recorded):
    """Sleeps, then records its side effect."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.3)
        return await super().acall(tool_input, context)


class _Mutating(_Recorded):
    side_effect = SideEffect.MUTATING


class _External(_Recorded):
    side_effect = SideEffect.EXTERNAL
    network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS


class _Flaky(_Recorded):
    """Fails retryably on every call."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.runs.append(tool_input.input)
        raise ToolInvocationError("try again", tool_name=self.name, retryable=True)


class _RefusedOnRetry(_Recorded):
    """Fails retryably once, then is refused on its retry."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.runs.append(tool_input.input)
        if len(self.runs) == 1:
            raise ToolInvocationError("try again", tool_name=self.name, retryable=True)
        raise CapabilityAttenuationError(f"retry {REFUSAL_TEXT}")


class _EchoWorker(AbstractAgent):
    def __init__(self) -> None:
        self.seen: List[str] = []

    async def arun(self, user_input: Any) -> str:  # type: ignore[override]
        self.seen.append(str(user_input))
        return f"echo:{user_input}"


def _widening_delegation(side_effect: SideEffect = SideEffect.READ_ONLY):
    """A worker tool whose worker_bag is wider than its parent_bag: attenuate refuses."""
    worker = _EchoWorker()
    tool = WorkerAgentTool(
        worker,
        name="delegate",
        description="Delegates.",
        side_effect=side_effect,
        parent_bag=CapabilityBag.from_grants(tools=["x"]),
        worker_bag=CapabilityBag.from_grants(tools=["x", "y"]),
    )
    return tool, worker


def _registry(*tools: AbstractTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return registry


def _agent(llm, *tools: AbstractTool, manager=None, **kwargs: Any) -> SimpleAgent:
    registry = _registry(*tools)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, max_actions_per_turn=16),
        tool_executor=ToolExecutor(registry, manager),
        memory=WorkingMemory(),
        max_steps=6,
        **kwargs,
    )


def _scope(*tools: str):
    return security_manager_scope(
        BasicSecurityManager(
            capability_bag=CapabilityBag.from_grants(tools=list(tools), models=[MODEL])
        )
    )


def _tool_events(bus) -> tuple:
    pres: List[ToolCallPreEvent] = []
    posts: List[ToolCallPostEvent] = []
    bus.subscribe(ToolCallPreEvent, pres.append)
    bus.subscribe(ToolCallPostEvent, posts.append)
    return pres, posts


def _memory_text(agent: SimpleAgent) -> str:
    return "\n".join(str(m.text) for m in agent.memory.get_history())


def test_an_ambient_manager_is_kept_when_the_executor_has_none() -> None:
    """With no manager of its own, the agent and its executor run under the enclosing bag."""
    secret = _Recorded("secret", "TOP SECRET")
    llm = gated_script_model(
        _turn(("secret", {"input": "read"})), _final("done"), model_name=MODEL
    )
    agent = _agent(llm, secret)
    with _scope("echo"):
        assert asyncio.run(agent.arun("read the secret")) == "done"
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(
                dispatch_one(ToolExecutor(_registry(secret)), "secret", {"input": "x"})
            )
    assert info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
    assert secret.runs == []
    assert "TOP SECRET" not in _memory_text(agent)


def test_an_unbagged_executor_manager_under_a_bagged_scope_is_refused() -> None:
    """A manager with no bag would grant everything; the run is refused before any call."""
    adapter = gated_adapter(_final("done"), model_name=MODEL)
    llm = ChatModel(adapter)
    agent = _agent(llm, _Recorded("echo"), manager=BasicSecurityManager())
    with _scope("echo"):
        with pytest.raises(CapabilityAttenuationError, match="no bag"):
            asyncio.run(agent.arun("hi"))
    assert len(adapter.requests) == 0


def test_a_default_team_delegation_runs_under_the_ceiling() -> None:
    """The manager's worker delegation, its own child scope included, is never refused."""
    adapter = gated_adapter(
        _turn(("helper", {"subtask": "say hi"})),
        _react("final_answer", {"text": "hi"}),
        _final("hi"),
        model_name=MODEL,
    )
    llm = ChatModel(adapter)
    registry = ToolRegistry()
    worker = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        stateless=True,
    )
    tool = WorkerAgentTool(worker, name="helper", description="Says hi.")
    manager = build_worker_manager(
        llm,
        [tool],
        capability_bag=CapabilityBag.from_grants(tools=["helper"], models=[MODEL]),
    )
    assert asyncio.run(manager.arun("greet")) == "hi"
    assert len(adapter.requests) == 3


def test_an_executor_bag_wider_than_the_scope_is_refused_before_dispatch() -> None:
    """An executor bag granting what the enclosing bag does not is refused, naming the excess."""
    secret = _Recorded("secret", "TOP SECRET")
    adapter = gated_adapter(
        _turn(("secret", {"input": "read"})), _final("done"), model_name=MODEL
    )
    llm = ChatModel(adapter)
    wider = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(
            tools=["echo", "secret"], models=[MODEL]
        )
    )
    agent = _agent(llm, secret, manager=wider)
    with _scope("echo"):
        with pytest.raises(CapabilityAttenuationError, match="secret"):
            asyncio.run(agent.arun("read the secret"))
    assert len(adapter.requests) == 0
    assert secret.runs == []


def test_an_executor_bag_inside_the_scope_runs_under_its_own_bag() -> None:
    """A narrower executor bag is used as it is; the enclosing bag only bounds it."""
    secret = _Recorded("secret", "TOP SECRET")
    llm = gated_script_model(
        _turn(("secret", {"input": "read"})), _final("done"), model_name=MODEL
    )
    narrower = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(tools=["echo"], models=[MODEL])
    )
    agent = _agent(llm, secret, manager=narrower)
    with _scope("echo", "secret"):
        assert asyncio.run(agent.arun("read the secret")) == "done"
    assert secret.runs == []
    assert "not granted" in _memory_text(agent)


def test_a_name_grant_under_a_tag_grant_is_refused_with_the_name_or_tag_text() -> None:
    """Tool grants compare literally: a name is not inside a tag that covers it."""
    echo = _Recorded("echo")
    by_name = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(tools=["echo"], models=[MODEL])
    )
    executor = ToolExecutor(_registry(echo), by_name)
    with _scope("echo.cap"):
        with pytest.raises(CapabilityAttenuationError, match="same name or tag"):
            asyncio.run(dispatch_one(executor, "echo", {"input": "x"}))
    assert echo.runs == []


async def _swapped_batch(executor: ToolExecutor, calls: List[Action]) -> Any:
    """A batch whose executor took its manager after the run opened, so only the dispatch reads it."""
    manager, executor.security_manager = executor.security_manager, None
    async with executor.run():
        executor.security_manager = manager
        return await executor.aexecute_batch(calls)


async def _swapped_one(executor: ToolExecutor, tool_name: str, tool_input: Any) -> str:
    """One call whose executor took its manager after the run opened."""
    manager, executor.security_manager = executor.security_manager, None
    async with executor.run():
        executor.security_manager = manager
        return await executor.aexecute(tool_name, tool_input)


def test_the_snapshot_refusal_settles_every_call_and_aexecute_raises_it() -> None:
    """A refused executor manager settles each call of its batch failed, events paired."""
    echo = _Recorded("echo")
    bus = AgentEventBus()
    pres, posts = _tool_events(bus)
    executor = ToolExecutor(_registry(echo), BasicSecurityManager(), events=bus)
    calls = [
        Action(tool_name="echo", tool_input={"input": "a"}),
        Action(tool_name="echo", tool_input={"input": "b"}),
    ]
    with _scope("echo"):
        results = asyncio.run(_swapped_batch(executor, calls))
        with pytest.raises(CapabilityAttenuationError):
            asyncio.run(_swapped_one(executor, "echo", {"input": "c"}))
    assert [r.succeeded for r in results] == [False, False]
    assert all(
        isinstance(r.security_refusal, CapabilityAttenuationError) for r in results
    )
    assert echo.runs == []
    assert len(pres) == len(posts) == 3
    assert not any(post.succeeded for post in posts)


def _nested_refusal_executor() -> ToolExecutor:
    """An outer executor delegating to a real worker whose tool runs a wider inner agent."""
    wide = CapabilityBag.from_grants(tools=["spawn", "other"], models=[MODEL])

    class _Spawn(_Recorded):
        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            inner_llm = gated_script_model(
                _react("final_answer", {"text": "inner"}), model_name=MODEL
            )
            inner_registry = ToolRegistry()
            inner = SimpleAgent(
                llm=inner_llm,
                planner=ReActPlanner(inner_llm, inner_registry),
                tool_executor=ToolExecutor(
                    inner_registry, BasicSecurityManager(capability_bag=wide)
                ),
                memory=WorkingMemory(),
            )
            await inner.arun("go")
            return TextResult(result="inner ran")

    worker_llm = gated_script_model(
        _react("spawn", {"input": "go"}),
        _react("final_answer", {"text": "w"}),
        model_name=MODEL,
    )
    worker_registry = _registry(_Spawn("spawn"))
    worker = SimpleAgent(
        llm=worker_llm,
        planner=ReActPlanner(worker_llm, worker_registry),
        tool_executor=ToolExecutor(worker_registry),
        memory=WorkingMemory(),
        stateless=True,
    )
    parent = CapabilityBag.from_grants(tools=["delegate", "spawn"], models=[MODEL])
    delegate = WorkerAgentTool(
        worker,
        name="delegate",
        description="Delegates.",
        side_effect=SideEffect.READ_ONLY,
        parent_bag=parent,
    )
    return ToolExecutor(
        _registry(delegate), BasicSecurityManager(capability_bag=parent)
    )


@pytest.mark.parametrize("entry", ["aexecute", "aexecute_batch"])
def test_a_nested_worker_refusal_settles_and_is_raised_by_the_caller(entry) -> None:
    """A refusal inside a real delegation reaches the outer caller typed, never as text."""
    executor = _nested_refusal_executor()
    call = Action(tool_name="delegate", tool_input={"subtask": "go"})
    if entry == "aexecute":
        with pytest.raises(CapabilityAttenuationError, match="other"):
            asyncio.run(dispatch_one(executor, call.tool_name, call.tool_input))
        return
    (result,) = asyncio.run(dispatch_batch(executor, [call]))
    assert not result.succeeded
    assert isinstance(result.security_refusal, CapabilityAttenuationError)


@pytest.mark.parametrize("entry", ["aexecute", "aexecute_batch"])
def test_a_delegation_time_widening_refusal_settles_and_is_raised_by_the_caller(
    entry,
) -> None:
    """A worker_bag wider than its parent_bag is refused at delegation, typed."""
    tool, worker = _widening_delegation()
    executor = ToolExecutor(_registry(tool))
    call = Action(tool_name="delegate", tool_input={"subtask": "go"})
    if entry == "aexecute":
        with pytest.raises(CapabilityAttenuationError, match=REFUSAL_TEXT):
            asyncio.run(dispatch_one(executor, call.tool_name, call.tool_input))
    else:
        (result,) = asyncio.run(dispatch_batch(executor, [call]))
        assert not result.succeeded
        assert isinstance(result.security_refusal, CapabilityAttenuationError)
    assert worker.seen == []


def test_a_refusal_in_a_parallel_group_lets_every_sibling_settle() -> None:
    """The batch returns only after the slow sibling completes and is reported."""
    tool, _ = _widening_delegation()
    slow = _Slow("slow")
    bus = AgentEventBus()
    pres, posts = _tool_events(bus)
    executor = ToolExecutor(_registry(tool, slow), events=bus, parallel_read_only=True)

    async def run() -> tuple:
        results = await dispatch_batch(
            executor,
            [
                Action(tool_name="slow", tool_input={"input": "s"}),
                Action(tool_name="delegate", tool_input={"subtask": "go"}),
            ],
        )
        return results, len(asyncio.all_tasks())

    (slow_result, refused), tasks = asyncio.run(run())
    assert tasks == 1
    assert slow.runs == ["s"] and slow_result.succeeded
    assert isinstance(refused.security_refusal, CapabilityAttenuationError)
    assert sorted(e.call_index for e in pres) == sorted(e.call_index for e in posts)
    assert {e.tool_name: e.succeeded for e in posts} == {
        "slow": True,
        "delegate": False,
    }


def test_the_agent_raises_a_settled_refusal_before_the_model_sees_it() -> None:
    """arun raises after the batch settles; no model input and no memory holds the refusal."""
    tool, _ = _widening_delegation()
    slow = _Slow("slow")
    adapter = gated_adapter(
        _turn(("slow", {"input": "s"}), ("delegate", {"subtask": "go"})),
        _final("done"),
        model_name=MODEL,
    )
    llm = ChatModel(adapter)
    agent = _agent(llm, tool, slow)
    pres, posts = _tool_events(agent.events)

    async def run() -> int:
        with pytest.raises(CapabilityAttenuationError):
            await agent.arun("go")
        return len(asyncio.all_tasks())

    assert asyncio.run(run()) == 1
    assert len(adapter.requests) == 1
    assert not any(REFUSAL_TEXT in text for text in _inputs(adapter))
    assert REFUSAL_TEXT not in _memory_text(agent)
    assert slow.runs == ["s"]
    assert len(pres) == len(posts) == 2
    assert [e.succeeded for e in posts if e.tool_name == "slow"] == [True]


def test_a_later_sequential_call_still_runs_and_is_reported_before_the_raise() -> None:
    """A later barrier of the batch runs under its own checks; then the agent raises."""
    tool, _ = _widening_delegation(SideEffect.MUTATING)
    later = _Mutating("later")
    adapter = gated_adapter(
        _turn(("delegate", {"subtask": "go"}), ("later", {"input": "l"})),
        _final("done"),
        model_name=MODEL,
    )
    llm = ChatModel(adapter)
    agent = _agent(llm, tool, later)
    _, posts = _tool_events(agent.events)
    with pytest.raises(CapabilityAttenuationError):
        asyncio.run(agent.arun("go"))
    assert later.runs == ["l"]
    assert [(e.tool_name, e.succeeded) for e in posts] == [
        ("delegate", False),
        ("later", True),
    ]
    assert len(adapter.requests) == 1


def test_no_retry_is_dispatched_after_a_first_dispatch_refusal() -> None:
    """A retryable sibling is not retried once the turn holds a refusal."""
    tool, _ = _widening_delegation()
    flaky = _Flaky("flaky")
    llm = gated_script_model(
        _turn(("delegate", {"subtask": "go"}), ("flaky", {"input": "f"})),
        _final("done"),
        model_name=MODEL,
    )
    agent = _agent(llm, tool, flaky, max_tool_retries=2)
    pres, _ = _tool_events(agent.events)
    with pytest.raises(CapabilityAttenuationError):
        asyncio.run(agent.arun("go"))
    assert flaky.runs == ["f"]
    assert len(pres) == 2


def test_a_refusal_first_seen_on_a_retry_stops_further_attempts() -> None:
    """A retry refused ends the retrying for every call of the turn; arun raises it."""
    flip = _RefusedOnRetry("flip")
    flaky = _Flaky("flaky")
    adapter = gated_adapter(
        _turn(("flip", {"input": "a"}), ("flaky", {"input": "b"})),
        _final("done"),
        model_name=MODEL,
    )
    llm = ChatModel(adapter)
    agent = _agent(llm, flip, flaky, max_tool_retries=2)
    pres, _ = _tool_events(agent.events)
    with pytest.raises(CapabilityAttenuationError, match="retry"):
        asyncio.run(agent.arun("go"))
    assert len(flip.runs) == 2 and len(flaky.runs) == 2
    assert len(pres) == 4
    assert len(adapter.requests) == 1
    assert not any(REFUSAL_TEXT in text for text in _inputs(adapter))
    assert REFUSAL_TEXT not in _memory_text(agent)


def test_security_refusal_reads_the_cause_by_exact_type() -> None:
    """Only a real CapabilityAttenuationError cause is a refusal."""

    class _Spoofed(Exception):
        @property  # type: ignore[misc]
        def __class__(self):  # type: ignore[override]
            return CapabilityAttenuationError

    def result(cause: object) -> ToolCallResult:
        error = ToolInvocationError("failed", tool_name="t")
        error.__cause__ = cause  # type: ignore[assignment]
        return ToolCallResult(
            tool_name="t",
            observation="failed",
            succeeded=False,
            side_effect=SideEffect.READ_ONLY,
            error=error,
        )

    refusal = CapabilityAttenuationError("refused")
    ok = ToolCallResult(
        tool_name="t",
        observation="ok",
        succeeded=True,
        side_effect=SideEffect.READ_ONLY,
        output=TextResult(result="ok"),
    )
    assert ok.security_refusal is None
    assert result(ValueError("other")).security_refusal is None
    assert result(_Spoofed()).security_refusal is None
    assert result(refusal).security_refusal is refusal


def test_a_nested_agent_without_a_manager_leaves_the_outer_external_count() -> None:
    """A sub-agent run inherits the enclosing manager and never resets its count."""
    outer_manager = BasicSecurityManager(external_call_ceiling=2)
    ext = _External("ext")

    class _Nested(_Recorded):
        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            inner_llm = gated_script_model(
                _react("final_answer", {"text": "inner"}), model_name=MODEL
            )
            registry = ToolRegistry()
            inner = SimpleAgent(
                llm=inner_llm,
                planner=ReActPlanner(inner_llm, registry),
                tool_executor=ToolExecutor(registry),
                memory=WorkingMemory(),
            )
            return TextResult(result=await inner.arun("go"))

    llm = gated_script_model(
        _turn(("ext", {"input": "1"})),
        _turn(("ext", {"input": "2"})),
        _turn(("nested", {"input": "n"})),
        _turn(("ext", {"input": "3"})),
        _final("done"),
        model_name=MODEL,
    )
    agent = _agent(llm, ext, _Nested("nested"), manager=outer_manager)
    _, posts = _tool_events(agent.events)
    assert asyncio.run(agent.arun("go")) == "done"
    assert ext.runs == ["1", "2"]
    assert outer_manager.get_external_tool_count() == 2
    third = [e for e in posts if e.tool_name == "ext"][-1]
    assert not third.succeeded
    assert third.error is not None
    assert isinstance(third.error.__cause__, BudgetExceededError)


class _MalformedBagManager(BasicSecurityManager):
    """A manager whose bag answer is not a CapabilityBag."""

    def get_capability_bag(self) -> Any:
        return {"tools": ["echo"]}


@pytest.mark.parametrize("where", ["enclosing", "own"])
def test_a_bag_answer_that_is_not_a_capability_bag_is_refused(where: str) -> None:
    """A malformed bag answer never reads as no bag, which would drop the ceiling."""
    echo = _Recorded("echo")
    adapter = gated_adapter(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    llm = ChatModel(adapter)
    if where == "enclosing":
        own = BasicSecurityManager(
            capability_bag=CapabilityBag.from_grants(tools=["echo"], models=[MODEL])
        )
        scope = security_manager_scope(_MalformedBagManager())
    else:
        own = _MalformedBagManager()
        scope = _scope("echo")
    agent = _agent(llm, echo, manager=own)
    with scope:
        with pytest.raises(ConfigurationError, match="_MalformedBagManager") as info:
            asyncio.run(agent.arun("hi"))
    assert "dict" in str(info.value)
    assert len(adapter.requests) == 0
    assert echo.runs == []


class _RaisingBagManager(BasicSecurityManager):
    """A manager whose bag read raises an exception that is not a fairlib error."""

    def get_capability_bag(self) -> Any:
        raise RuntimeError("bag store offline")


@pytest.mark.parametrize("manager", [_MalformedBagManager, _RaisingBagManager])
def test_a_bag_read_refusal_settles_every_batch_call_and_aexecute_raises_it_typed(
    manager: type,
) -> None:
    """A malformed or raising bag answer settles each call failed, never raising out of the batch."""
    echo = _Recorded("echo")
    executor = ToolExecutor(_registry(echo), manager())
    calls = [
        Action(tool_name="echo", tool_input={"input": "a"}),
        Action(tool_name="echo", tool_input={"input": "b"}),
    ]
    with _scope("echo"):
        results = asyncio.run(_swapped_batch(executor, calls))
        with pytest.raises(ConfigurationError, match=manager.__name__) as info:
            asyncio.run(_swapped_one(executor, "echo", {"input": "c"}))
    assert type(info.value) is ConfigurationError
    assert [r.succeeded for r in results] == [False, False]
    causes = [r.error.__cause__ if r.error is not None else None for r in results]
    assert all(type(cause) is ConfigurationError for cause in causes)
    assert causes[0] is not causes[1]
    if manager is _RaisingBagManager:
        assert all(type(c.__cause__) is RuntimeError for c in causes if c is not None)
        assert "bag store offline" in str(info.value)
    assert echo.runs == []


def test_a_snapshot_refusal_is_a_fresh_error_for_each_call_of_the_batch() -> None:
    """No refusal instance is shared between calls, so no traceback grows with the batch."""
    echo = _Recorded("echo")
    executor = ToolExecutor(_registry(echo), BasicSecurityManager())
    calls = [Action(tool_name="echo", tool_input={"input": str(n)}) for n in range(3)]
    with _scope("echo"):
        results = asyncio.run(_swapped_batch(executor, calls))
    refusals = [r.security_refusal for r in results]
    assert all(type(r) is CapabilityAttenuationError for r in refusals)
    assert len({id(r) for r in refusals}) == 3
    assert len({str(r) for r in refusals}) == 1
    assert all(r is not None and r.parent is not None for r in refusals)


@pytest.mark.parametrize("bag", [CapabilityBag(), None])
@pytest.mark.parametrize("manager", [_MalformedBagManager, _RaisingBagManager])
def test_build_worker_manager_reads_the_bag_answer_through_the_typed_reader(
    manager: type, bag: Any
) -> None:
    """The build path refuses a malformed or raising bag answer as the run path does."""
    tool = WorkerAgentTool(_EchoWorker(), name="helper", description="Helps.")
    with pytest.raises(ConfigurationError, match=manager.__name__) as info:
        build_worker_manager(
            gated_script_model(_final("done"), model_name=MODEL),
            [tool],
            capability_bag=bag,
            security_manager=manager(),
        )
    assert "get_capability_bag" in str(info.value)
    assert tool.parent_bag is None


@pytest.mark.parametrize("manager", [_MalformedBagManager, _RaisingBagManager])
def test_the_inherited_checks_and_the_model_check_read_the_bag_typed(
    manager: type,
) -> None:
    """Every inherited check, and the model check under a scope, refuses a bad answer typed."""
    from fairlib.core.security_context import enforce_model_capability_for_llm

    held = manager()
    for check in (
        lambda: held.check_tool_capability("echo"),
        lambda: held.check_path_capability("/tmp"),
        lambda: held.check_model_capability(MODEL),
        lambda: held.check_host_capability("example.invalid", 443),
    ):
        with pytest.raises(ConfigurationError, match=manager.__name__):
            check()
    with security_manager_scope(held):
        with pytest.raises(ConfigurationError, match=manager.__name__):
            enforce_model_capability_for_llm(
                gated_script_model(_final("done"), model_name=MODEL)
            )


def _bag_reads(source: str) -> List[int]:
    """Lines of source that name get_capability_bag as an attribute or as a string."""
    import ast

    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if (isinstance(node, ast.Attribute) and node.attr == "get_capability_bag")
        or (isinstance(node, ast.Constant) and node.value == "get_capability_bag")
    ]


def test_the_bag_read_guard_sees_a_call_an_alias_and_a_getattr() -> None:
    """A read by alias or by getattr is a read, not only a direct call."""
    assert _bag_reads("bag = manager.get_capability_bag()") == [1]
    assert _bag_reads("read = manager.get_capability_bag\nbag = read()") == [1]
    assert _bag_reads('bag = getattr(manager, "get_capability_bag")()') == [1]
    assert _bag_reads("def get_capability_bag(self):\n    return None") == []


def test_every_bag_read_in_fairlib_goes_through_the_typed_reader() -> None:
    """Only the reader itself, and the conformance suite that inspects raw answers, name get_capability_bag."""
    from pathlib import Path

    import fairlib

    root = Path(fairlib.__file__).parent
    allowed = {
        "core/security_context.py",
        "conformance/security_managers.py",
    }
    readers = [
        f"{relative}:{line}"
        for path in sorted(root.rglob("*.py"))
        if (relative := path.relative_to(root).as_posix()) not in allowed
        for line in _bag_reads(path.read_text(encoding="utf-8"))
    ]
    assert readers == []


class _TwoArgumentRefusal(ConfigurationError):
    """An adopter refusal whose constructor takes two arguments."""

    def __init__(self, store: str, code: int) -> None:
        super().__init__(f"{store} answered {code}")
        self.code = code


class _KeywordRefusal(ConfigurationError):
    """An adopter refusal whose constructor takes a keyword-only argument."""

    def __init__(self, message: str, *, store: str) -> None:
        super().__init__(message)
        self.store = store


class _NarrowerRefusal(CapabilityAttenuationError):
    """An adopter attenuation refusal whose constructor takes no message."""

    def __init__(self) -> None:
        super().__init__("store offline")


_READ_FAILURES = {
    "untyped": lambda: RuntimeError("store offline"),
    "two-argument": lambda: _TwoArgumentRefusal("store offline", 503),
    "keyword-only": lambda: _KeywordRefusal("store offline", store="primary"),
    "sandbox": lambda: SandboxUnavailableError(
        "store offline", required=IsolationLevel.ISOLATED
    ),
    "attenuation-subclass": lambda: _NarrowerRefusal(),
}


class _Egress(_Recorded):
    """A READ_ONLY tool that declares the one host it reaches."""

    network_egress = (("api.example.invalid", 443),)


class _StoreOfflineAnswer:
    """A bag answer that is not a CapabilityBag; the refusal names its type."""


# The bag read answers a value that is not a bag instead of raising.
_MALFORMED = "malformed"
# The text each failure puts in its refusal.
_FAILURE_TEXT = {failure: "store offline" for failure in _READ_FAILURES}
_FAILURE_TEXT[_MALFORMED] = "_StoreOfflineAnswer"


def _failing_read(read: int, failure: str) -> type:
    """A manager class whose bag read number read fails the named way."""

    class _FailingRead(BasicSecurityManager):
        reads = 0

        def get_capability_bag(self) -> Any:
            type(self).reads += 1
            if type(self).reads == read:
                if failure == _MALFORMED:
                    return _StoreOfflineAnswer()
                raise _READ_FAILURES[failure]()
            return super().get_capability_bag()

    return _FailingRead


@pytest.mark.parametrize("tool_type", [_Recorded, _Egress], ids=["plain", "egress"])
@pytest.mark.parametrize("failure", sorted([*_READ_FAILURES, _MALFORMED]))
def test_a_bag_read_that_fails_at_any_read_ends_the_run_before_the_model_sees_it(
    failure: str, tool_type: type
) -> None:
    """Whichever read of the run fails, arun raises it typed and no model input or memory holds it.

    No egress denial is reported for it either: a refused bag read is the
    manager's failure, not a host the dispatch decided.
    """
    from fairlib.core.events import NetworkEgressDeniedEvent

    marker = _FAILURE_TEXT[failure]

    def run(read: int) -> tuple:
        manager = _failing_read(read, failure)
        tool = tool_type("echo")
        adapter = gated_adapter(
            _turn(("echo", {"input": "x"})),
            _turn(("echo", {"input": "y"})),
            _final("done"),
            model_name=MODEL,
        )
        llm = ChatModel(adapter)
        bag = CapabilityBag.from_grants(
            tools=["echo"], models=[MODEL], hosts=["api.example.invalid:443"]
        )
        agent = _agent(llm, tool, manager=manager(capability_bag=bag))
        denials: List[NetworkEgressDeniedEvent] = []
        agent.events.subscribe(NetworkEgressDeniedEvent, denials.append)
        with security_manager_scope(BasicSecurityManager(capability_bag=bag)):
            try:
                answer: object = asyncio.run(agent.arun("hi"))
            except ConfigurationError as exc:
                answer = exc
        return answer, manager.reads, adapter, agent, denials

    answer, reads, _, _, _ = run(0)
    assert answer == "done"
    assert reads >= 7
    for read in range(1, reads + 1):
        answer, _, adapter, agent, denials = run(read)
        assert isinstance(answer, ConfigurationError), (read, answer)
        assert marker in str(answer), read
        assert not any(marker in text for text in _inputs(adapter)), read
        assert marker not in _memory_text(agent), read
        assert denials == [], read


@pytest.mark.parametrize(
    "failure", ["two-argument", "keyword-only", "sandbox", "attenuation-subclass"]
)
def test_an_adopter_refusal_is_the_cause_of_each_calls_own_typed_refusal(
    failure: str,
) -> None:
    """Each call's refusal is fresh and chained from the adopter's.

    An attenuation refusal of any type is rebuilt as an exact
    CapabilityAttenuationError, so a caller routing on that type sees it
    whichever read failed; any other is carried as a ConfigurationError.
    """
    expected = (
        CapabilityAttenuationError
        if failure == "attenuation-subclass"
        else ConfigurationError
    )
    raised: List[BaseException] = []

    class _Refusing(BasicSecurityManager):
        def get_capability_bag(self) -> Any:
            refusal = _READ_FAILURES[failure]()
            raised.append(refusal)
            raise refusal

    echo = _Recorded("echo")
    executor = ToolExecutor(_registry(echo), _Refusing())
    calls = [
        Action(tool_name="echo", tool_input={"input": "a"}),
        Action(tool_name="echo", tool_input={"input": "b"}),
    ]
    with _scope("echo"):
        results = asyncio.run(_swapped_batch(executor, calls))
        with pytest.raises(ConfigurationError) as info:
            asyncio.run(_swapped_one(executor, "echo", {"input": "c"}))
    refusals = [result.security_refusal for result in results]
    assert all(type(refusal) is expected for refusal in refusals)
    assert refusals[0] is not refusals[1]
    for refusal in refusals:
        assert refusal is not None and refusal.__cause__ is raised[0]
        assert "store offline" in str(refusal)
        if expected is ConfigurationError:
            assert type(raised[0]).__name__ in str(refusal)
    assert type(info.value) is expected
    assert info.value.__cause__ is raised[-1]
    assert echo.runs == []


def test_a_tools_own_configuration_error_reaches_the_model_as_an_observation() -> None:
    """Only a refused bag answer or an attenuation refusal ends the run; a tool's ConfigurationError does not."""

    class _Misconfigured(_Recorded):
        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            self.runs.append(tool_input.input)
            raise ConfigurationError("the tool's own setting is missing")

    tool = _Misconfigured("echo")
    adapter = gated_adapter(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    llm = ChatModel(adapter)
    agent = _agent(llm, tool)
    assert asyncio.run(agent.arun("hi")) == "done"
    assert tool.runs == ["x"]
    assert any("own setting is missing" in text for text in _inputs(adapter))


def test_security_refusal_reads_a_configuration_error_only_when_a_bag_read_raised_it() -> (
    None
):
    """A ConfigurationError cause is a refusal only when the typed bag reader raised it."""
    from fairlib.core.security_context import _bag_of

    def result(cause: BaseException) -> ToolCallResult:
        error = ToolInvocationError("failed", tool_name="t")
        error.__cause__ = cause
        return ToolCallResult(
            tool_name="t",
            observation="failed",
            succeeded=False,
            side_effect=SideEffect.READ_ONLY,
            error=error,
        )

    assert result(ConfigurationError("a tool setting")).security_refusal is None
    with pytest.raises(ConfigurationError) as read:
        _bag_of(_RaisingBagManager())
    assert result(read.value).security_refusal is read.value
    passed = _KeywordRefusal("store offline", store="primary")

    class _Passing(BasicSecurityManager):
        def get_capability_bag(self) -> Any:
            raise passed

    with pytest.raises(_KeywordRefusal):
        _bag_of(_Passing())
    assert result(passed).security_refusal is passed


@pytest.mark.parametrize(
    "raised",
    [
        CapabilityAttenuationError("narrower than asked"),
        _TwoArgumentRefusal("store offline", 503),
        MemoryError(),
        KeyboardInterrupt(),
    ],
    ids=["attenuation", "configuration-subclass", "memory", "interrupt"],
)
def test_the_bag_reader_passes_a_configuration_error_and_a_memory_error_unchanged(
    raised: BaseException,
) -> None:
    """A manager's own ConfigurationError, a MemoryError and a BaseException leave the reader as raised."""
    from fairlib.core.security_context import _bag_of

    class _Raising(BasicSecurityManager):
        def get_capability_bag(self) -> Any:
            raise raised

    with pytest.raises(BaseException) as caught:
        _bag_of(_Raising())
    assert caught.value is raised


def _bagged(*tools: str) -> BasicSecurityManager:
    return BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(tools=list(tools), models=[MODEL])
    )


def _bind_with_scope(manager: Any) -> None:
    with security_manager_scope(manager):
        pass


def _bind_with_set(manager: Any) -> None:
    from fairlib.core.security_context import (
        reset_security_manager,
        set_security_manager,
    )

    reset_security_manager(set_security_manager(manager))


_BINDERS = {"scope": _bind_with_scope, "set": _bind_with_set}


@pytest.mark.parametrize("binder", sorted(_BINDERS))
def test_the_seam_refuses_a_manager_wider_than_the_bound_bag(binder: str) -> None:
    """Binding a manager whose bag grants outside the bound one is refused, the binding unchanged."""
    from fairlib.core.security_context import current_security_manager

    enclosing = _bagged("echo")
    wider = _bagged("echo", "secret")
    with security_manager_scope(enclosing):
        with pytest.raises(CapabilityAttenuationError) as info:
            _BINDERS[binder](wider)
        assert current_security_manager() is enclosing
    assert type(info.value) is CapabilityAttenuationError
    assert info.value.parent == enclosing.get_capability_bag()
    assert info.value.requested == wider.get_capability_bag()
    text = str(info.value)
    assert "secret" in text
    assert "same name or tag" in text


@pytest.mark.parametrize("binder", sorted(_BINDERS))
@pytest.mark.parametrize(
    "unbagged", [BasicSecurityManager(), None], ids=["no-bag", "no-manager"]
)
def test_the_seam_refuses_an_unbagged_binding_under_a_bagged_one(
    binder: str, unbagged: Any
) -> None:
    """A manager with no bag, or no manager, would grant everything under a bag."""
    from fairlib.core.security_context import current_security_manager

    enclosing = _bagged("echo")
    with security_manager_scope(enclosing):
        with pytest.raises(CapabilityAttenuationError, match="no bag") as info:
            _BINDERS[binder](unbagged)
        assert current_security_manager() is enclosing
    assert info.value.requested is None


@pytest.mark.parametrize("binder", sorted(_BINDERS))
def test_the_seam_binds_a_narrower_manager_the_same_one_and_any_without_a_bagged_one(
    binder: str,
) -> None:
    """Narrower, the same manager, nothing bound, or a bound manager with no bag: each binds."""
    from fairlib.core.security_context import current_security_manager

    seen: List[Any] = []

    def bind(manager: Any) -> None:
        with security_manager_scope(manager):
            seen.append(current_security_manager())

    enclosing = _bagged("echo", "secret")
    narrower = _bagged("echo")
    with security_manager_scope(enclosing):
        _BINDERS[binder](narrower)
        _BINDERS[binder](enclosing)
        bind(narrower)
    for manager in (_bagged("anything"), BasicSecurityManager(), None):
        _BINDERS[binder](manager)
        with security_manager_scope(BasicSecurityManager()):
            _BINDERS[binder](manager)
    assert seen == [narrower]
    assert current_security_manager() is None


def test_the_seam_holds_the_same_manager_without_reading_its_bag() -> None:
    """Rebinding the manager already bound reads no bag."""
    reads: List[int] = []

    class _Counting(BasicSecurityManager):
        def get_capability_bag(self) -> Any:
            reads.append(1)
            return super().get_capability_bag()

    held = _Counting(capability_bag=CapabilityBag.from_grants(tools=["echo"]))
    with security_manager_scope(held):
        before = len(reads)
        _bind_with_scope(held)
        _bind_with_set(held)
    assert len(reads) == before


def test_a_refused_bag_read_at_the_seam_is_a_security_refusal() -> None:
    """A bag read the seam's hold makes is the typed reader's, so the refusal it raises is marked."""
    from fairlib.core.security_context import is_security_refusal

    with security_manager_scope(_RaisingBagManager()):
        with pytest.raises(ConfigurationError, match="_RaisingBagManager") as info:
            _bind_with_scope(_bagged("echo"))
    assert is_security_refusal(info.value)


_OTHER_ONLY = CapabilityBag.from_grants(tools=["other"], models=[MODEL])


class _PropertyBagManager(BasicSecurityManager):
    """A manager that exposes its bag as a property rather than a method."""

    @property
    def get_capability_bag(self) -> Any:  # type: ignore[override]
        return _OTHER_ONLY


def _attribute_bag_manager() -> BasicSecurityManager:
    """A manager whose get_capability_bag is an instance attribute holding a bag."""
    manager = BasicSecurityManager()
    manager.get_capability_bag = _OTHER_ONLY  # type: ignore[method-assign,assignment]
    return manager


@pytest.mark.parametrize(
    "make", [_PropertyBagManager, _attribute_bag_manager], ids=["property", "attribute"]
)
def test_a_bag_reader_that_is_not_callable_is_refused_and_the_tool_never_runs(
    make: Any,
) -> None:
    """A present get_capability_bag that is not callable is refused, never read as no bag."""
    from fairlib.core.security_context import _bag_of, is_security_refusal

    echo = _Recorded("echo")
    llm = gated_script_model(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    agent = _agent(llm, echo, manager=make())
    with pytest.raises(ConfigurationError, match="get_capability_bag") as info:
        asyncio.run(agent.arun("hi"))
    assert "CapabilityBag" in str(info.value)
    assert echo.runs == []
    with pytest.raises(ConfigurationError) as read:
        _bag_of(make())
    assert is_security_refusal(read.value)


def test_a_manager_without_a_bag_reader_still_carries_no_bag() -> None:
    """An absent get_capability_bag reads as no bag, as before any bag existed."""
    from fairlib.core.security_context import _bag_of

    class _Duck:
        pass

    assert _bag_of(_Duck()) is None  # type: ignore[arg-type]


_DISPATCH_METHODS = {
    "check_tool_capability": _Recorded,
    "compute_bounds_for": _Recorded,
    "check_external_tool_budget": _External,
    "record_external_tool_call": _External,
    "validate_network_egress": _Egress,
}


@pytest.mark.parametrize("method", sorted(_DISPATCH_METHODS))
@pytest.mark.parametrize("shape", ["property", "attribute"])
def test_a_dispatch_method_that_is_not_callable_ends_the_run_and_the_tool_never_runs(
    method: str, shape: str
) -> None:
    """A manager method the dispatch reads that is present but not callable is refused, never skipped."""
    # The grant check is the method under test in its own row, so only that
    # row leaves the tool ungranted; every other row grants it, so the
    # dispatch reaches the method.
    granted = ["other"] if method == "check_tool_capability" else ["echo"]
    bag = CapabilityBag.from_grants(
        tools=granted, models=[MODEL], hosts=["api.example.invalid:443"]
    )
    if shape == "property":
        manager_type = type(
            "_NotCallable", (BasicSecurityManager,), {method: property(lambda _: bag)}
        )
        manager = manager_type(capability_bag=bag)
    else:
        manager = BasicSecurityManager(capability_bag=bag)
        setattr(manager, method, bag)
    tool = _DISPATCH_METHODS[method]("echo")
    adapter = gated_adapter(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    llm = ChatModel(adapter)
    agent = _agent(llm, tool, manager=manager)
    with pytest.raises(ConfigurationError, match=method) as info:
        asyncio.run(agent.arun("hi"))
    assert "CapabilityBag" in str(info.value)
    assert tool.runs == []
    assert not any(method in text for text in _inputs(adapter))


def test_available_levels_that_is_not_callable_is_refused() -> None:
    """The levels a refusal reports are read by the same strict reader."""
    from fairlib.core.tool_executor import _levels_of

    manager = BasicSecurityManager()
    manager.available_levels = frozenset()  # type: ignore[method-assign,assignment]
    with pytest.raises(ConfigurationError, match="available_levels"):
        _levels_of(manager)


def test_the_refusal_registry_holds_no_entry_once_its_refusals_are_gone() -> None:
    """A recorded refusal leaves the registry when it is collected, so it never grows with the process."""
    import gc

    from fairlib.core import security_context

    gc.collect()
    before = len(security_context._SECURITY_REFUSALS)
    for _ in range(200):
        try:
            security_context._bag_of(_RaisingBagManager())
        except ConfigurationError:
            pass
    gc.collect()
    assert len(security_context._SECURITY_REFUSALS) <= before


class _HostReadRefused(BasicSecurityManager):
    """A manager whose bag read fails only while it checks a host."""

    checking_host = False

    def check_host_capability(self, host: str, port: int) -> None:
        self.checking_host = True
        try:
            super().check_host_capability(host, port)
        finally:
            self.checking_host = False

    def get_capability_bag(self) -> Any:
        if self.checking_host:
            raise RuntimeError("store offline")
        return super().get_capability_bag()


def test_a_refused_bag_read_at_the_egress_check_is_no_egress_denial(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The egress check passes a security refusal on: no denial event, no malformed-host log."""
    import logging

    from fairlib.core.events import NetworkEgressDeniedEvent

    bag = CapabilityBag.from_grants(
        tools=["echo"], models=[MODEL], hosts=["api.example.invalid:443"]
    )
    tool = _Egress("echo")
    llm = gated_script_model(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    agent = _agent(llm, tool, manager=_HostReadRefused(capability_bag=bag))
    denials: List[NetworkEgressDeniedEvent] = []
    agent.events.subscribe(NetworkEgressDeniedEvent, denials.append)
    with caplog.at_level(logging.WARNING, logger="fairlib"):
        with pytest.raises(ConfigurationError, match="store offline"):
            asyncio.run(agent.arun("hi"))
    assert denials == []
    assert not any("Malformed" in r.getMessage() for r in caplog.records)
    assert tool.runs == []


@pytest.mark.parametrize("read", ["snapshot", "dispatch"])
def test_an_attenuation_refusal_routes_as_one_whichever_read_failed(read: str) -> None:
    """The same adopter refusal reaches the caller as a CapabilityAttenuationError at either read."""
    raised: List[BaseException] = []

    class _Refusing(BasicSecurityManager):
        def get_capability_bag(self) -> Any:
            refusal = _NarrowerRefusal()
            raised.append(refusal)
            raise refusal

    echo = _Recorded("echo")
    executor = ToolExecutor(_registry(echo), _Refusing())
    call = [Action(tool_name="echo", tool_input={"input": "a"})]
    if read == "snapshot":
        with _scope("echo"):
            (result,) = asyncio.run(_swapped_batch(executor, call))
    else:
        (result,) = asyncio.run(dispatch_batch(executor, call))
    refusal = result.security_refusal
    assert isinstance(refusal, CapabilityAttenuationError)
    assert refusal is raised[0] or refusal.__cause__ is raised[0]
    assert echo.runs == []


def test_an_exact_attenuation_refusal_is_rebuilt_with_its_own_cause() -> None:
    """The per-call copy of an exact CapabilityAttenuationError keeps the cause it was raised from."""
    root = RuntimeError("store offline")
    parent = CapabilityBag.from_grants(tools=["echo"])

    class _Refusing(BasicSecurityManager):
        def get_capability_bag(self) -> Any:
            raise CapabilityAttenuationError("narrower", parent=parent) from root

    echo = _Recorded("echo")
    executor = ToolExecutor(_registry(echo), _Refusing())
    calls = [
        Action(tool_name="echo", tool_input={"input": "a"}),
        Action(tool_name="echo", tool_input={"input": "b"}),
    ]
    with _scope("echo"):
        results = asyncio.run(_swapped_batch(executor, calls))
    refusals = [result.security_refusal for result in results]
    assert all(type(r) is CapabilityAttenuationError for r in refusals)
    assert refusals[0] is not refusals[1]
    assert all(r is not None and r.__cause__ is root for r in refusals)
    assert all(r is not None and r.parent == parent for r in refusals)


class _BeginRunUnreadable(BasicSecurityManager):
    """A manager whose begin_run read raises, as a property over an offline store does."""

    @property
    def begin_run(self) -> Any:  # type: ignore[override]
        raise RuntimeError("hook store offline")


def _begin_run_not_callable() -> BasicSecurityManager:
    """A manager whose begin_run is an instance attribute holding a value."""
    manager = BasicSecurityManager()
    manager.begin_run = True  # type: ignore[method-assign,assignment]
    return manager


@pytest.mark.parametrize(
    "make",
    [_BeginRunUnreadable, _begin_run_not_callable],
    ids=["raising-read", "not-callable"],
)
def test_a_begin_run_that_cannot_be_read_as_a_method_ends_the_run_before_the_model(
    make: Any,
) -> None:
    """The run's start reads begin_run through the strict reader: refused typed, never skipped."""
    from fairlib.core.security_context import is_security_refusal

    echo = _Recorded("echo")
    adapter = gated_adapter(_final("done"), model_name=MODEL)
    llm = ChatModel(adapter)
    agent = _agent(llm, echo, manager=make())
    with pytest.raises(ConfigurationError, match="begin_run") as info:
        asyncio.run(agent.arun("hi"))
    assert is_security_refusal(info.value)
    if make is _BeginRunUnreadable:
        assert type(info.value.__cause__) is RuntimeError
        assert "hook store offline" in str(info.value)
    assert len(adapter.requests) == 0


def test_a_manager_that_reads_as_false_still_begins_its_run() -> None:
    """begin_run is called on the executor's own manager whatever its truth value."""
    begun: List[int] = []

    class _Empty(BasicSecurityManager):
        def __len__(self) -> int:
            return 0

        def begin_run(self) -> None:
            begun.append(1)
            super().begin_run()

    llm = gated_script_model(_final("done"), model_name=MODEL)
    agent = _agent(llm, _Recorded("echo"), manager=_Empty())
    assert asyncio.run(agent.arun("hi")) == "done"
    assert begun == [1]


class _FalsyScanRefusing(BasicSecurityManager):
    """A manager that reads as False and whose input scan refuses every input."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scanned: List[str] = []

    def __len__(self) -> int:
        return 0

    def validate_input(self, text: str) -> bool:
        self.scanned.append(text)
        return False


@pytest.mark.parametrize("bound", ["own", "enclosing"])
def test_a_manager_that_reads_as_false_still_scans_every_tool_input(bound: str) -> None:
    """The dispatch's input scan runs on the effective manager whatever its truth value."""
    manager = _FalsyScanRefusing(
        capability_bag=CapabilityBag.from_grants(tools=["echo"], models=[MODEL])
    )
    assert not manager
    echo = _Recorded("echo")
    llm = gated_script_model(
        _turn(("echo", {"input": "INJECTED PAYLOAD"})), _final("done"), model_name=MODEL
    )
    if bound == "own":
        asyncio.run(_agent(llm, echo, manager=manager).arun("hi"))
    else:
        with security_manager_scope(manager):
            asyncio.run(_agent(llm, echo).arun("hi"))
    assert len(manager.scanned) == 1
    assert "INJECTED PAYLOAD" in manager.scanned[0]
    assert echo.runs == []


def test_a_manager_without_begin_run_reads_as_not_offering_it() -> None:
    """A manager that holds no begin_run is read as not offering it."""

    class _NoBeginRun:
        def __getattribute__(self, name: str) -> Any:
            if name == "begin_run":
                raise AttributeError(name)
            return object.__getattribute__(self, name)

    from fairlib.core.security_context import _manager_method

    assert _manager_method(_NoBeginRun(), "begin_run") is None


# Names a security manager answers that fairlib reads by name; begin_run and
# get_external_tool_ceiling are read from managers that offer them.
_MANAGER_READ_EXTRA = frozenset({"begin_run", "get_external_tool_ceiling"})

# Reads by name of a manager method name that are not a read of a manager,
# each with the reason it is not; empty while there is none.
_NOT_A_MANAGER_READ: dict = {}

# String constants naming a manager method that are not a read of one, keyed
# by file, enclosing function and the string, each with the reason.
_NOT_A_MANAGER_NAME_READ = {
    f"conformance/security_managers.py:_check_nested_bounded_run_refused:{entry}": (
        "the label the nested-run check reports for an entry it calls directly"
    )
    for entry in (
        "run_bounded",
        "arun_bounded",
        "sandbox_code_execution",
        "asandbox_code_execution",
    )
}

# Names ending in _manager tested for truth that do not hold a security
# manager, keyed by file and name, each with the reason.
_NOT_A_SECURITY_MANAGER = {
    "core/tool_executor.py:duck_manager": (
        "a bool: whether the manager sits outside AbstractSecurityManager"
    ),
    "modules/agent/factory.py:for_multi_agent_manager": (
        "a bool: whether the export is for a multi-agent manager agent"
    ),
}


def _fairlib_sources() -> List[tuple]:
    """Each Python file under fairlib: (path relative to the package, source)."""
    from pathlib import Path

    import fairlib

    root = Path(fairlib.__file__).parent
    return [
        (path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
        for path in sorted(root.rglob("*.py"))
    ]


def _subclass_public_names(sources: List[tuple]) -> frozenset:
    """The public names defined by each class in sources that subclasses AbstractSecurityManager.

    A subclass is found by its base's name, through any chain of subclasses
    and any import alias of a base, so a new manager class anywhere in
    sources adds its public names without editing the test.
    """
    import ast

    trees = [ast.parse(source) for _, source in sources]
    bases = {"AbstractSecurityManager"}
    managers: List[Any] = []
    grew = True
    while grew:
        grew = False
        for tree in trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name in bases and alias.asname not in (None, *bases):
                            bases.add(alias.asname)
                            grew = True
                if not isinstance(node, ast.ClassDef) or node.name in bases:
                    continue
                named = {
                    base.id if isinstance(base, ast.Name) else base.attr
                    for base in node.bases
                    if isinstance(base, (ast.Name, ast.Attribute))
                }
                if named & bases:
                    bases.add(node.name)
                    managers.append(node)
                    grew = True
    names = set()
    for node in managers:
        for statement in node.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(statement.name)
            elif isinstance(statement, ast.Assign):
                names.update(
                    target.id
                    for target in statement.targets
                    if isinstance(target, ast.Name)
                )
            elif isinstance(statement, ast.AnnAssign) and isinstance(
                statement.target, ast.Name
            ):
                names.add(statement.target.id)
    return frozenset(name for name in names if not name.startswith("_"))


def _manager_method_names() -> frozenset:
    """Every public name a security manager answers that fairlib could read by name.

    The names AbstractSecurityManager defines over its whole MRO, the extra
    hooks, and the public names of fairlib's own subclasses of it. No name
    is excluded: a name that is also an ordinary string elsewhere in fairlib
    is reported, then allow-listed with its reason, never dropped from the set.
    """
    from fairlib.core.interfaces.security import AbstractSecurityManager

    names = {
        name
        for cls in AbstractSecurityManager.__mro__
        if cls is not object
        for name in vars(cls)
        if not name.startswith("_")
    }
    subclassed = _subclass_public_names(_fairlib_sources())
    return frozenset(names | _MANAGER_READ_EXTRA | subclassed)


def _enclosing_functions(tree: Any) -> dict:
    """Each node's outermost enclosing function name, keyed by the node's id."""
    import ast

    scopes: dict = {}
    for scope in ast.walk(tree):
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(scope):
                scopes.setdefault(id(inner), scope.name)
    return scopes


def _called_name(node: Any) -> Any:
    """The name a call's function is spelled with, or None for any other spelling."""
    import ast

    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _reads_by_name(source: str, names: frozenset) -> List[tuple]:
    """Each getattr, hasattr or getattr_static of a constant name in names: (line, function)."""
    import ast

    found = []
    tree = ast.parse(source)
    scopes = _enclosing_functions(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) < 2:
            continue
        if _called_name(node) not in ("getattr", "hasattr", "getattr_static"):
            continue
        name = node.args[1]
        if isinstance(name, ast.Constant) and name.value in names:
            found.append((node.lineno, scopes.get(id(node), "<module>")))
    return found


def _strings_naming(source: str, names: frozenset) -> List[tuple]:
    """Each string constant equal to a name in names: (line, function, string).

    A docstring is not a read, and the name argument of a _manager_method
    call is the strict reader's own read; neither is reported.
    """
    import ast

    tree = ast.parse(source)
    scopes = _enclosing_functions(tree)
    skipped = set()
    for node in ast.walk(tree):
        documented = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        if isinstance(node, documented) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skipped.add(id(first.value))
        if (
            isinstance(node, ast.Call)
            and _called_name(node) == "_manager_method"
            and len(node.args) >= 2
        ):
            skipped.add(id(node.args[1]))
    return [
        (node.lineno, scopes.get(id(node), "<module>"), node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value in names
        and id(node) not in skipped
    ]


def _is_manager_name(name: Any) -> bool:
    """Whether name is spelled the way fairlib names a security manager."""
    return isinstance(name, str) and (
        name in ("manager", "security_manager") or name.endswith("_manager")
    )


def _is_truth_call(func: Any) -> bool:
    """Whether func spells the builtin bool, operator.truth or operator.not_."""
    import ast

    if isinstance(func, ast.Name):
        return func.id == "bool"
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "operator"
        and func.attr in ("truth", "not_")
    )


def _manager_truth_tests(source: str) -> List[tuple]:
    """Each manager-named Name or Attribute tested for truth: (line, name).

    The tests seen are an if, a while, a conditional expression, an assert
    or a comprehension condition, an operand of and / or, the operand of
    not, and the first argument of a call to bool, operator.truth or
    operator.not_.
    """
    import ast

    tested = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            tested.append(node.test)
        elif isinstance(node, ast.BoolOp):
            tested.extend(node.values)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            tested.append(node.operand)
        elif isinstance(node, ast.comprehension):
            tested.extend(node.ifs)
        elif isinstance(node, ast.Call) and node.args and _is_truth_call(node.func):
            tested.append(node.args[0])
    found = []
    for operand in tested:
        if isinstance(operand, ast.Name):
            name = operand.id
        elif isinstance(operand, ast.Attribute):
            name = operand.attr
        else:
            continue
        if _is_manager_name(name):
            found.append((operand.lineno, name))
    return found


def test_the_manager_read_guard_sees_getattr_hasattr_and_getattr_static() -> None:
    """A read by getattr, hasattr or inspect.getattr_static of a manager method name is seen."""
    names = frozenset({"begin_run"})
    assert _reads_by_name('getattr(manager, "begin_run", None)', names) == [
        (1, "<module>")
    ]
    assert _reads_by_name('def f(m):\n    return hasattr(m, "begin_run")', names) == [
        (2, "f")
    ]
    assert _reads_by_name(
        'import inspect\ninspect.getattr_static(m, "begin_run", None)', names
    ) == [(2, "<module>")]
    assert _reads_by_name('getattr(manager, "other", None)', names) == []
    assert _reads_by_name("getattr(manager, name)", names) == []
    assert {"check_tool_capability", "get_capability_bag", "begin_run"} <= (
        _manager_method_names()
    )


def test_the_manager_read_guard_sees_a_manager_method_name_held_as_a_string() -> None:
    """A manager method name held as any string but the strict reader's argument is seen."""
    names = frozenset({"begin_run"})
    seen = [
        '_NAME = "begin_run"; getattr(m, _NAME, None)',
        'import operator; read = operator.attrgetter("begin_run")',
        'read = vars(m).get("begin_run")',
        'read = type(m).__dict__.get("begin_run")',
        'read = object.__getattribute__(m, "begin_run")',
        'read = m.__dict__["begin_run"]',
    ]
    for source in seen:
        assert _strings_naming(source, names) == [(1, "<module>", "begin_run")], source
    assert (
        _strings_naming('def f(m):\n    return _manager_method(m, "begin_run")', names)
        == []
    )
    assert (
        _strings_naming(
            'def f(m):\n    """begin_run"""\n    return getattr(m, "other")', names
        )
        == []
    )
    assert _strings_naming('def f(m):\n    return "begin_runs"', names) == []
    assert _strings_naming('def f(m):\n    return "begin_run"', names) == [
        (2, "f", "begin_run")
    ]


def test_the_manager_read_guard_derives_the_names_of_fairlibs_own_managers() -> None:
    """A public name of a fairlib subclass of the interface, at any depth or alias, is a name."""
    sources = [
        (
            "a.py",
            "from x import AbstractSecurityManager as Base\n"
            "class First(Base):\n"
            "    limit = 1\n"
            "    def first_hook(self): ...\n"
            "    def _private(self): ...\n",
        ),
        (
            "b.py",
            "import a\nclass Second(a.First):\n    async def second_hook(self): ...\n",
        ),
        ("c.py", "class Unrelated:\n    def other_hook(self): ...\n"),
    ]
    assert _subclass_public_names(sources) == {"limit", "first_hook", "second_hook"}
    assert {"get_external_tool_count", "set_external_tool_ceiling"} <= (
        _manager_method_names()
    )


def test_the_manager_read_guard_sees_a_manager_tested_for_truth() -> None:
    """A manager-named value tested for truth is seen in every boolean position."""
    seen = [
        "if manager:\n    pass",
        "while self.security_manager:\n    pass",
        "x = 1 if ambient_manager else 2",
        "ok = check and manager",
        "ok = manager or other",
        "missing = not self.manager",
        "assert security_manager",
        "kept = [m for m in items if manager]",
        "ok = bool(manager)",
        "ok = bool(self.security_manager)",
        "import operator\nok = operator.truth(manager)",
        "import operator\nok = operator.not_(ambient_manager)",
    ]
    for source in seen:
        assert len(_manager_truth_tests(source)) == 1, source
    unseen = [
        "if manager is not None:\n    pass",
        "if manager is None:\n    pass",
        "if managed:\n    pass",
        "if manager_count:\n    pass",
        "if manager.validate_input(text):\n    pass",
        "if bool(managed):\n    pass",
        "count = len(manager)",
        "import operator\nok = operator.truth(other)",
        "ok = self.bool(manager)",
        "ok = operator.attrgetter(manager)",
    ]
    for source in unseen:
        assert _manager_truth_tests(source) == [], source
    assert _manager_truth_tests("x = 1\nif self.worker_manager:\n    pass") == [
        (2, "worker_manager")
    ]


def test_every_manager_method_read_by_name_in_fairlib_goes_through_the_strict_reader() -> (
    None
):
    """Three shapes of a by-name or by-truth manager read are absent from fairlib.

    The scan checks exactly these, against every public name a security
    manager answers (see _manager_method_names):
    getattr, hasattr or getattr_static called with a constant manager method
    name, outside _manager_method itself; any string constant equal to a
    manager method name that is not a docstring or the name argument of a
    _manager_method call; and an if, while, conditional, assert or
    comprehension test, an and / or operand, a not operand, or the first
    argument of a call to bool, operator.truth or operator.not_, that is a
    Name or Attribute named manager, security_manager or ending in _manager.
    A direct attribute read of a manager, and a name built at run time, are
    outside the scan.
    """
    sources = _fairlib_sources()
    names = _manager_method_names()
    getattr_reads = [
        f"{relative}:{line} ({function})"
        for relative, source in sources
        for line, function in _reads_by_name(source, names)
        if not (
            relative == "core/security_context.py" and function == "_manager_method"
        )
        and f"{relative}:{function}" not in _NOT_A_MANAGER_READ
    ]
    string_reads = [
        f"{relative}:{line} ({function}) {value!r}"
        for relative, source in sources
        for line, function, value in _strings_naming(source, names)
        if f"{relative}:{function}:{value}" not in _NOT_A_MANAGER_NAME_READ
    ]
    truth_tests = [
        f"{relative}:{line} {name}"
        for relative, source in sources
        for line, name in _manager_truth_tests(source)
        if f"{relative}:{name}" not in _NOT_A_SECURITY_MANAGER
    ]
    assert {
        "getattr": getattr_reads,
        "string": string_reads,
        "truth": truth_tests,
    } == {"getattr": [], "string": [], "truth": []}


class _ProxyManager:
    """A manager outside the interface that forwards to a held manager, as a remote proxy does.

    Reading the failing name raises what failure raises; every other name is
    the held manager's. Nothing on the proxy or its type defines a manager
    method, so the strict reader sees each one only dynamically.
    """

    def __init__(self, held: BasicSecurityManager, failing: str, failure: Any) -> None:
        self._held = held
        self._failing = failing
        self._failure = failure

    def __getattr__(self, name: str) -> Any:
        if name == self._failing:
            raise self._failure(f"{name} backend down")
        return getattr(self._held, name)


def _raising_read_manager(method: str, shape: str, bag: CapabilityBag) -> Any:
    """A manager whose read of method fails the named way."""
    if shape.startswith("property"):
        failure = {
            "property-runtime": RuntimeError,
            "property-attribute": AttributeError,
            "property-memory": MemoryError,
        }[shape]

        def read(_: Any) -> Any:
            raise failure(f"{method} backend down")

        manager_type = type(
            "_RaisingRead", (BasicSecurityManager,), {method: property(read)}
        )
        return manager_type(capability_bag=bag)
    failure = {"getattr-runtime": RuntimeError, "getattr-attribute": AttributeError}[
        shape
    ]
    return _ProxyManager(BasicSecurityManager(capability_bag=bag), method, failure)


_RAISING_READ_CAUSE = {
    "property-runtime": RuntimeError,
    "property-attribute": AttributeError,
    "getattr-runtime": RuntimeError,
}


@pytest.mark.parametrize("method", ["get_capability_bag", "check_tool_capability"])
@pytest.mark.parametrize("shape", sorted(_RAISING_READ_CAUSE))
def test_a_manager_method_whose_read_raises_ends_the_run_typed_and_the_tool_never_runs(
    method: str, shape: str
) -> None:
    """A read that raises is refused, marked and chained, never read as an absent method."""
    from fairlib.core.security_context import is_security_refusal

    bag = CapabilityBag.from_grants(tools=["echo"], models=[MODEL])
    manager = _raising_read_manager(method, shape, bag)
    echo = _Recorded("echo")
    adapter = gated_adapter(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    llm = ChatModel(adapter)
    agent = _agent(llm, echo, manager=manager)
    # The enclosing bag makes the run's binding read the bag, so a bag read
    # that reads as absent is a wider binding, not a pass.
    with security_manager_scope(BasicSecurityManager(capability_bag=bag)):
        with pytest.raises(ConfigurationError, match=method) as info:
            asyncio.run(agent.arun("hi"))
    assert type(info.value) is ConfigurationError
    assert is_security_refusal(info.value)
    assert type(info.value.__cause__) is _RAISING_READ_CAUSE[shape]
    assert "backend down" in str(info.value)
    assert echo.runs == []
    assert not any("backend down" in text for text in _inputs(adapter))


@pytest.mark.parametrize("method", ["get_capability_bag", "check_tool_capability"])
def test_a_memory_error_from_a_manager_method_read_passes_as_raised(
    method: str,
) -> None:
    """A MemoryError from the read is never wrapped as a refusal."""
    from fairlib.core.security_context import _manager_method

    bag = CapabilityBag.from_grants(tools=["echo"], models=[MODEL])
    manager = _raising_read_manager(method, "property-memory", bag)
    with pytest.raises(MemoryError):
        _manager_method(manager, method)
    if method == "get_capability_bag":
        agent = _agent(
            gated_script_model(_final("done"), model_name=MODEL),
            _Recorded("echo"),
            manager=manager,
        )
        with security_manager_scope(BasicSecurityManager(capability_bag=bag)):
            with pytest.raises(MemoryError):
                asyncio.run(agent.arun("hi"))


@pytest.mark.parametrize("method", ["get_capability_bag", "check_tool_capability"])
def test_a_dynamic_read_that_raises_attribute_error_reads_as_absent(
    method: str,
) -> None:
    """A proxy that answers AttributeError for a name it does not hold does not offer it."""
    from fairlib.core.security_context import _manager_method

    bag = CapabilityBag.from_grants(tools=["echo"], models=[MODEL])
    manager = _raising_read_manager(method, "getattr-attribute", bag)
    assert _manager_method(manager, method) is None
    echo = _Recorded("echo")
    llm = gated_script_model(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    agent = _agent(llm, echo, manager=manager)
    assert asyncio.run(agent.arun("hi")) == "done"
    assert echo.runs == ["x"]


@pytest.mark.parametrize("binder", sorted(_BINDERS))
def test_the_seam_refusal_of_no_manager_names_no_security_manager(binder: str) -> None:
    """Binding None under a bag is refused naming no security manager, not a type."""
    with security_manager_scope(_bagged("echo")):
        with pytest.raises(CapabilityAttenuationError) as info:
            _BINDERS[binder](None)
    text = str(info.value)
    assert "(no security manager)" in text
    assert "NoneType" not in text


class _OwnAttenuationOnEgress(BasicSecurityManager):
    """A manager whose egress check raises an attenuation refusal of its own, unmarked."""

    def validate_network_egress(self, host: str, port: int) -> None:
        raise CapabilityAttenuationError("egress store narrower than the request")


def test_an_attenuation_refusal_the_egress_check_raises_is_no_egress_denial(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A manager's own CapabilityAttenuationError from the egress check ends the run as itself."""
    import logging

    from fairlib.core.events import NetworkEgressDeniedEvent

    bag = CapabilityBag.from_grants(
        tools=["echo"], models=[MODEL], hosts=["api.example.invalid:443"]
    )
    tool = _Egress("echo")
    adapter = gated_adapter(
        _turn(("echo", {"input": "x"})), _final("done"), model_name=MODEL
    )
    llm = ChatModel(adapter)
    agent = _agent(llm, tool, manager=_OwnAttenuationOnEgress(capability_bag=bag))
    denials: List[NetworkEgressDeniedEvent] = []
    agent.events.subscribe(NetworkEgressDeniedEvent, denials.append)
    with caplog.at_level(logging.WARNING, logger="fairlib"):
        with pytest.raises(CapabilityAttenuationError, match="egress store narrower"):
            asyncio.run(agent.arun("hi"))
    assert denials == []
    assert not any("Malformed" in r.getMessage() for r in caplog.records)
    assert tool.runs == []
    assert not any("egress store narrower" in text for text in _inputs(adapter))


_REQUESTED = CapabilityBag.from_grants(tools=["echo", "more"])


class _UnreadableParent(CapabilityAttenuationError):
    """An adopter attenuation refusal whose parent read raises."""

    failure: type = RuntimeError

    def __init__(self) -> None:
        super().__init__("store offline", requested=_REQUESTED)

    @property
    def parent(self) -> Any:  # type: ignore[override]
        raise type(self).failure("parent store offline")

    @parent.setter
    def parent(self, value: Any) -> None:
        pass


class _UnreadableRequested(CapabilityAttenuationError):
    """An adopter attenuation refusal whose requested read raises."""

    failure: type = RuntimeError

    def __init__(self) -> None:
        super().__init__("store offline", parent=_REQUESTED)

    @property
    def requested(self) -> Any:  # type: ignore[override]
        raise type(self).failure("requested store offline")

    @requested.setter
    def requested(self, value: Any) -> None:
        pass


class _ParentOutOfMemory(_UnreadableParent):
    failure = MemoryError


class _RequestedOutOfMemory(_UnreadableRequested):
    failure = MemoryError


@pytest.mark.parametrize("refusal_type", [_UnreadableParent, _UnreadableRequested])
def test_an_adopter_refusal_whose_field_read_raises_is_rebuilt_with_that_field_none(
    refusal_type: type,
) -> None:
    """The per-call copy reads each field defensively: a read that raises gives None."""
    raised: List[BaseException] = []

    class _Refusing(BasicSecurityManager):
        def get_capability_bag(self) -> Any:
            refusal = refusal_type()
            raised.append(refusal)
            raise refusal

    echo = _Recorded("echo")
    executor = ToolExecutor(_registry(echo), _Refusing())
    with _scope("echo"):
        (result,) = asyncio.run(
            _swapped_batch(
                executor, [Action(tool_name="echo", tool_input={"input": "a"})]
            )
        )
    refusal = result.security_refusal
    assert type(refusal) is CapabilityAttenuationError
    assert refusal.__cause__ is raised[0]
    if refusal_type is _UnreadableParent:
        assert refusal.parent is None
        assert refusal.requested == _REQUESTED
    else:
        assert refusal.parent == _REQUESTED
        assert refusal.requested is None
    assert echo.runs == []


@pytest.mark.parametrize("refusal_type", [_ParentOutOfMemory, _RequestedOutOfMemory])
def test_a_memory_error_reading_an_adopter_refusals_field_propagates(
    refusal_type: type,
) -> None:
    """Rebuilding the per-call copy never reads a MemoryError as a missing field."""
    from fairlib.core.tool_executor import _SecuritySnapshot

    snapshot = _SecuritySnapshot(manager=None, refusal=refusal_type())
    with pytest.raises(MemoryError):
        snapshot.fresh_refusal()
