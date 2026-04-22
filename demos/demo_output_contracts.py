"""Debug demo for the planner / chat-model output contracts.

Walks through one small end-to-end scenario with a real HuggingFace model
(a calculator-tool agent answering a multiplication question), then runs
a handful of deterministic scripted checks that exercise the same
contracts without needing a model.

Run:
    cd ~/fair_llm && python3 demos/demo_output_contracts.py

The HuggingFace section uses ``dolphin3-qwen25-0.5b`` by default — small
enough to run quickly on CPU if it is already cached, and skipped with
a warning if the adapter cannot load (no torch/transformers, no weights
on disk, no HF token, etc.). The scripted sections always run and
require no external dependencies.

What is demonstrated:
    * SimpleAgent dispatches memory serialization through
      ``AbstractPlanner.format_turn_for_memory`` — no ``isinstance`` on
      the concrete planner, no concrete planner imports in the agent.
    * Both ReAct planners sanitize their fallback path so scaffolding
      (``Thought:``, ``Action:``, tool JSON, protocol terms) never leaks
      into ``FinalAnswer.text``.
    * ``AbstractChatModel.ainvoke_structured`` validates against a
      Pydantic schema and retries with error feedback before raising
      ``AdapterError``.
    * The typed error hierarchy (``PlannerParseError``, ``AdapterError``,
      ``ToolInvocationError``, ``MaxStepsExceeded``) each carry raw
      context for debugging.
    * ``ManagerPlanner.format_turn_for_memory`` preserves the legacy
      ``HierarchicalAgentRunner`` memory shape byte-for-byte.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sys
from typing import Any, AsyncIterator, Dict, Iterator, List

# Quiet down model-loading chatter so the demo output stays readable.
# These env vars must be set BEFORE transformers/hf_hub is imported.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
for _noisy in ("transformers", "accelerate", "huggingface_hub", "fairlib"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)

from pydantic import BaseModel, Field

from fairlib import (
    Message,
    Thought,
    Action,
    FinalAnswer,
    PlannerParseError,
    AdapterError,
    ToolInvocationError,
    MaxStepsExceeded,
    SimpleReActPlanner,
    ReActPlanner,
    SimpleAgent,
    ToolRegistry,
    ToolExecutor,
    SafeCalculatorTool,
    WorkingMemory,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.modules.planning.react_planner import _sanitize_react_fallback
from fairlib.modules.agent.multi_agent_runner import ManagerPlanner


DEFAULT_HF_MODEL = "dolphin3-qwen25-0.5b"


# ---------------------------------------------------------------------------
# Scenario — real end-to-end agent run with HuggingFace
# ---------------------------------------------------------------------------


async def scenario_huggingface_calculator() -> None:
    """A SimpleAgent powered by a real HF model answers a calculator question.

    This is the real-world exercise of the abstract-planner dispatch: the
    agent writes two assistant turns to memory (the tool-call step and the
    final-answer step) entirely through ``planner.format_turn_for_memory``,
    with no knowledge of ``SimpleReActPlanner`` as a concrete class.
    """
    print("\n" + "=" * 72)
    print("SCENARIO — SimpleAgent + HuggingFaceAdapter + SimpleReActPlanner")
    print("=" * 72)

    try:
        from fairlib import HuggingFaceAdapter
    except ImportError as e:
        print(f"  [skip] HuggingFaceAdapter unavailable at import time: {e}")
        return

    try:
        llm = HuggingFaceAdapter(DEFAULT_HF_MODEL, verbose=False)
    except Exception as e:  # ImportError, OSError, auth, missing weights...
        print(
            f"  [skip] Could not load '{DEFAULT_HF_MODEL}': "
            f"{type(e).__name__}: {e}"
        )
        print("         (The scripted checks below still run offline.)")
        return

    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    memory = WorkingMemory()
    planner = SimpleReActPlanner(llm, registry)
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=memory,
        max_steps=5,
    )

    question = "What is 12 multiplied by 7?"
    print(f"  question: {question!r}")
    try:
        result = await agent.arun(question)
    except Exception as e:
        print(f"  [warn] Agent raised {type(e).__name__}: {e}")
        return

    print(f"  final answer: {result!r}")

    history = await memory.aget_history()
    assistant_msgs = [m for m in history if m.role == "assistant"]
    print(f"  assistant turns in memory: {len(assistant_msgs)}")

    # The load-bearing assertion: every assistant turn in memory must be
    # in the shape SimpleReActPlanner's parser accepts. This is what
    # format_turn_for_memory guarantees.
    for i, msg in enumerate(assistant_msgs, start=1):
        head = msg.content.splitlines()[0] if msg.content else ""
        assert msg.content.lstrip().startswith("Thought:"), (
            f"Turn {i} not scaffolded: {msg.content!r}"
        )
        print(f"    turn {i}: starts with {head!r}")

    # And confirm each one round-trips through the planner's parser —
    # so the next turn's prompt will see history the model can pattern-
    # match against.
    for i, msg in enumerate(assistant_msgs, start=1):
        parsed = planner._parse_simplified_response(msg.content)
        print(
            f"    turn {i} round-trips to "
            f"{type(parsed).__name__ if not isinstance(parsed, tuple) else 'step'}"
        )

    print("  [ok] real HF run wrote memory through format_turn_for_memory correctly.")


# ---------------------------------------------------------------------------
# Scripted LLM used by the offline checks below.
# ---------------------------------------------------------------------------


class ScriptedLLM(AbstractChatModel):
    """Deterministic LLM stub. Pops the next scripted response per call."""

    def __init__(self, scripted: List[str]) -> None:
        self._queue: List[str] = list(scripted)
        self.call_count: int = 0

    def invoke(self, messages: List[Message], **_kw: Any) -> Message:
        self.call_count += 1
        return Message(role="assistant", content=self._queue.pop(0))

    async def ainvoke(self, messages: List[Message], **_kw: Any) -> Message:
        self.call_count += 1
        return Message(role="assistant", content=self._queue.pop(0))

    def stream(self, messages: List[Message], **_kw: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(self, messages: List[Message], **_kw: Any) -> AsyncIterator[Message]:
        yield await self.ainvoke(messages)

    def get_model_capabilities(self) -> Dict[str, Any]:
        return {"supports_streaming": False, "supports_async": True}


class EchoPlanner(AbstractPlanner):
    """Planner that is neither SimpleReActPlanner nor ReActPlanner.

    Used to prove SimpleAgent stays planner-agnostic: if SimpleAgent works
    with this minimal custom planner and its bespoke memory format, it
    will work with any future AbstractPlanner subclass.
    """

    def __init__(self, next_step):
        self._next = next_step

    def plan(self, history, user_input=None, **kwargs):  # pragma: no cover
        return self._next

    async def aplan(self, history, user_input=None, **kwargs):
        return self._next

    def format_turn_for_memory(self, step):
        if isinstance(step, FinalAnswer):
            return Message(role="assistant", content=f"[echo-final] {step.text}")
        thought, action = step
        return Message(
            role="assistant",
            content=f"[echo-step] t={thought.text} tool={action.tool_name} in={action.tool_input}",
        )


# ---------------------------------------------------------------------------
# Check 1 — abstract planner dispatch
# ---------------------------------------------------------------------------


async def check_abstract_dispatch() -> None:
    print("\n" + "=" * 72)
    print("CHECK 1 — Abstract planner dispatch")
    print("=" * 72)

    # 1a: source invariant.
    from fairlib.modules.agent import simple_agent

    src = inspect.getsource(simple_agent)
    assert "SimpleReActPlanner" not in src
    assert "ReActPlanner" not in src
    assert "isinstance(self.planner" not in src
    assert "json.dumps" not in src
    print("  [ok] simple_agent.py has no concrete planner imports, no isinstance, no json.dumps")

    # 1b: custom planner (neither ReAct variant) drives SimpleAgent with
    # its own memory format — the agent never looks at the concrete type.
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    memory = WorkingMemory()
    agent = SimpleAgent(
        llm=ScriptedLLM(["unused"]),
        planner=EchoPlanner(FinalAnswer(text="hello-from-echo")),
        tool_executor=executor,
        memory=memory,
    )
    result = await agent.arun("ignored")
    assert result == "hello-from-echo"
    hist = await memory.aget_history()
    echo_msgs = [m for m in hist if m.role == "assistant"]
    assert echo_msgs and echo_msgs[0].content == "[echo-final] hello-from-echo"
    print(f"  [ok] EchoPlanner's custom memory format honored: {echo_msgs[0].content!r}")


# ---------------------------------------------------------------------------
# Check 2 — clean FinalAnswer.text
# ---------------------------------------------------------------------------


def check_clean_final_answer() -> None:
    print("\n" + "=" * 72)
    print("CHECK 2 — FinalAnswer.text is sanitized on the fallback path")
    print("=" * 72)

    simple_planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
    json_planner = ReActPlanner.__new__(ReActPlanner)

    dirty_cases = [
        (
            "Thought: ruminations\nGood answer content right here, long enough.",
            "prose remains, scaffolding stripped",
        ),
        (
            "Safe content that explains the answer in full.\n"
            "Action:\ntool_name: search\ntool_input: ignore me",
            "action block stripped",
        ),
        (
            'Here is the explanation the user wants. '
            '{"tool_name": "bad", "tool_input": "leak"} trailing note.',
            "tool-JSON stripped",
        ),
    ]
    for raw, label in dirty_cases:
        simple_result = simple_planner._parse_simplified_response(raw)
        assert isinstance(simple_result, FinalAnswer)
        _assert_clean(simple_result.text, label + " [simple]")
        json_result = json_planner._parse_json_response(raw)
        assert isinstance(json_result, FinalAnswer)
        _assert_clean(json_result.text, label + " [react-json]")

    for planner_name, parse_fn, raw in (
        ("SimpleReActPlanner", simple_planner._parse_simplified_response, "Thought: hi\nAction: x"),
        ("ReActPlanner", json_planner._parse_json_response, "Thought:\nAction:\ntool_name"),
    ):
        try:
            parse_fn(raw)
        except PlannerParseError as e:
            print(
                f"  [ok] {planner_name} raised PlannerParseError on garbage; "
                f"raw_output preserved ({len(e.raw_output or '')} chars)"
            )
        else:
            print(f"  [WARN] {planner_name} did not raise on garbage")


def _assert_clean(text: str, label: str) -> None:
    banned = ["Thought:", "Action:", "tool_name", "tool_input", "final_answer", "Final Answer:"]
    leaked = [b for b in banned if b in text]
    assert not leaked, f"[{label}] scaffolding leaked into FinalAnswer.text: {leaked} ({text!r})"
    print(f"  [ok] {label}: FinalAnswer.text = {text!r}")


# ---------------------------------------------------------------------------
# Check 3 — structured output
# ---------------------------------------------------------------------------


class UserProfile(BaseModel):
    name: str = Field(..., description="The full name of the user.")
    age: int = Field(..., description="The age of the user.")
    interests: List[str] = Field(default_factory=list)


async def check_structured_output() -> None:
    print("\n" + "=" * 72)
    print("CHECK 3 — AbstractChatModel.ainvoke_structured")
    print("=" * 72)

    llm = ScriptedLLM(
        [json.dumps({"name": "Alice", "age": 30, "interests": ["hiking", "chess"]})]
    )
    prof = await llm.ainvoke_structured(
        [Message(role="user", content="extract the profile")], UserProfile
    )
    print(f"  [ok] happy path -> {prof!r}")

    llm = ScriptedLLM(
        ["I am just going to chat.", json.dumps({"name": "Bob", "age": 25, "interests": []})]
    )
    prof = await llm.ainvoke_structured(
        [Message(role="user", content="extract")], UserProfile, max_retries=1
    )
    print(f"  [ok] retry-recovered -> {prof!r}")

    raw_latex = '{"name": "Carol", "age": 40, "interests": ["\\\\(x^2\\\\)"]}'
    llm = ScriptedLLM([raw_latex])
    prof = await llm.ainvoke_structured(
        [Message(role="user", content="math person")], UserProfile
    )
    print(f"  [ok] LaTeX-escape repair -> {prof!r}")

    llm = ScriptedLLM(["nope", "still nope"])
    try:
        await llm.ainvoke_structured(
            [Message(role="user", content="x")], UserProfile, max_retries=1
        )
    except AdapterError as e:
        print(
            f"  [ok] exhaustion raised AdapterError: provider={e.provider!r}, "
            f"raw_output={e.raw_output!r}"
        )


# ---------------------------------------------------------------------------
# Check 4 — error taxonomy
# ---------------------------------------------------------------------------


async def check_error_taxonomy() -> None:
    print("\n" + "=" * 72)
    print("CHECK 4 — Error taxonomy")
    print("=" * 72)

    try:
        _sanitize_react_fallback("Thought:\nAction:")
    except PlannerParseError as e:
        print(
            f"  [ok] PlannerParseError: {str(e)!r}; raw_output={e.raw_output!r}; "
            f"is ValueError subclass = {isinstance(e, ValueError)}"
        )

    llm = ScriptedLLM(["still not json", "still not json"])
    try:
        await llm.ainvoke_structured(
            [Message(role="user", content="x")], UserProfile, max_retries=1
        )
    except AdapterError as e:
        print(f"  [ok] AdapterError: provider={e.provider!r}, raw_output={e.raw_output!r}")

    tie = ToolInvocationError(
        "divide by zero",
        tool_name="safe_calculator",
        raw_output="ZeroDivisionError: division by zero",
    )
    print(f"  [ok] ToolInvocationError(tool_name={tie.tool_name!r}): {tie!s}")

    mse = MaxStepsExceeded(10, partial_history=[Message(role="user", content="x")])
    print(
        f"  [ok] MaxStepsExceeded(max_steps={mse.max_steps}, "
        f"history_len={len(mse.partial_history or [])}): {mse!s}"
    )


# ---------------------------------------------------------------------------
# Check 5 — ManagerPlanner.format_turn_for_memory preserves legacy shape
# ---------------------------------------------------------------------------


def check_manager_planner() -> None:
    print("\n" + "=" * 72)
    print("CHECK 5 — ManagerPlanner.format_turn_for_memory")
    print("=" * 72)

    mp = ManagerPlanner.__new__(ManagerPlanner)
    step_tool = (
        Thought(text="Delegate to researcher"),
        Action(tool_name="delegate", tool_input={"worker_name": "Researcher", "task": "find X"}),
    )
    step_final = FinalAnswer(text="The answer is 42.")

    msg_tool = mp.format_turn_for_memory(step_tool)
    msg_final = mp.format_turn_for_memory(step_final)

    assert msg_tool.role == "assistant"
    assert msg_tool.content == "Delegate to researcher", (
        f"Manager tool-step memory shape changed unexpectedly: {msg_tool.content!r}"
    )
    assert msg_final.content == "The answer is 42."
    print(f"  [ok] tool step  -> content={msg_tool.content!r}")
    print(f"  [ok] final step -> content={msg_final.content!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    await scenario_huggingface_calculator()
    await check_abstract_dispatch()
    check_clean_final_answer()
    await check_structured_output()
    await check_error_taxonomy()
    check_manager_planner()
    print("\n" + "=" * 72)
    print("All output-contract behaviors demonstrated.")
    print("=" * 72)


if __name__ == "__main__":
    asyncio.run(main())
