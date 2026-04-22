"""Debug demo for the P0 output-contracts changes.

Run:
    cd ~/fair_llm && python3 demos/demo_p0_output_contracts.py

What this exercises:

    Part A  Abstract planner dispatch — SimpleAgent drives both
            SimpleReActPlanner and ReActPlanner through the same loop
            with NO isinstance or concrete-class imports in SimpleAgent.

    Part B  Clean FinalAnswer.text — both ReAct planners sanitize their
            fallback path so scaffolding (Thought:, Action:, tool JSON,
            framework protocol terms) never reaches the caller.

    Part C  Structured output — AbstractChatModel.ainvoke_structured
            returns a validated Pydantic instance, with retry-on-failure
            feeding the error back to the model.

    Part D  Error taxonomy — PlannerParseError, AdapterError,
            ToolInvocationError, MaxStepsExceeded each carry the raw
            context needed for debugging.

Everything runs offline against a ScriptedLLM so the demo is
deterministic. No API keys required.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Iterator, List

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


# ---------------------------------------------------------------------------
# A scripted, offline LLM that plays back a queue of canned responses.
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


# A planner that is neither SimpleReActPlanner nor ReActPlanner; used only
# to prove SimpleAgent works with arbitrary AbstractPlanner subclasses.
class EchoPlanner(AbstractPlanner):
    """Returns whatever the caller pre-loaded. Round-trips its own memory shape.

    Matches the calling convention SimpleAgent uses today:
    `aplan(history, user_input)` with two positional arguments.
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
# Part A — abstract planner dispatch
# ---------------------------------------------------------------------------


async def part_a_abstract_dispatch() -> None:
    print("\n" + "=" * 72)
    print("PART A — Abstract planner dispatch")
    print("=" * 72)

    # A.1: SimpleAgent source must not mention any concrete planner class or
    # do isinstance on self.planner.
    from fairlib.modules.agent import simple_agent

    src = inspect.getsource(simple_agent)
    assert "SimpleReActPlanner" not in src, "SimpleAgent leaks SimpleReActPlanner"
    assert "ReActPlanner" not in src, "SimpleAgent leaks ReActPlanner"
    assert "isinstance(self.planner" not in src, "SimpleAgent still isinstance-checks planner"
    print("  [ok] simple_agent.py has no concrete planner imports, no isinstance(self.planner)")

    # A.2: Drive SimpleAgent with SimpleReActPlanner via scripted LLM.
    #       Turn 1: tool call (calculator). Turn 2: final answer.
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(registry)
    memory = WorkingMemory()

    scripted_simple = [
        # Turn 1: use the calculator for 40 + 2.
        "Thought: The user asked for 40+2. I will use the calculator.\n"
        "Action:\n"
        "tool_name: safe_calculator\n"
        "tool_input: 40 + 2",
        # Turn 2: wrap result into a final answer.
        "Thought: I have the result.\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: 40 + 2 equals 42.",
    ]
    simple_llm = ScriptedLLM(scripted_simple)
    simple_planner = SimpleReActPlanner(simple_llm, registry)
    simple_agent_inst = SimpleAgent(
        llm=simple_llm,
        planner=simple_planner,
        tool_executor=executor,
        memory=memory,
    )
    result_simple = await simple_agent_inst.arun("What is 40 plus 2?")
    print(f"  [ok] SimpleReActPlanner run returned: {result_simple!r}")

    # Inspect memory: the assistant turns should be in SimpleReActPlanner's
    # KV format (Thought:/Action:/tool_name:/tool_input:), not raw prose.
    hist = await memory.aget_history()
    assistant_msgs = [m for m in hist if m.role == "assistant"]
    for i, m in enumerate(assistant_msgs):
        assert m.content.lstrip().startswith("Thought:"), (
            f"SimpleReActPlanner assistant turn {i} lost its format: {m.content!r}"
        )
    print(
        f"  [ok] All {len(assistant_msgs)} assistant turns in memory preserve "
        "KV scaffolding (including the final-answer turn)."
    )

    # A.3: Swap to ReActPlanner — same SimpleAgent class, same agent assembly.
    memory2 = WorkingMemory()
    scripted_json = [
        # Turn 1: use the calculator via JSON.
        json.dumps(
            {
                "thought": "Need to compute 40+2.",
                "action": {"tool_name": "safe_calculator", "tool_input": "40 + 2"},
            }
        ),
        # Turn 2: final answer via JSON.
        json.dumps(
            {
                "thought": "Got the result from the tool.",
                "action": {"tool_name": "final_answer", "tool_input": "40 + 2 equals 42."},
            }
        ),
    ]
    json_llm = ScriptedLLM(scripted_json)
    json_planner = ReActPlanner(json_llm, registry)
    json_agent = SimpleAgent(
        llm=json_llm,
        planner=json_planner,
        tool_executor=executor,
        memory=memory2,
    )
    result_json = await json_agent.arun("What is 40 plus 2?")
    print(f"  [ok] ReActPlanner run returned: {result_json!r}")

    hist2 = await memory2.aget_history()
    assistant_msgs2 = [m for m in hist2 if m.role == "assistant"]
    for i, m in enumerate(assistant_msgs2):
        # JSON planner memory: should be parseable JSON with thought + action.
        payload = json.loads(m.content)
        assert "thought" in payload and "action" in payload, (
            f"ReActPlanner assistant turn {i} lost JSON shape: {m.content!r}"
        )
    print(
        f"  [ok] All {len(assistant_msgs2)} assistant turns in memory round-trip as JSON."
    )

    # A.4: Drive SimpleAgent with a planner neither planner class — the
    # EchoPlanner — to prove no concrete coupling anywhere in the agent.
    memory3 = WorkingMemory()
    echo_planner = EchoPlanner(FinalAnswer(text="hello-from-echo"))
    # EchoPlanner has no LLM; provide a dummy one.
    dummy_llm = ScriptedLLM(["unused"])
    echo_agent = SimpleAgent(
        llm=dummy_llm,
        planner=echo_planner,
        tool_executor=executor,
        memory=memory3,
    )
    result_echo = await echo_agent.arun("ignored")
    print(f"  [ok] EchoPlanner (arbitrary AbstractPlanner subclass) returned: {result_echo!r}")
    hist3 = await memory3.aget_history()
    echo_msgs = [m for m in hist3 if m.role == "assistant"]
    assert echo_msgs and echo_msgs[0].content == "[echo-final] hello-from-echo", (
        f"EchoPlanner memory format was overridden by the agent: {echo_msgs}"
    )
    print("  [ok] EchoPlanner's custom memory format was honored — SimpleAgent is planner-agnostic.")


# ---------------------------------------------------------------------------
# Part B — clean FinalAnswer.text
# ---------------------------------------------------------------------------


async def part_b_clean_final_answer() -> None:
    print("\n" + "=" * 72)
    print("PART B — Clean FinalAnswer.text (fallback sanitization)")
    print("=" * 72)

    simple_planner = SimpleReActPlanner.__new__(SimpleReActPlanner)  # no __init__
    json_planner = ReActPlanner.__new__(ReActPlanner)

    dirty_cases = [
        # Plain scaffolding — should be sanitized to just the prose.
        (
            "Thought: ruminations\nGood answer content right here, long enough.",
            "prose remains, scaffolding stripped",
        ),
        # Action block present — everything after Action: should vanish.
        (
            "Safe content that explains the answer in full.\n"
            "Action:\ntool_name: search\ntool_input: ignore me",
            "action block stripped",
        ),
        # Tool JSON blob buried mid-response.
        (
            "Here is the explanation the user wants. "
            "{\"tool_name\": \"bad\", \"tool_input\": \"leak\"} "
            "trailing note.",
            "tool-JSON stripped",
        ),
    ]
    for raw, label in dirty_cases:
        # SimpleReActPlanner path
        simple_result = simple_planner._parse_simplified_response(raw)
        assert isinstance(simple_result, FinalAnswer)
        _assert_clean(simple_result.text, label + " [simple]")
        # ReActPlanner path (raw is not valid JSON, triggers fallback)
        json_result = json_planner._parse_json_response(raw)
        assert isinstance(json_result, FinalAnswer)
        _assert_clean(json_result.text, label + " [react-json]")

    # Garbage input below sanitizer floor should raise PlannerParseError
    # (not return a FinalAnswer) — both planners.
    for planner_name, parse_fn, raw in (
        ("SimpleReActPlanner", simple_planner._parse_simplified_response, "Thought: hi\nAction: x"),
        ("ReActPlanner", json_planner._parse_json_response, "Thought:\nAction:\ntool_name"),
    ):
        try:
            out = parse_fn(raw)
        except PlannerParseError as e:
            print(
                f"  [ok] {planner_name} raised PlannerParseError on garbage; "
                f"raw_output preserved ({len(e.raw_output or '')} chars)"
            )
        else:
            print(f"  [WARN] {planner_name} did not raise on garbage, got: {out!r}")

    # Direct sanitizer exercise — shows what the helper protects against.
    clean = _sanitize_react_fallback(
        "Thought: foo\nClean, non-scaffolded answer content here."
    )
    print(f"  [ok] _sanitize_react_fallback extracts clean text: {clean!r}")


def _assert_clean(text: str, label: str) -> None:
    banned = ["Thought:", "Action:", "tool_name", "tool_input", "final_answer", "Final Answer:"]
    leaked = [b for b in banned if b in text]
    assert not leaked, f"[{label}] scaffolding leaked into FinalAnswer.text: {leaked} ({text!r})"
    print(f"  [ok] {label}: FinalAnswer.text = {text!r}")


# ---------------------------------------------------------------------------
# Part C — structured output
# ---------------------------------------------------------------------------


class UserProfile(BaseModel):
    name: str = Field(..., description="The full name of the user.")
    age: int = Field(..., description="The age of the user.")
    interests: List[str] = Field(default_factory=list)


async def part_c_structured_output() -> None:
    print("\n" + "=" * 72)
    print("PART C — AbstractChatModel.ainvoke_structured")
    print("=" * 72)

    # C.1: Happy path — valid JSON on first try.
    llm = ScriptedLLM(
        [json.dumps({"name": "Alice", "age": 30, "interests": ["hiking", "chess"]})]
    )
    prof = await llm.ainvoke_structured(
        [Message(role="user", content="extract the profile")], UserProfile
    )
    print(f"  [ok] happy path -> {prof!r}")
    assert prof.name == "Alice" and prof.age == 30

    # C.2: Retry path — first response is garbage, second is valid.
    llm = ScriptedLLM(
        [
            "I am just going to chat.",
            json.dumps({"name": "Bob", "age": 25, "interests": []}),
        ]
    )
    prof = await llm.ainvoke_structured(
        [Message(role="user", content="extract")],
        UserProfile,
        max_retries=1,
    )
    print(f"  [ok] retry-recovered -> {prof!r}")

    # C.3: LaTeX-heavy JSON — safe_json_loads repairs invalid escapes.
    raw_latex = '{"name": "Carol", "age": 40, "interests": ["\\\\(x^2\\\\)"]}'
    llm = ScriptedLLM([raw_latex])
    prof = await llm.ainvoke_structured(
        [Message(role="user", content="math person")], UserProfile
    )
    print(f"  [ok] LaTeX-escape repair -> {prof!r}")

    # C.4: Exhaustion raises AdapterError with raw_output + provider.
    llm = ScriptedLLM(["nope", "still nope"])
    try:
        await llm.ainvoke_structured(
            [Message(role="user", content="x")], UserProfile, max_retries=1
        )
    except AdapterError as e:
        print(
            f"  [ok] exhaustion raised AdapterError: provider={e.provider!r}, "
            f"raw_output={e.raw_output!r}, message={e!s}"
        )


# ---------------------------------------------------------------------------
# Part D — error taxonomy
# ---------------------------------------------------------------------------


async def part_d_error_taxonomy() -> None:
    print("\n" + "=" * 72)
    print("PART D — Error taxonomy")
    print("=" * 72)

    # D.1: PlannerParseError carries raw_output.
    try:
        _sanitize_react_fallback("Thought:\nAction:")  # nothing left after strip
    except PlannerParseError as e:
        print(
            f"  [ok] PlannerParseError: {str(e)!r}; raw_output={e.raw_output!r}; "
            f"is ValueError subclass = {isinstance(e, ValueError)}"
        )

    # D.2: AdapterError from structured output path.
    llm = ScriptedLLM(["still not json", "still not json"])
    try:
        await llm.ainvoke_structured(
            [Message(role="user", content="x")], UserProfile, max_retries=1
        )
    except AdapterError as e:
        print(
            f"  [ok] AdapterError: provider={e.provider!r}, "
            f"raw_output={e.raw_output!r}, message={e!s}"
        )

    # D.3: ToolInvocationError — synthesize directly (the agent does not raise
    # these today; this confirms the type is available and carries context).
    tie = ToolInvocationError(
        "divide by zero",
        tool_name="safe_calculator",
        raw_output="ZeroDivisionError: division by zero",
    )
    print(
        f"  [ok] ToolInvocationError(tool_name={tie.tool_name!r}, "
        f"raw_output={tie.raw_output!r}): {tie!s}"
    )

    # D.4: MaxStepsExceeded — carries partial history for resumption.
    mse = MaxStepsExceeded(10, partial_history=[Message(role="user", content="x")])
    print(
        f"  [ok] MaxStepsExceeded(max_steps={mse.max_steps}, "
        f"history_len={len(mse.partial_history or [])}): {mse!s}"
    )


# ---------------------------------------------------------------------------
# Manager planner sanity check — ensures the abstract contract holds for the
# third concrete subclass even though it is driven by HierarchicalAgentRunner,
# not SimpleAgent.
# ---------------------------------------------------------------------------


def part_e_manager_planner() -> None:
    print("\n" + "=" * 72)
    print("PART E — ManagerPlanner.format_turn_for_memory")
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
    assert msg_final.role == "assistant"
    assert msg_final.content == "The answer is 42."

    print(f"  [ok] tool step  -> role={msg_tool.role!r}, content={msg_tool.content!r}")
    print(f"  [ok] final step -> role={msg_final.role!r}, content={msg_final.content!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    await part_a_abstract_dispatch()
    await part_b_clean_final_answer()
    await part_c_structured_output()
    await part_d_error_taxonomy()
    part_e_manager_planner()
    print("\n" + "=" * 72)
    print("All P0 output-contract behaviors demonstrated.")
    print("=" * 72)


if __name__ == "__main__":
    asyncio.run(main())
