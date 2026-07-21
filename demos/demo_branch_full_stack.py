# demo_branch_full_stack.py

"""
Full-stack exercise of the batch-only-planners branch (task 9.9 plus the
merged verifier #120 and lifecycle hooks #123).

One script, five acts, one real local model. It walks the whole merged
agent loop from the bottom up so a failure localizes to a layer:

  Act 1  Batch-of-one          - a single-tool agent runs through the one
                                 dispatch path; assert one observation and
                                 call_index 0.
  Act 2  Side-effect scheduler - a real batch of real tools through the
                                 executor; assert READ_ONLY calls group
                                 parallel, EXTERNAL runs as a barrier,
                                 results stay in original order.
  Act 3  The novel combination - a pre-tool hook, a post-tool hook, AND a
                                 verifier active on the SAME turn (never ran
                                 together before this merge); assert the
                                 verifier sees the hook-modified observation
                                 and both event kinds fire.
  Act 4  Loop guard            - a verifier that always rejects trips the
                                 consecutive-error guard (the accounting bug
                                 fought through the #123 review rounds);
                                 assert LoopGuardTrippedEvent fires.
  Act 5  Workers-as-tools      - build_worker_manager fans out to two
                                 workers; assert delegations dispatched.

Everything is REAL: a real local model drives every agent run, real tools
run, the real executor schedules. The deterministic assertions (scheduler
grouping, guard trip, hook-then-verifier ordering) depend on hook/verifier
configs that fire deterministically or on direct executor calls, not on
model smarts, so the demo is both real and repeatable.

This exercises ONLY the current branch surface. It deliberately does not
touch PR #124's additions (EXTERNAL_READ, max_parse_retries,
ToolInvocationError.classify, the egress seam, AbstractTool.invoke) - those
are not merged.

Requirements: a local HuggingFace model (transformers; a GPU is
recommended). The first run may download weights. Set FAIR_LLM_DEMO_MODEL
to override the default.

Run:
    python demos/demo_branch_full_stack.py
"""

import asyncio
import os

from pydantic import BaseModel

from fairlib import (
    ActionVerificationEvent,
    AgentEventBus,
    CallableActionVerifier,
    CallableLifecycleHooks,
    HookResult,
    HuggingFaceAdapter,
    GuardType,
    LifecycleHookEvent,
    LoopGuardTrippedEvent,
    PostToolHookContext,
    PreToolHookContext,
    ReActPlanner,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    VerificationContext,
    VerificationResult,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
)

# These tool-extension primitives are not yet top-level exports on this
# branch (that is PR #124's issue #2). Import them from their current home.
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action

# Act 5's manager rides MultiActionReActPlanner's strict multi-action JSON
# contract, which a tiny model cannot hit reliably (capstone friction #7).
# Default to the same 7B instruct model the other multi-agent demos use so
# all five acts run on one model; override with FAIR_LLM_DEMO_MODEL.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")


# ---------------------------------------------------------------------------
# Small real tools so Act 2 can show every side-effect class in one batch.
# Each is a genuine AbstractTool: real input schema, real acall, real output.
# ---------------------------------------------------------------------------
class TextIn(BaseModel):
    text: str


class WordCountTool(AbstractTool):
    name = "word_count"
    description = "Count the words in the given text."
    input_schema = TextIn
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY  # pure compute, parallel-safe

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        return TextResult(result=str(len(tool_input.text.split())))


class ShoutTool(AbstractTool):
    name = "shout"
    description = "Uppercase the given text."
    input_schema = TextIn
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY  # pure compute, parallel-safe

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        return TextResult(result=tool_input.text.upper())


class SensorReadTool(AbstractTool):
    """An opaque read: the value is knowable ONLY by calling the tool, so a
    model of any size must dispatch it rather than answer from its own
    knowledge. This is what makes the model-driven acts reliable regardless
    of how smart the model is."""

    name = "sensor_read"
    description = (
        "Read the current value from the hardware sensor. The reading is "
        "available ONLY through this tool - you cannot know it otherwise."
    )
    input_schema = TextIn  # reuse: text carries the sensor id
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, reading: str = "sensor-7 reads 42.7 units") -> None:
        self._reading = reading

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        return TextResult(result=self._reading)


class LedgerAppendTool(AbstractTool):
    name = "ledger_append"
    description = "Append a line to an in-memory ledger (a mutating effect)."
    input_schema = TextIn
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL  # sequential barrier, never overlapped

    def __init__(self) -> None:
        self._ledger: list[str] = []

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        self._ledger.append(tool_input.text)
        return TextResult(result=f"ledger now has {len(self._ledger)} line(s)")


def _banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(f"  {title}")
    print("=" * 68)


def _check(label: str, ok: bool) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        raise AssertionError(label)


# ---------------------------------------------------------------------------
# Act 1 - batch-of-one: a single-tool agent runs through the one dispatch
# path. A single action is a batch of one on this branch.
# ---------------------------------------------------------------------------
async def act1_batch_of_one(llm) -> None:
    _banner("Act 1: batch-of-one (single tool through the unified dispatch)")
    bus = AgentEventBus()
    posts: list[ToolCallPostEvent] = []
    bus.subscribe(ToolCallPostEvent, posts.append)

    registry = ToolRegistry()
    registry.register_tool(SensorReadTool())
    agent = SimpleAgent(
        llm=llm,
        planner=SimpleReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, events=bus),
        memory=WorkingMemory(),
        events=bus,
        max_steps=5,
    )
    answer = await agent.arun(
        "What does sensor 'main' currently read? Use the sensor_read tool; "
        "you cannot know the value without it."
    )
    print(f"  agent answer: {answer!r}")
    sensor_posts = [p for p in posts if p.tool_name == "sensor_read"]
    _check("a sensor_read call was dispatched", len(sensor_posts) >= 1)
    _check(
        "single-action turn carried call_index 0",
        all(p.call_index == 0 for p in sensor_posts),
    )


# ---------------------------------------------------------------------------
# Act 2 - the side-effect scheduler, exercised directly on the real executor
# with a real batch of real tools. No model here: scheduling is the
# executor's job, and feeding it a real batch is the honest unit exercise.
# ---------------------------------------------------------------------------
async def act2_scheduler() -> None:
    _banner("Act 2: side-effect-aware batch scheduler")
    bus = AgentEventBus()
    scheduled: list[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)

    registry = ToolRegistry()
    registry.register_tool(WordCountTool())
    registry.register_tool(ShoutTool())
    registry.register_tool(LedgerAppendTool())
    executor = ToolExecutor(registry, events=bus)

    # Two READ_ONLY reads then one EXTERNAL mutate, in one turn.
    batch = [
        Action(tool_name="word_count", tool_input={"text": "one two three"}),
        Action(tool_name="shout", tool_input={"text": "hi there"}),
        Action(tool_name="ledger_append", tool_input={"text": "audit entry"}),
    ]
    results = await executor.aexecute_batch(batch, step=0)

    print("  scheduling groups:")
    for ev in scheduled:
        for i, g in enumerate(ev.groups):
            how = "PARALLEL" if g.parallel else "sequential"
            print(f"    group {i}: {how:11} [{g.side_effect.value}] {list(g.tool_names)}")

    _check("results returned 1:1 with the batch", len(results) == 3)
    _check(
        "results are in original call order",
        [r.tool_name for r in results]
        == ["word_count", "shout", "ledger_append"],
    )
    groups = [g for ev in scheduled for g in ev.groups]
    ro_parallel = any(
        g.parallel and set(g.tool_names) == {"word_count", "shout"} for g in groups
    )
    ext_barrier = any(
        (not g.parallel) and "ledger_append" in g.tool_names for g in groups
    )
    _check("the two READ_ONLY reads formed one parallel group", ro_parallel)
    _check("the EXTERNAL mutate ran as a sequential barrier", ext_barrier)
    _check(
        "the word_count read produced the right answer",
        results[0].observation.strip() == "3",
    )


# ---------------------------------------------------------------------------
# Act 3 - the novel combination: a pre-tool hook, a post-tool hook, and a
# verifier all active on the same turn. This is the interaction the merge
# created; neither #120 nor #123 ran it before.
# ---------------------------------------------------------------------------
async def act3_hooks_and_verifier(llm) -> None:
    _banner("Act 3: lifecycle hooks + verifier on the same loop")
    bus = AgentEventBus()
    hook_events: list[LifecycleHookEvent] = []
    verify_events: list[ActionVerificationEvent] = []
    tool_posts: list[ToolCallPostEvent] = []
    verifier_saw: list[str] = []
    bus.subscribe(LifecycleHookEvent, hook_events.append)
    bus.subscribe(ActionVerificationEvent, verify_events.append)
    bus.subscribe(ToolCallPostEvent, tool_posts.append)

    async def observe_pre_tool(ctx: PreToolHookContext) -> HookResult:
        # A pass-through pre-tool hook: it fires a PROCEED LifecycleHookEvent
        # (proving the pre-tool point runs) without vetoing, so it never
        # induces a failed outcome that would starve the verifier.
        return HookResult.proceed_default()

    async def audit_label(ctx: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation(
            f"[audited] {ctx.observation}", reason="append audit label"
        )

    async def verify(ctx: VerificationContext) -> VerificationResult:
        # Record what the verifier actually receives, then approve.
        verifier_saw.append(ctx.observation)
        return VerificationResult.approve()

    registry = ToolRegistry()
    registry.register_tool(SensorReadTool())
    agent = SimpleAgent(
        llm=llm,
        planner=SimpleReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, events=bus),
        memory=WorkingMemory(),
        events=bus,
        lifecycle_hooks=CallableLifecycleHooks(
            pre_tool=observe_pre_tool, post_tool=audit_label
        ),
        action_verifier=CallableActionVerifier(verify),
        max_steps=5,
    )
    # An opaque read the model cannot answer from its own knowledge, so it
    # must dispatch the tool regardless of how capable the model is.
    answer = await agent.arun(
        "What does sensor 'main' read? Use the sensor_read tool; you cannot "
        "know the value without it."
    )
    print(f"  agent answer: {answer!r}")
    successful_posts = [p for p in tool_posts if p.succeeded]
    print(
        f"  hook events: {len(hook_events)}  successful tool calls: "
        f"{len(successful_posts)}  verify events: {len(verify_events)}"
    )

    _check("lifecycle hook events fired", len(hook_events) >= 1)
    _check("the model made a successful tool call", len(successful_posts) >= 1)
    # The merge's invariant: the verifier runs exactly once per successful,
    # hook-adjusted outcome. A hook present must not starve or double-run it.
    _check(
        "verifier ran exactly once per successful tool call (hook coexistence)",
        len(verify_events) == len(successful_posts),
    )
    _check(
        "the verifier saw the POST-TOOL-HOOK-modified observation",
        any(o.startswith("[audited]") for o in verifier_saw),
    )


# ---------------------------------------------------------------------------
# Act 4 - loop guards: a verifier that always rejects must trip the
# consecutive-error guard. This is exactly the accounting that was broken and
# fixed across the #123 review rounds; proving it here proves the merged loop
# folds verification rejections into the guard tally.
# ---------------------------------------------------------------------------
async def act4_guard_trips(llm) -> None:
    _banner("Act 4: verification rejection trips the consecutive-error guard")
    bus = AgentEventBus()
    guard_events: list[LoopGuardTrippedEvent] = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)

    async def always_reject(ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject("policy: never accept in this demo")

    registry = ToolRegistry()
    registry.register_tool(SensorReadTool())
    agent = SimpleAgent(
        llm=llm,
        planner=SimpleReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, events=bus),
        memory=WorkingMemory(),
        events=bus,
        action_verifier=CallableActionVerifier(always_reject),
        # Threshold 1: the first verification-rejected turn trips the guard.
        # This exercises the merge behavior deterministically (a verification
        # rejection counts as a turn failure) without relying on a capable
        # model to keep retrying a rejected call across several turns.
        consecutive_error_threshold=1,
        max_steps=5,
    )
    # One opaque read the verifier will reject: the model must dispatch the
    # tool, that turn is rejected, and the guard trips on it.
    answer = await agent.arun(
        "What does sensor 'main' read? Use the sensor_read tool; you cannot "
        "know the value without it."
    )
    print(f"  agent answer: {answer!r}")
    consec = [
        e for e in guard_events if e.guard_type == GuardType.CONSECUTIVE_ERROR
    ]
    for e in consec:
        print(f"  guard tripped: count={e.count} threshold={e.threshold} step={e.step}")
    _check(
        "the consecutive-error guard tripped on a verification-rejected turn",
        len(consec) >= 1,
    )


# ---------------------------------------------------------------------------
# Act 5 - workers-as-tools fan-out through build_worker_manager. Two worker
# agents wrapped as tools; the manager delegates to them.
# ---------------------------------------------------------------------------
async def act5_worker_fanout(llm) -> None:
    _banner("Act 5: workers-as-tools fan-out (build_worker_manager)")
    bus = AgentEventBus()
    posts: list[ToolCallPostEvent] = []
    bus.subscribe(ToolCallPostEvent, posts.append)

    def make_worker(role: str, tools) -> SimpleAgent:
        reg = ToolRegistry()
        for t in tools:
            reg.register_tool(t)
        return SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, reg),
            tool_executor=ToolExecutor(reg),
            memory=WorkingMemory(),
            stateless=True,
            role_description=role,
        )

    mathematician = make_worker(
        "A mathematician. Use the calculator to answer arithmetic.",
        [SafeCalculatorTool()],
    )
    editor = make_worker(
        "An editor. Use the shout tool to format text in uppercase.",
        [ShoutTool()],
    )
    worker_tools = [
        WorkerAgentTool(
            mathematician,
            name="mathematician",
            description="Delegate an arithmetic question. Include the full question.",
            side_effect=SideEffect.READ_ONLY,
        ),
        WorkerAgentTool(
            editor,
            name="editor",
            description="Delegate a text-formatting task. Include the full text.",
            side_effect=SideEffect.READ_ONLY,
        ),
    ]
    manager = build_worker_manager(llm, worker_tools, events=bus, max_steps=8)
    answer = await manager.arun(
        "Ask the mathematician what 6 * 7 is, and ask the editor to shout 'done'."
    )
    print(f"  manager answer: {answer!r}")
    delegated = {p.tool_name for p in posts if p.tool_name in {"mathematician", "editor"}}
    print(f"  workers delegated to: {sorted(delegated)}")
    _check("at least one worker delegation dispatched", len(delegated) >= 1)


async def main() -> None:
    _banner("FAIR-LLM branch full-stack demo (9.9 + verifier + lifecycle hooks)")
    print(f"  Loading local model {MODEL_NAME!r} via HuggingFaceAdapter ...")
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=512)
    print(f"  Model ready: {getattr(llm, 'model_name', MODEL_NAME)}")

    await act1_batch_of_one(llm)
    await act2_scheduler()  # executor-level, no model needed
    await act3_hooks_and_verifier(llm)
    await act4_guard_trips(llm)
    await act5_worker_fanout(llm)

    _banner("All acts passed - the merged branch loop behaves correctly.")


if __name__ == "__main__":
    asyncio.run(main())
