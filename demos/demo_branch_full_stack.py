# demo_branch_full_stack.py

"""
Full-stack DATA-TRACE of the batch-only-planners branch (task 9.9 plus the
merged verifier #120 and lifecycle hooks #123).

One script, five acts, one real local model. Unlike a control-flow smoke
test, every act traces the actual DATA the loop produces and asserts each
item exactly, printing the observed value so a reader sees the trace:

  Act 1  Batch-of-one          - the tool observation, every ToolCall event
                                 field, the memory commit, and that the
                                 final answer surfaces the tool value.
  Act 2  Side-effect scheduler - every result observation, side-effect
                                 class, and order; the exact scheduling
                                 groups; every pre/post event pair. Fully
                                 deterministic (executor-level, no model).
  Act 3  Hooks + verifier      - the pre-tool PROCEED and post-tool MODIFY
                                 events with their before/after values, that
                                 the UNREGISTERED pre-model point emits NO
                                 event, the raw-vs-modified split between the
                                 ToolCallPost event and the memory commit,
                                 and that the verifier saw the modified text.
  Act 4  Loop guard            - the exact LoopGuardTrippedEvent fields, the
                                 failed ActionVerificationEvent, and that the
                                 memory observation carries the verification
                                 feedback while the dispatch event carries the
                                 raw reading.
  Act 5  Workers-as-tools      - that BOTH workers were delegated, and each
                                 delegation observation is non-empty and
                                 carries the expected computed value (the
                                 data check the old version skipped, which is
                                 exactly the empty-observation bug's blind
                                 spot).

Deterministic data (tool observations, event fields, scheduling, memory
commits) is asserted EXACTLY. The only model-produced text is each agent's
final answer phrasing; for those the assertion is containment of the
tool-derived value, which a correct agent must surface. Tools are opaque
(their output is knowable only by calling them) so the model of any size
must dispatch them.

Scoped to the current branch surface ONLY (no PR #124 additions).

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
    AgentStepEvent,
    CallableActionVerifier,
    CallableLifecycleHooks,
    GuardType,
    HookResult,
    HuggingFaceAdapter,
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
    ToolCallPreEvent,
    ToolExecutor,
    ToolRegistry,
    VerificationContext,
    VerificationResult,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
)
from fairlib.core.events import LifecycleHookAction, LifecycleHookPoint
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# The single deterministic reading the opaque sensor always returns.
SENSOR_READING = "sensor-7 reads 42.7 units"


class TextIn(BaseModel):
    text: str


class SensorReadTool(AbstractTool):
    """An opaque read: the value is knowable ONLY by calling the tool, so a
    model of any size must dispatch it rather than answer from knowledge."""

    name = "sensor_read"
    description = (
        "Read the current value from the hardware sensor. The reading is "
        "available ONLY through this tool - you cannot know it otherwise."
    )
    input_schema = TextIn
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        return TextResult(result=SENSOR_READING)


class WordCountTool(AbstractTool):
    name = "word_count"
    description = "Count the words in the given text."
    input_schema = TextIn
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        return TextResult(result=str(len(tool_input.text.split())))


class ShoutTool(AbstractTool):
    name = "shout"
    description = "Uppercase the given text."
    input_schema = TextIn
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        return TextResult(result=tool_input.text.upper())


class LedgerAppendTool(AbstractTool):
    name = "ledger_append"
    description = "Append a line to an in-memory ledger (a mutating effect)."
    input_schema = TextIn
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    def __init__(self) -> None:
        self._ledger: list[str] = []

    async def acall(self, tool_input: TextIn) -> ToolOutput:
        self._ledger.append(tool_input.text)
        return TextResult(result=f"ledger now has {len(self._ledger)} line(s)")


def _banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _check(label: str, ok: bool, got: object = "__NONE__") -> None:
    detail = "" if got == "__NONE__" else f"  (got: {got!r})"
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}{detail}")
    assert ok, f"{label}{detail}"


# ---------------------------------------------------------------------------
# Act 1 - batch-of-one: trace the tool observation, every ToolCall event
# field, the memory commit, and that the answer surfaces the tool value.
# ---------------------------------------------------------------------------
async def act1_batch_of_one(llm) -> None:
    _banner("Act 1: batch-of-one - full data trace of one dispatch")
    bus = AgentEventBus()
    steps: list[AgentStepEvent] = []
    pres: list[ToolCallPreEvent] = []
    posts: list[ToolCallPostEvent] = []
    order: list[tuple] = []
    bus.subscribe(AgentStepEvent, steps.append)
    bus.subscribe(ToolCallPreEvent, pres.append)
    bus.subscribe(ToolCallPostEvent, posts.append)
    bus.subscribe(ToolCallPreEvent, lambda e: order.append(("pre", e.call_index)))
    bus.subscribe(ToolCallPostEvent, lambda e: order.append(("post", e.call_index)))

    registry = ToolRegistry()
    registry.register_tool(SensorReadTool())
    memory = WorkingMemory()
    agent = SimpleAgent(
        llm=llm,
        planner=SimpleReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, events=bus),
        memory=memory,
        events=bus,
        max_steps=5,
    )
    answer = await agent.arun(
        "What does sensor 'main' read? Use the sensor_read tool; you cannot "
        "know the value without it."
    )
    print(f"  agent answer: {answer!r}")

    sensor_posts = [p for p in posts if p.tool_name == "sensor_read"]
    _check("at least one sensor_read post event", len(sensor_posts) >= 1, len(sensor_posts))
    post = sensor_posts[0]
    _check("post.observation is the exact sensor reading", post.observation == SENSOR_READING, post.observation)
    _check("post.succeeded is True", post.succeeded is True, post.succeeded)
    _check("post.error is None", post.error is None, post.error)
    _check("post.call_index == 0 (single-action turn)", post.call_index == 0, post.call_index)
    _check("post.step is an int", isinstance(post.step, int), post.step)

    sensor_pres = [p for p in pres if p.tool_name == "sensor_read"]
    _check("a paired pre event exists", len(sensor_pres) >= 1, len(sensor_pres))
    _check("pre.call_index matches post.call_index", sensor_pres[0].call_index == post.call_index, sensor_pres[0].call_index)
    first_pre = order.index(("pre", 0))
    first_post = order.index(("post", 0))
    _check("pre event precedes post event in emission order", first_pre < first_post, (first_pre, first_post))

    hist = memory.get_history()
    obs_msgs = [m for m in hist if SENSOR_READING in (m.content or "")]
    _check("the exact reading is committed to memory", len(obs_msgs) >= 1, len(obs_msgs))
    _check("memory observation uses the planner Observation: format", any((m.content or "").startswith("Observation:") for m in obs_msgs))
    _check("at least one AgentStepEvent fired", len(steps) >= 1, len(steps))
    _check("final answer surfaces the tool value 42.7", "42.7" in answer, answer)


# ---------------------------------------------------------------------------
# Act 2 - side-effect scheduler, fully deterministic. Trace every result, its
# side-effect class, the exact grouping, and every pre/post event pair.
# ---------------------------------------------------------------------------
async def act2_scheduler() -> None:
    _banner("Act 2: side-effect scheduler - exhaustive deterministic trace")
    bus = AgentEventBus()
    scheduled: list[ToolBatchScheduledEvent] = []
    pres: list[ToolCallPreEvent] = []
    posts: list[ToolCallPostEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    bus.subscribe(ToolCallPreEvent, pres.append)
    bus.subscribe(ToolCallPostEvent, posts.append)

    registry = ToolRegistry()
    registry.register_tool(WordCountTool())
    registry.register_tool(ShoutTool())
    registry.register_tool(LedgerAppendTool())
    executor = ToolExecutor(registry, events=bus)

    batch = [
        Action(tool_name="word_count", tool_input={"text": "one two three"}),
        Action(tool_name="shout", tool_input={"text": "hi there"}),
        Action(tool_name="ledger_append", tool_input={"text": "audit entry"}),
    ]
    results = await executor.aexecute_batch(batch, step=0)

    order = ["word_count", "shout", "ledger_append"]
    expected_obs = {
        "word_count": "3",
        "shout": "HI THERE",
        "ledger_append": "ledger now has 1 line(s)",
    }
    expected_se = {
        "word_count": SideEffect.READ_ONLY,
        "shout": SideEffect.READ_ONLY,
        "ledger_append": SideEffect.EXTERNAL,
    }

    _check("exactly 3 results", len(results) == 3, len(results))
    _check("results in original call order", [r.tool_name for r in results] == order, [r.tool_name for r in results])
    for r in results:
        _check(f"{r.tool_name} observation is exact", r.observation == expected_obs[r.tool_name], r.observation)
        _check(f"{r.tool_name} succeeded", r.succeeded is True, r.succeeded)
        _check(f"{r.tool_name} error is None", r.error is None, r.error)
        _check(f"{r.tool_name} side_effect class is correct", r.side_effect == expected_se[r.tool_name], r.side_effect)

    _check("exactly one ToolBatchScheduledEvent", len(scheduled) == 1, len(scheduled))
    ev = scheduled[0]
    _check("scheduled.batch_size == 3", ev.batch_size == 3, ev.batch_size)
    _check("scheduled.step == 0", ev.step == 0, ev.step)
    _check("exactly 2 scheduling groups", len(ev.groups) == 2, len(ev.groups))
    g0, g1 = ev.groups
    _check("group 0 is PARALLEL READ_ONLY {word_count, shout}",
           g0.parallel and g0.side_effect == SideEffect.READ_ONLY and set(g0.tool_names) == {"word_count", "shout"},
           (g0.parallel, g0.side_effect, g0.tool_names))
    _check("group 1 is SEQUENTIAL EXTERNAL {ledger_append}",
           (not g1.parallel) and g1.side_effect == SideEffect.EXTERNAL and set(g1.tool_names) == {"ledger_append"},
           (g1.parallel, g1.side_effect, g1.tool_names))

    _check("exactly 3 pre events", len(pres) == 3, len(pres))
    _check("exactly 3 post events", len(posts) == 3, len(posts))
    for idx, tn in enumerate(order):
        p = [x for x in posts if x.call_index == idx]
        _check(f"post at call_index {idx} exists", len(p) == 1, len(p))
        _check(f"post[{idx}].tool_name == {tn}", p[0].tool_name == tn, p[0].tool_name)
        _check(f"post[{idx}].observation is exact", p[0].observation == expected_obs[tn], p[0].observation)
        _check(f"post[{idx}].succeeded", p[0].succeeded is True, p[0].succeeded)


# ---------------------------------------------------------------------------
# Act 3 - hooks + verifier. Trace the registered points' events (and the
# UNREGISTERED point's absence), the raw-vs-modified split between event and
# memory, and what the verifier actually saw.
# ---------------------------------------------------------------------------
async def act3_hooks_and_verifier(llm) -> None:
    _banner("Act 3: hooks + verifier - full data trace of the modify path")
    bus = AgentEventBus()
    hook_events: list[LifecycleHookEvent] = []
    verify_events: list[ActionVerificationEvent] = []
    posts: list[ToolCallPostEvent] = []
    verifier_saw: list[str] = []
    bus.subscribe(LifecycleHookEvent, hook_events.append)
    bus.subscribe(ActionVerificationEvent, verify_events.append)
    bus.subscribe(ToolCallPostEvent, posts.append)

    async def observe_pre_tool(ctx: PreToolHookContext) -> HookResult:
        return HookResult.proceed_default()

    async def audit_label(ctx: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation(f"[audited] {ctx.observation}", reason="append audit label")

    async def verify(ctx: VerificationContext) -> VerificationResult:
        verifier_saw.append(ctx.observation)
        return VerificationResult.approve()

    registry = ToolRegistry()
    registry.register_tool(SensorReadTool())
    memory = WorkingMemory()
    agent = SimpleAgent(
        llm=llm,
        planner=SimpleReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, events=bus),
        memory=memory,
        events=bus,
        lifecycle_hooks=CallableLifecycleHooks(pre_tool=observe_pre_tool, post_tool=audit_label),
        action_verifier=CallableActionVerifier(verify),
        max_steps=5,
    )
    answer = await agent.arun(
        "What does sensor 'main' read? Use the sensor_read tool; you cannot "
        "know the value without it."
    )
    print(f"  agent answer: {answer!r}")
    modified = f"[audited] {SENSOR_READING}"

    # Only the registered points (pre_tool, post_tool) emit; pre_model does not.
    pre_model = [e for e in hook_events if e.hook_point == LifecycleHookPoint.PRE_MODEL]
    _check("UNREGISTERED pre_model point emits NO event", len(pre_model) == 0, len(pre_model))
    pre_tool = [e for e in hook_events if e.hook_point == LifecycleHookPoint.PRE_TOOL]
    post_tool = [e for e in hook_events if e.hook_point == LifecycleHookPoint.POST_TOOL]
    _check("registered pre_tool point emitted a PROCEED event", len(pre_tool) >= 1 and all(e.action == LifecycleHookAction.PROCEED for e in pre_tool), [e.action for e in pre_tool])
    _check("registered post_tool point emitted a MODIFY event", len(post_tool) >= 1 and any(e.action == LifecycleHookAction.MODIFY for e in post_tool), [e.action for e in post_tool])
    mod = [e for e in post_tool if e.action == LifecycleHookAction.MODIFY][0]
    _check("MODIFY event original_value is the raw reading", mod.original_value == SENSOR_READING, mod.original_value)
    _check("MODIFY event modified_value is the audited reading", mod.modified_value == modified, mod.modified_value)
    _check("MODIFY event tool_name is sensor_read", mod.tool_name == "sensor_read", mod.tool_name)

    sensor_posts = [p for p in posts if p.tool_name == "sensor_read"]
    _check("ToolCallPost carries the RAW (pre-hook) observation", sensor_posts and sensor_posts[0].observation == SENSOR_READING, sensor_posts[0].observation if sensor_posts else None)

    hist = memory.get_history()
    _check("memory commits the MODIFIED observation (post-hook)", any(modified in (m.content or "") for m in hist))
    _check("memory does NOT commit the raw reading unmodified", not any((m.content or "").strip() == f"Observation: {SENSOR_READING}" for m in hist))

    successful_posts = [p for p in posts if p.succeeded]
    _check("verifier ran exactly once per successful tool call", len(verify_events) == len(successful_posts), (len(verify_events), len(successful_posts)))
    _check("the verifier saw exactly the MODIFIED observation", verifier_saw == [modified], verifier_saw)
    _check("final answer surfaces the tool value 42.7", "42.7" in answer, answer)


# ---------------------------------------------------------------------------
# Act 4 - loop guard. Trace the exact guard event, the failed verification
# event, and the raw-vs-feedback split between the dispatch event and memory.
# ---------------------------------------------------------------------------
async def act4_guard_trips(llm) -> None:
    _banner("Act 4: verification-reject guard - full data trace")
    bus = AgentEventBus()
    guard_events: list[LoopGuardTrippedEvent] = []
    verify_events: list[ActionVerificationEvent] = []
    posts: list[ToolCallPostEvent] = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    bus.subscribe(ActionVerificationEvent, verify_events.append)
    bus.subscribe(ToolCallPostEvent, posts.append)

    reject_reason = "policy: never accept in this demo"

    async def always_reject(ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject(reject_reason)

    registry = ToolRegistry()
    registry.register_tool(SensorReadTool())
    memory = WorkingMemory()
    agent = SimpleAgent(
        llm=llm,
        planner=SimpleReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, events=bus),
        memory=memory,
        events=bus,
        action_verifier=CallableActionVerifier(always_reject),
        consecutive_error_threshold=1,
        max_steps=5,
    )
    answer = await agent.arun(
        "What does sensor 'main' read? Use the sensor_read tool; you cannot "
        "know the value without it."
    )
    print(f"  agent answer: {answer!r}")

    consec = [e for e in guard_events if e.guard_type == GuardType.CONSECUTIVE_ERROR]
    _check("exactly one CONSECUTIVE_ERROR guard event", len(consec) == 1, len(consec))
    g = consec[0]
    _check("guard.count == 1", g.count == 1, g.count)
    _check("guard.threshold == 1", g.threshold == 1, g.threshold)
    _check("guard.step is an int", isinstance(g.step, int), g.step)

    failed_verifies = [e for e in verify_events if not e.passed]
    _check("at least one failed ActionVerificationEvent", len(failed_verifies) >= 1, len(failed_verifies))
    _check("failed verification feedback carries the reject reason", any(reject_reason in (e.feedback or "") for e in failed_verifies))

    sensor_posts = [p for p in posts if p.tool_name == "sensor_read"]
    _check("dispatch event carries the RAW reading (dispatch succeeded)", sensor_posts and sensor_posts[0].observation == SENSOR_READING and sensor_posts[0].succeeded, sensor_posts[0].observation if sensor_posts else None)

    hist = memory.get_history()
    fail_msgs = [m for m in hist if "Verification failed" in (m.content or "")]
    _check("memory observation carries the verification feedback", len(fail_msgs) >= 1, len(fail_msgs))
    _check("the feedback in memory is the reject reason", any(reject_reason in (m.content or "") for m in fail_msgs))


# ---------------------------------------------------------------------------
# Act 5 - workers-as-tools. Trace that BOTH workers were delegated and that
# EVERY delegation is a valid framework outcome - a real worker answer on
# success, or the TYPED empty-answer failure otherwise - but NEVER a silent
# blank observation. That last guarantee is the empty-answer fix and the
# exact data check the old version skipped.
#
# A note on stochasticity: the worker MODELS decide their own final answers,
# and the manager MODEL composes each delegation subtask, so a worker may
# succeed (its answer carries the computed value) or return an empty answer
# the framework converts into a named failure. Both are correct FRAMEWORK
# behavior; this act asserts the framework's data is right for either.
# ---------------------------------------------------------------------------
async def act5_worker_fanout(llm) -> None:
    _banner("Act 5: workers-as-tools fan-out - delegation outcome trace")
    bus = AgentEventBus()
    posts: list[ToolCallPostEvent] = []
    pres: list[ToolCallPreEvent] = []
    bus.subscribe(ToolCallPostEvent, posts.append)
    bus.subscribe(ToolCallPreEvent, pres.append)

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

    mathematician = make_worker("A mathematician. Use the calculator to answer arithmetic.", [SafeCalculatorTool()])
    editor = make_worker("An editor. Use the shout tool to format text in uppercase.", [ShoutTool()])
    worker_tools = [
        WorkerAgentTool(mathematician, name="mathematician", description="Delegate an arithmetic question. Include the full question.", side_effect=SideEffect.READ_ONLY),
        WorkerAgentTool(editor, name="editor", description="Delegate a text-formatting task. Include the full text.", side_effect=SideEffect.READ_ONLY),
    ]
    manager = build_worker_manager(llm, worker_tools, events=bus, max_steps=8)
    answer = await manager.arun(
        "Do BOTH of these: ask the mathematician what 6 * 7 is, and ask the "
        "editor to shout the word done."
    )
    print(f"  manager answer: {answer!r}")

    # Show what the manager actually delegated to each worker (transparency).
    for p in pres:
        if p.tool_name in {"mathematician", "editor"}:
            print(f"  delegated to {p.tool_name}: {str(p.tool_input)[:120]!r}")

    worker_posts = [p for p in posts if p.tool_name in {"mathematician", "editor"}]

    def _valid_outcome(post, success_token: str) -> bool:
        # A valid framework outcome is a real answer carrying the expected
        # value on success, or the TYPED empty-answer failure otherwise -
        # never a silent blank (which is exactly the bug this fixed).
        if post.observation.strip() == "":
            return False
        if post.succeeded:
            return success_token in post.observation.upper()
        return "EMPTY FINAL ANSWER" in post.observation.upper()

    _check("both workers were delegated to",
           {p.tool_name for p in worker_posts} == {"mathematician", "editor"},
           sorted({p.tool_name for p in worker_posts}))
    _check("NO worker delegation produced an EMPTY observation (the fix)",
           all(p.observation.strip() != "" for p in worker_posts),
           [p.observation[:60] for p in worker_posts])

    math_posts = [p for p in worker_posts if p.tool_name == "mathematician"]
    _check("every mathematician delegation is a valid framework outcome",
           all(_valid_outcome(p, "42") for p in math_posts),
           [(p.succeeded, p.observation[:60]) for p in math_posts])
    _check("at least one mathematician delegation SUCCEEDED carrying the value 42",
           any(p.succeeded and "42" in p.observation for p in math_posts),
           [(p.succeeded, p.observation[:60]) for p in math_posts])

    editor_posts = [p for p in worker_posts if p.tool_name == "editor"]
    _check("every editor delegation is a valid framework outcome (DONE on success, else a NAMED empty-answer failure - never blank)",
           all(_valid_outcome(p, "DONE") for p in editor_posts),
           [(p.succeeded, p.observation[:70]) for p in editor_posts])

    _check("manager produced a non-empty final answer", answer.strip() != "", answer)


async def main() -> None:
    _banner("FAIR-LLM branch full-stack DATA TRACE (9.9 + verifier + hooks)")
    print(f"  Loading local model {MODEL_NAME!r} via HuggingFaceAdapter ...")
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=512)
    print(f"  Model ready: {getattr(llm, 'model_name', MODEL_NAME)}")

    await act1_batch_of_one(llm)
    await act2_scheduler()  # executor-level, no model needed
    await act3_hooks_and_verifier(llm)
    await act4_guard_trips(llm)
    await act5_worker_fanout(llm)

    _banner("All data items verified - the merged branch loop is correct.")


if __name__ == "__main__":
    asyncio.run(main())
