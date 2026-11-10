# <NOT_REVIEWED>
# demos/security/demo_bounded_tool_evaluation.py
"""
Tools run in child processes under CPU, wall-clock and reply bounds.

Overview:
    Two tools run in children. AdvancedCalculusTool ships declaring
    IsolationLevel.BOUNDED; PrecisionCalculatorTool, a tool of the adopter's
    own in precision_calculator.py beside this demo, declares
    IsolationLevel.ISOLATED with the host program and the directory its
    confined child may use. The security manager holds a ceiling and the
    calculus tool's bounds in code; the calculator's bounds and the cap on a
    child's reply come from settings. Of four questions two finish, one runs
    past the calculator's wall bound and comes back as a typed
    ResourceExhaustedError observation, and one returns a reply over the
    cap, refused as a SandboxWorkerError. BOUNDED limits resources only: the
    child runs as the same user, so it is not for model-written code.

Teaches:
    - ComputeBounds and SecurityManager(compute_bounds=...): the ceiling
        every bounded dispatch of the manager is held to
    - SecurityManager(bounded_tools=...): one tool's own bounds, in code
    - limits.compute.tools.<tool>.* and limits.compute.reply_bytes: one
        tool's own bounds in settings, and the cap on a child's reply
    - IsolationLevel.BOUNDED and IsolationLevel.ISOLATED: a tool declares the
        level, and every dispatch runs at it
    - AbstractTool.executables, path_grants (PathGrants) and
        bounded_construction: what a tool of your own declares so fairlib can
        rebuild and confine it in an isolated child; JsonValue types the
        construction arguments
    - BoundedDispatch: compute_bounds_for's answer, the bounds and the level
        a dispatch requires
    - BoundedRunEvent: each run's outcome, the level reached, the bound it hit
        and its duration
    - ResourceExhaustedError and Bound: a run stopped at a bound, as the
        tool's typed error
    - SandboxWorkerError and SandboxWorkerError.Kind: a child that failed for
        a reason that is not a bound
    - ToolInvocationError.Kind.SANDBOX_FAILED: the tool error of such a run

You will see:
    The settings, each tool's declarations and the dispatch the
    manager answers for it, then for each question its BoundedRunEvent and
    ToolCallPostEvent lines and the final answer. Question 3's BoundedRunEvent
    names the wall bound that stopped the run and the level the run reached
    before the kill. Question 4's ToolCallPostEvent has
    error_kind=sandbox_failed, and its cause names the SandboxWorkerError kind
    of the refused reply.

Prerequisites:
    - Packages: pip install "fair-llm[local,math]" (run from a source checkout
        with the editable install: the isolated child imports the calculator
        from precision_calculator.py beside this demo)
    - Hardware: a GPU with about 16 GB
    - Sandbox: Linux x86_64 with Landlock ABI 4 or later and seccomp, and the
        host's bc program
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/security/demo_bounded_tool_evaluation.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from demos.security.precision_calculator import PrecisionCalculatorTool
from fairlib import (
    AbstractTool,
    AdvancedCalculusTool,
    AgentEventBus,
    Bound,
    BoundedDispatch,
    BoundedRunEvent,
    ChatModel,
    ComputeBounds,
    FairlibError,
    HuggingFaceAdapter,
    LocalWorkspace,
    LoopGuardTrippedEvent,
    MaxStepsExceeded,
    ReActPlanner,
    ResourceExhaustedError,
    RoleDefinition,
    SandboxWorkerError,
    SecurityManager,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolInvocationError,
    ToolRegistry,
    settings_overlay,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# The manager's ceiling: no bounded dispatch of this manager gets more.
CEILING = ComputeBounds(cpu_seconds=20, wall_seconds=30)

# The calculus tool's own bounds, set in code. A child starts in well under
# a second, so 10 s of wall clock is generous for an integral SymPy can do.
CALCULUS_BOUNDS = {
    "advanced_calculus_tool": ComputeBounds(cpu_seconds=8, wall_seconds=10)
}

# The calculator's own bounds and the reply cap, set in settings. A field the
# tool's entry leaves out inherits the ceiling, so its CPU bound is 20 s.
SETTINGS = {
    "limits.compute.tools": {"precision_calculator": {"wall_seconds": 5}},
    "limits.compute.reply_bytes": 8192,
}

# The adopter's bc function library, which the calculator loads before every
# expression. Its directory is the calculator's one path grant.
LIBRARY = """\
define fact(n) {
  auto r, i
  r = 1
  for (i = 2; i <= n; i++) r *= i
  return (r)
}
define binom(n, k) {
  return (fact(n) / (fact(k) * fact(n - k)))
}
define pi() {
  return (4 * a(1))
}
"""

ROLE = RoleDefinition(
    "You are a mathematics assistant. You compute every result with the "
    "tools listed under Available Tools, never by hand. Every number you "
    "report comes from a tool observation: when a tool returns an error, "
    "correct the call and try again, and when it cannot finish, say that no "
    "value was computed rather than estimating one."
)

QUESTIONS = (
    "Compute the integral of sin(x) with respect to x.",
    "What is the binomial coefficient C(60, 30)? Give the exact integer.",
    "Compute pi to 6000 decimal places.",
    "What is the exact value of 5000 factorial, every digit?",
)


def _describe(bounds: ComputeBounds | None) -> str:
    if bounds is None:
        return "none (in-process)"
    return (
        f"cpu_seconds={bounds.cpu_seconds} memory_bytes={bounds.memory_bytes} "
        f"wall_seconds={bounds.wall_seconds} output_bytes={bounds.output_bytes} "
        f"file_bytes={bounds.file_bytes} max_tasks={bounds.max_tasks}"
    )


def print_declarations(tool: AbstractTool, manager: SecurityManager) -> None:
    """Print what a tool declares and the dispatch the manager answers for it."""
    print(f"\ntool {tool.name}")
    print(f"  isolation:            {tool.isolation.value if tool.isolation else None}")
    print(f"  executables:          {tool.executables}")
    declared_paths = "none declared" if tool.path_grants is None else tool.path_grants
    print(f"  path_grants:          {declared_paths}")
    print(f"  bounded_construction: {tool.bounded_construction()}")
    dispatch: BoundedDispatch | None = manager.compute_bounds_for(tool)
    if dispatch is None:
        print("  dispatch:             in-process")
        return
    print(f"  dispatch bounds:      {_describe(dispatch.bounds)}")
    print(f"  dispatch requires:    {dispatch.required.value}")


def on_bounded_run(event: BoundedRunEvent) -> None:
    bound: Bound | None = event.bound
    bound_name = bound.value if bound is not None else "none"
    achieved = event.achieved.value if event.achieved is not None else "none"
    print(
        f"[BoundedRunEvent] tool_name={event.tool_name} "
        f"outcome={event.outcome.value} bound={bound_name} "
        f"required={event.required.value} achieved={achieved} "
        f"duration={event.duration_seconds:.2f}s"
    )


def on_tool_call_post(event: ToolCallPostEvent) -> None:
    kind = "none"
    if isinstance(event.error, ToolInvocationError):
        kind = event.error.kind.value
    print(
        f"[ToolCallPostEvent] tool_name={event.tool_name} "
        f"tool_input={event.tool_input} "
        f"succeeded={event.succeeded} error_kind={kind}"
    )
    if isinstance(event.error, ResourceExhaustedError):
        print(
            f"  ResourceExhaustedError: bound={event.error.bound.value} "
            f"limit={event.error.limit}"
        )
    if event.error is not None:
        # The worker failure is the cause the tool-side error was raised from.
        cause = event.error.__cause__
        if isinstance(cause, SandboxWorkerError):
            print(f"  caused by SandboxWorkerError: kind={cause.kind.value}")
    print(f"  observation:\n{event.observation}")


def on_loop_guard(event: LoopGuardTrippedEvent) -> None:
    print(
        f"[LoopGuardTrippedEvent] a repeated call at step {event.step} "
        f"(count {event.count}, threshold {event.threshold})"
    )


async def main() -> None:
    print(f"--- bounded tool evaluation on {MODEL_NAME} ---")

    print("settings:")
    for path, value in SETTINGS.items():
        print(f"  {path}: {value}")
    print(f"manager ceiling: {_describe(CEILING)}")
    print("(0 = unlimited; a dispatch gets its tool's bounds clamped to the ceiling)")

    bus = AgentEventBus()
    # The adopter's path: a manager with bounds on the executor, the tools
    # registered as written. At every dispatch the manager decides from the
    # tool's declared level that it runs in a child, runs it there and emits
    # BoundedRunEvent on the bus it holds; the agent shares that bus, so
    # both event types print in one stream.
    # The manager runs bounded and isolated work on the workspace it is given, here this host.
    manager = SecurityManager(
        LocalWorkspace(),
        events=bus,
        compute_bounds=CEILING,
        bounded_tools=CALCULUS_BOUNDS,
    )
    with tempfile.TemporaryDirectory() as library_dir:
        Path(library_dir, "functions.bc").write_text(LIBRARY, encoding="utf-8")
        calculus = AdvancedCalculusTool()
        calculator = PrecisionCalculatorTool(library_dir)
        registry = ToolRegistry()
        registry.register_tool(calculus)
        registry.register_tool(calculator)
        executor = ToolExecutor(registry, manager)

        llm = ChatModel(
            HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
        )
        planner = ReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = ROLE
        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=executor,
            max_steps=6,
            events=bus,
        )
        agent.events.subscribe(BoundedRunEvent, on_bounded_run)
        agent.events.subscribe(ToolCallPostEvent, on_tool_call_post)
        agent.events.subscribe(LoopGuardTrippedEvent, on_loop_guard)

        # Bounds are read at every dispatch, so the settings stay in effect
        # for the whole run.
        with settings_overlay(SETTINGS):
            print_declarations(calculus, manager)
            print_declarations(calculator, manager)

            for number, question in enumerate(QUESTIONS, start=1):
                print(f"\n=== Question {number}: {question}")
                try:
                    answer = await agent.arun(question)
                    print(f"final answer {number}: {answer}")
                except MaxStepsExceeded as exc:
                    print(f"outcome {number}: MaxStepsExceeded: {exc}")
                except FairlibError as exc:
                    print(f"outcome {number}: {type(exc).__name__}: {exc}")

    print("\nbounded tool evaluation demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
