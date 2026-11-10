# <NOT_REVIEWED>
# demos/security/demo_bounded_entry_point.py
"""
An application runs its own compute over an agent's answers in a bounded child process.

Overview:
    An agent answers three questions. After each answer, main() checks it with
    the application's own compute: factor_largest_number, an entry point in
    number_factoring.py beside this demo, factors the largest whole number in
    the answer by trial division. No tool calls it. main() hands it to the
    security manager's arun_bounded, which runs it in a child process under a
    CPU and a wall-clock bound and returns a BoundedResult. The first answer
    names a small prime, which factors at once. The second names no number,
    and the entry point refuses it inside the child; the refusal comes back as
    the result's RaisedInChild. The third names a 19-digit number; qwen25-7b
    gives the prime 9223372036854775783, which trial division cannot finish
    inside the CPU bound, so the manager kills the child and raises
    ResourceBoundExceededError. A BOUNDED child limits
    resources only: it runs as the same user, so it is for the application's
    own code, never for model-written code.

Teaches:
    - arun_bounded: the path for compute that is not a tool; the manager runs
        a registered entry point in a child under bounds, and a sync caller
        writes asyncio.run
    - bounded_entry_point: registers the plain function a child may call,
        named by its module path
    - JsonValue: the type of an entry point's arguments and of its return,
        the plain JSON data that crosses the process boundary
    - ComputeBounds: the per-call bounds, which tighten the limits.compute
        settings and never widen them
    - BoundedResult: completed, value, isolation and duration_seconds (spawn
        to exit) of a child that ran to its end
    - RaisedInChild: the result's raised field, the type_name and text of an
        exception the entry point raised in the child
    - ResourceBoundExceededError and Bound: the error arun_bounded raises when
        a bound stops the run, with the bound and its limit

You will see:
    The bounds, then for each question the agent's answer and what the
    bounded run made of it: the factors of 997 with the level the child ran
    at and its duration, then NoNumberError and its text from the child, then
    the cpu bound of 5.0 seconds that stopped the third run.

Prerequisites:
    - Packages: pip install "fair-llm[local]" (run from a source checkout
        with the editable install: the bounded child imports the entry point
        from number_factoring.py beside this demo)
    - Hardware: a GPU with about 16 GB
    - Sandbox: Linux, which runs a bounded child at IsolationLevel.BOUNDED
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/security/demo_bounded_entry_point.py
"""

from __future__ import annotations

import asyncio
import os

from fairlib import (
    BoundedResult,
    ChatModel,
    ComputeBounds,
    HuggingFaceAdapter,
    LocalWorkspace,
    ReActPlanner,
    ResourceBoundExceededError,
    SecurityManager,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# The entry point's module path and function name. It is a constant of the
# application, never taken from model or tool input.
FACTOR = "demos.security.number_factoring:factor_largest_number"

# Factoring a three-digit number takes microseconds; the duration a result
# reports runs from the child's spawn to its exit. A 19-digit prime needs
# billions of trial divisions, far more than 5 seconds of CPU.
BOUNDS = ComputeBounds(cpu_seconds=5, wall_seconds=30)

QUESTIONS = (
    "What is the largest prime number below one thousand?",
    "Which planet is closest to the Sun?",
    "What is the largest prime that fits in a signed 64-bit integer?",
)


def build_agent(llm: ChatModel) -> SimpleAgent:
    """An agent with no tools: it answers from what the model knows."""
    registry = ToolRegistry()
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        max_steps=3,
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    # The manager runs bounded and isolated work on the workspace it is given, here this host.
    manager = SecurityManager(LocalWorkspace())
    print(f"Entry point: {FACTOR}")
    print(
        f"Bounds: cpu_seconds={BOUNDS.cpu_seconds} "
        f"wall_seconds={BOUNDS.wall_seconds} (0 = unlimited for the rest)"
    )

    for number, question in enumerate(QUESTIONS, start=1):
        # A fresh agent per question, so each answer stands on its own.
        agent = build_agent(llm)
        print(f"\n=== Question {number}: {question}")
        answer = await agent.arun(question)
        print(f"Agent's answer: {answer}")

        # The application's own compute over the answer, in a child process.
        # A bound that stops the run raises the manager-side
        # ResourceBoundExceededError. The tool-side ResourceExhaustedError is
        # what a tool dispatch's boundary wraps it into once a tool's name is
        # known; no tool runs here, so this call never raises that one.
        try:
            result: BoundedResult = await manager.arun_bounded(
                FACTOR, {"text": answer}, bounds=BOUNDS
            )
        except ResourceBoundExceededError as exc:
            print("Bounded run stopped by a bound:")
            print(f"  bound: {exc.bound.value}")
            print(f"  limit: {exc.limit} seconds")
            print(f"  message: {exc}")
            continue

        if result.completed:
            print("Bounded run returned:")
            print(f"  value: {result.value}")
        elif result.raised is not None:
            # The exception object stays in the child; its type name and its
            # text cross back as a RaisedInChild.
            print("Bounded run raised in the child:")
            print(f"  type_name: {result.raised.type_name}")
            print(f"  text: {result.raised.text}")
        print(f"  isolation: {result.isolation.value}")
        print(f"  duration: {result.duration_seconds:.2f} s")


if __name__ == "__main__":
    asyncio.run(main())
