# <REVIEWED_APPROVED>
# demos/security/demo_bounded_entry_point.py
"""
Check an agent's answer with the application's own compute, in a bounded child process.

Overview:
    An agent names a prime for each of two questions. Before arun returns
    an answer, a validator checks it: it factors the number the answer names
    and approves the answer only when the number is prime. The number comes
    from the model, so the check can take any time. The validator runs it
    through the security manager's arun_bounded, which runs the entry point
    factor_largest_number (in number_factoring.py beside this demo) in a
    child process under a CPU and a wall-clock bound. A number that factors
    in time is approved or rejected on its factors. A number too large to
    factor in time stops the child at the CPU bound, so the validator rejects
    the answer as unverified, and arun raises ValidatorRejectedError once its
    retries are spent. A BOUNDED child limits resources only: it runs as the
    same user, so it is for the application's own code, never for
    model-written code.

Teaches:
    - arun(question, validator=, max_retries=): a check on the final answer,
        whose rejection asks the model for a new answer
    - arun_bounded: the path for compute that is not a tool; the manager runs
        a registered entry point in a child under bounds
    - bounded_entry_point: registers the plain function a child may call,
        named by its module path
    - ComputeBounds: the per-call bounds, which tighten the limits.compute
        settings and never widen them
    - BoundedResult: value, raised, isolation and duration_seconds of a
        child that ran to its end
    - ResourceBoundExceededError: what arun_bounded raises when a bound stops
        the run, with the bound and its limit
    - Verdict.approve() and Verdict.reject(feedback), and
        ValidatorRejectedError when every attempt is rejected

You will see:
    The bounds, then for each question each answer the validator checked and
    what the check found: the number, its factors, the time the child took
    and its isolation level, or the bound that stopped it. Then the outcome:
    a verified answer (997), or no verified answer with the validator's last
    feedback. The 64-bit prime stops every check at the cpu bound of 5.0
    seconds.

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
from typing import Any, Dict, cast

from fairlib import (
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
    Validator,
    ValidatorRejectedError,
    Verdict,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# The entry point's module path and function name. It is a constant of the
# application, never taken from model or tool input.
FACTOR = "demos.security.number_factoring:factor_largest_number"

# Factoring a three-digit number takes microseconds. A 19-digit prime needs
# billions of trial divisions, far more than 5 seconds of CPU.
BOUNDS = ComputeBounds(cpu_seconds=5, wall_seconds=30)

QUESTIONS = (
    "What is the largest prime number below one thousand?",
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


def prime_check(manager: SecurityManager) -> Validator:
    """A validator that approves an answer only when the number it names is prime."""

    async def check(answer: str) -> Verdict:
        print(f"  checking: {answer}")
        try:
            result = await manager.arun_bounded(FACTOR, {"text": answer}, bounds=BOUNDS)
        except ResourceBoundExceededError as exc:
            print(f"  check stopped by the {exc.bound.value} bound ({exc.limit} s)")
            return Verdict.reject(
                "The number in the answer could not be checked within the time "
                "limit, so the answer is not verified."
            )
        if result.raised is not None:
            # The exception stays in the child; its type name and text cross back.
            print(f"  check raised {result.raised.type_name}: {result.raised.text}")
            return Verdict.reject("Write the number in digits.")
        value = cast(Dict[str, Any], result.value)
        number, factors = value["number"], value["factors"]
        product = " x ".join(str(factor) for factor in factors)
        print(
            f"  check: {number} = {product} "
            f"({result.duration_seconds:.2f} s, {result.isolation.value})"
        )
        if factors == [number]:
            return Verdict.approve()
        return Verdict.reject(f"{number} is not prime: {number} = {product}.")

    return check


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    # The manager runs bounded work on the workspace it is given, here this host.
    check = prime_check(SecurityManager(LocalWorkspace()))
    print(f"Entry point: {FACTOR}")
    print(
        f"Bounds: cpu_seconds={BOUNDS.cpu_seconds} "
        f"wall_seconds={BOUNDS.wall_seconds} (0 = unlimited for the rest)"
    )

    for number, question in enumerate(QUESTIONS, start=1):
        # A fresh agent per question, so each answer stands on its own.
        agent = build_agent(llm)
        print(f"\n=== Question {number}: {question}")
        try:
            answer = await agent.arun(question, validator=check, max_retries=1)
            print(f"Verified answer: {answer}")
        except ValidatorRejectedError as exc:
            print(
                f"No verified answer after {exc.attempt_count} attempts: "
                f"{exc.last_feedback}"
            )


if __name__ == "__main__":
    asyncio.run(main())
