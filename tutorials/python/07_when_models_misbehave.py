# tutorials/07_when_models_misbehave.py
"""Tutorial 07 - When Models Misbehave.

You now have a working, observable agent. Time for the reality check:
language models ramble, repeat themselves, drift off format, and the
providers behind them time out and go down. A capstone that only works
when everything goes right does not work.

fairlib's answer is that every one of those failure modes is a typed,
catchable, observable condition - never a mystery string. This
tutorial is a field hardening exercise: we take an agent into degraded
conditions on purpose and watch each defense engage. You will enforce
an output contract with a validator, watch the retry loop coach the
model, detect a model spinning in place, classify provider failures
with DegradedResponse, trip a circuit breaker through its full
recovery cycle, and arm the loop guards.

Requirements: a local HuggingFace model (torch plus transformers; a
GPU is recommended). The first run downloads the weights. Set
FAIR_LLM_DEMO_MODEL to override the default model.

Run as a script:              python tutorials/07_when_models_misbehave.py
Or step through the notebook: tutorials/07_when_models_misbehave.ipynb
"""

# %% [markdown]
# Tutorial 07 - When Models Misbehave.
#
# Your agent demos beautifully on your desk. Now picture demo day: the
# model decides to answer in three paragraphs when your parser needs one
# line; it rewrites the same wrong answer twice; the GPU box someone
# else is also using times out mid-call. None of that is hypothetical,
# it is Tuesday.
#
# The framework's position is no silent fallbacks and no string
# matching. Every failure mode you will meet in this tutorial surfaces
# as a typed object you can catch by isinstance and a typed event you
# can subscribe to; the observability seam from tutorial 06 carries the
# bad news too.
#
# You will learn five defenses. arun(validator=...) enforces output
# contracts with coached retries, using Verdict.approve() and
# Verdict.reject(feedback), and raising the typed ValidatorRejectedError
# when the budget runs out. ResponseRepeatEvent detects a model spinning
# in place. DegradedResponse turns provider failure into a typed signal
# with machine-readable recovery policy, including hard timeouts.
# CircuitBreakerRegistry fails fast instead of hammering a dead
# provider, then probes and recovers. And the loop guards emit
# LoopGuardTrippedEvent when the agent looks stuck.

# %%
import asyncio
import os
import sys

try:
    # A script lives at tutorials/python/NN.py, so its parent's parent is
    # the tutorials directory.
    TUTORIALS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    # A notebook has no __file__; resolve tutorials/ from the working
    # directory, whether that is the notebooks folder, tutorials/ itself,
    # or the repo root.
    _cwd = os.getcwd()
    if os.path.basename(_cwd) == "notebooks":
        TUTORIALS_DIR = os.path.dirname(_cwd)
    elif os.path.isdir(os.path.join(_cwd, "tutorials")):
        TUTORIALS_DIR = os.path.join(_cwd, "tutorials")
    else:
        TUTORIALS_DIR = _cwd
# Add the repo root above tutorials/ so 'import fairlib' works from a
# checkout. TUTORIALS_DIR also anchors the shared _scratch folder the
# same way whether this runs as a script or a notebook.
sys.path.insert(0, os.path.dirname(TUTORIALS_DIR))

# %%
from fairlib import (
    DegradedResponse,
    Example,
    HuggingFaceAdapter,
    LoopGuardTrippedEvent,
    Message,
    ResponseRepeatEvent,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    ValidatorRejectedError,
    Verdict,
    WorkingMemory,
)

# Resilience plumbing lives with the model-access layer it protects, so
# the circuit breaker is a deep import rather than a top-level name.
from fairlib.modules.mal.circuit_breaker import BreakerState, CircuitBreakerRegistry

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# %% [markdown]
# Step 1: assemble the agent for hardening.
#
# The tutorial 03 wiring again. Two constructor arguments are new,
# repeat_signature_threshold and consecutive_error_threshold, the loop
# guards. We set them here and explain them in section 6; they cost
# nothing until something goes wrong, which is the whole point of this
# tutorial.

# %%
print(f"Loading {MODEL_NAME} (first run downloads the weights)...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=256)

tools = ToolRegistry()
tools.register_tool(SafeCalculatorTool())

planner = SimpleReActPlanner(llm, tools)
planner.prompt_builder.role_definition = RoleDefinition(
    "You are a mission-support assistant. Use the safe_calculator tool "
    "for any arithmetic. Keep your final answer short and direct."
)

# One worked turn keeps a small local model's tool-call syntax exact
# (tutorial 03's lesson).
planner.prompt_builder.examples.append(
    Example(
        "User: What is 12 * 31?\n"
        "Thought: Arithmetic goes to the calculator. The input is the "
        "bare expression only.\n"
        "Action:\n"
        "tool_name: safe_calculator\n"
        "tool_input: 12 * 31"
    )
)

agent = SimpleAgent(
    llm=llm,
    planner=planner,
    tool_executor=ToolExecutor(tools),
    memory=WorkingMemory(),
    max_steps=6,
    repeat_signature_threshold=3,
    consecutive_error_threshold=3,
)
print("Agent assembled.")

# %% [markdown]
# Step 2: output contracts, the validator.
#
# An agent can do the work correctly and still phrase the answer in a
# way your application cannot use. You do not want to re-run the whole
# reasoning loop over a wording problem, and you do not want retry loops
# scattered through your own code.
#
# arun(validator=...) is the framework primitive: after the ReAct cycle
# produces a final answer, your async validator judges the text and
# returns a Verdict. Approved answers are released. Rejected answers
# trigger a direct LLM rewrite with your feedback attached; the tool
# work and reasoning are kept, only the wrap-up changes.
#
# Our house rule, in radio-brevity style, is that every reply must end
# with the word OUT, meaning transmission complete. The role definition
# does not mention it, so the first draft will almost certainly fail;
# watch the rejection feedback coach the retry. We print every verdict
# from inside the validator so the retries are visible.

# %%
async def radio_discipline(response: str) -> Verdict:
    words = response.strip().rstrip(".!").upper().split()
    if words and words[-1] == "OUT":
        print(f"  [validator] APPROVED: {response.strip()[:60]!r}")
        return Verdict.approve()
    print(f"  [validator] REJECTED: {response.strip()[:60]!r}")
    return Verdict.reject(
        "End your entire reply with the single word OUT, radio brevity "
        "for transmission complete. Example: 'The result is 42. OUT'"
    )


async def contract_mission() -> None:
    question = "What is 13 * 17?"
    print(f"You: {question}")
    try:
        answer = await agent.arun(question, validator=radio_discipline, max_retries=2)
        print(f"Agent (released): {answer}")
    except ValidatorRejectedError as exc:
        # The typed failure carries everything a deliberate fallback
        # needs; the framework never substitutes a placeholder answer.
        print(
            f"No conforming answer after {exc.attempt_count} attempts; "
            f"last feedback: {exc.last_feedback[:60]!r}"
        )


asyncio.run(contract_mission())

# %% [markdown]
# Either way this cell ends in a decided state: a released answer that
# passed the contract, or a typed ValidatorRejectedError whose fields
# (last_response, last_feedback, attempt_count) let your fallback be
# informed instead of generic. A malformed reply never leaks through.

# %% [markdown]
# Step 3: detecting a spinning model, ResponseRepeatEvent.
#
# A subtler failure: the model burns its retry budget producing
# near-identical rejected answers. The framework compares consecutive
# retry responses and, when their similarity crosses the
# similarity_threshold you pass to arun (default 0.95), fires a
# ResponseRepeatEvent on the agent's bus. Detection only; the loop is
# not aborted, you decide what the signal means.
#
# To see it, we harden the conditions on purpose: a validator that
# rejects everything with feedback too vague to act on. Cornered like
# this, the model tends to restate the same answer, exactly the spin the
# detector exists to catch. The model is stochastic; if it happens to
# vary its wording, the detector stays correctly silent, so run the cell
# again.

# %%
def notice_spin(event: ResponseRepeatEvent) -> None:
    print(
        f"  [spin detector] attempt {event.attempt} is {event.similarity:.0%} "
        f"similar to the previous answer (threshold {event.threshold:.0%})"
    )


spin_handle = agent.events.subscribe(ResponseRepeatEvent, notice_spin)


async def impossible_standard(response: str) -> Verdict:
    print(f"  [validator] REJECTED: {response.strip()[:60]!r}")
    return Verdict.reject("Not good enough. Try again.")


async def spin_mission() -> None:
    question = "What is 19 + 23?"
    print(f"You: {question}")
    try:
        await agent.arun(question, validator=impossible_standard, max_retries=1)
    except ValidatorRejectedError as exc:
        print(
            f"Exhausted as expected after {exc.attempt_count} attempts - "
            "the typed error is the contract working, not breaking."
        )


asyncio.run(spin_mission())
agent.events.unsubscribe(spin_handle)

# %% [markdown]
# Step 4: typed degradation, DegradedResponse.
#
# Now the failures your code did not cause: the provider itself. When an
# adapter call fails, fairlib raises DegradedResponse, a typed signal
# carrying what went wrong (its Kind) and what to do about it
# (machine-readable policy fields). Your recovery logic branches on
# typed values; it never parses error prose. When should_compress is
# set, shrink the context, then retry. When retryable is set, wait
# retry_after seconds, then resend unchanged. When neither is set,
# escalate; retrying cannot help.
#
# Adapters build the signal with DegradedResponse.classify(exc) for a
# raw provider error, or DegradedResponse.for_kind(...) when they
# already know the kind. No outage is needed to see the anatomy; we
# classify a couple of synthetic provider errors, the same way the real
# adapters do.

# %%
class RelayRateLimitError(Exception):
    """Mimics a provider SDK throttling error (HTTP 429)."""

    status_code = 429
    retry_after = 2.0


class RelayContextError(Exception):
    """Mimics a provider rejecting an oversized prompt (HTTP 400)."""

    status_code = 400


synthetic_failures = [
    RelayRateLimitError("slow down"),
    RelayContextError("maximum context length is 8192 tokens"),
]
for raw_error in synthetic_failures:
    signal = DegradedResponse.classify(raw_error, provider="field-relay")
    print(
        f"{type(raw_error).__name__:20s} -> kind={signal.kind.value:15s} "
        f"retryable={signal.retryable} should_compress={signal.should_compress} "
        f"retry_after={signal.retry_after}"
    )

timeout_signal = DegradedResponse.for_kind(
    DegradedResponse.Kind.TIMEOUT, "no reply within the deadline", provider="field-relay"
)
print(
    f"{'(adapter deadline)':20s} -> kind={timeout_signal.kind.value:15s} "
    f"retryable={timeout_signal.retryable} "
    f"should_compress={timeout_signal.should_compress}"
)

# %% [markdown]
# The timeout story. Every adapter accepts timeout= (seconds) at
# construction, as in HuggingFaceAdapter(MODEL_NAME, timeout=30.0). When
# a call blows the deadline, the adapter stops waiting and raises
# DegradedResponse with kind=TIMEOUT and retryable=True, the third row
# above. A hung provider costs you the deadline, never the evening.
#
# We will not stage a live hang here, since deliberately stalling the
# GPU to prove a point is a poor trade; the type is the lesson. What
# matters is the shape of the calling code: wrap provider calls in
# except DegradedResponse and branch on the policy fields. On a healthy
# call the guard costs nothing, which is what you should see now.

# %%
try:
    reply = llm.invoke([Message(role="user", content="Radio check. Answer in five words or fewer.")])
    print("Reply:", reply.content)
except DegradedResponse as exc:
    # The recovery branch, driven entirely by typed fields. On a
    # timeout this path would report kind=timeout, retryable=True.
    if exc.should_compress:
        print(f"degraded ({exc.kind.value}): compress the context, then retry")
    elif exc.retryable:
        print(f"degraded ({exc.kind.value}): wait {exc.retry_after or 'a moment'} and retry")
    else:
        print(f"degraded ({exc.kind.value}): not recoverable, escalate")

# %% [markdown]
# Step 5: the circuit breaker.
#
# Retrying is fine when a provider hiccups. When it is down, retrying is
# how you turn one outage into a stalled agent and a hammered provider.
# The circuit breaker is what stands between your agent and a dead
# endpoint. In the CLOSED state it is healthy: calls flow, and failures
# are counted in a rolling window. In the OPEN state there have been too
# many failures, so calls fail instantly with kind=circuit_open until
# the cooldown elapses. In the HALF_OPEN state the cooldown is over, so
# exactly one probe call is let through, and its outcome decides between
# CLOSED and back to OPEN.
#
# The registry keeps one breaker per provider name. No model is needed
# to watch the cycle; we drive it with a deliberately failing async
# callable, then a healthy one, and print every state transition.
# CircuitBreakerRegistry is a deep import from
# fairlib.modules.mal.circuit_breaker, already made in our first cell,
# because resilience plumbing lives with the model-access layer it
# protects.

# %%
def report_transition(
    provider: str, old_state: BreakerState, new_state: BreakerState, failure_count: int
) -> None:
    print(
        f"  [breaker] {provider}: {old_state.value} -> {new_state.value} "
        f"(failures in window: {failure_count})"
    )


breakers = CircuitBreakerRegistry(
    enabled=True,
    failure_threshold=2,
    window_seconds=60.0,
    cooldown_seconds=1.0,
    on_state_change=report_transition,
)


async def dead_provider() -> str:
    raise DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "ground station down", provider="ground-station"
    )


async def healthy_provider() -> str:
    return "ack"


async def breaker_drill() -> None:
    for attempt in range(1, 5):
        try:
            await breakers.acall("ground-station", dead_provider)
        except DegradedResponse as exc:
            state = breakers.state_of("ground-station").value
            print(f"attempt {attempt}: kind={exc.kind.value} (state now {state})")

    print("cooling down...")
    await asyncio.sleep(1.1)

    result = await breakers.acall("ground-station", healthy_provider)
    print(f"probe call returned {result!r}")
    assert breakers.state_of("ground-station") is BreakerState.CLOSED
    print("state:", breakers.state_of("ground-station").value)


asyncio.run(breaker_drill())

# %% [markdown]
# Read the transcript back: two real failures trip the breaker OPEN,
# attempts 3 and 4 fail in microseconds with kind=circuit_open (nothing
# was actually called, that is the protection), the cooldown elapses,
# the HALF_OPEN probe succeeds, and the breaker CLOSES. Full cycle, no
# provider harmed.

# %% [markdown]
# Step 6: loop guards, the agent watching itself.
#
# The last defense lives inside the agent loop. Two counters run on
# every SimpleAgent, configured at construction in section 1. The
# repeat_signature_threshold counts how many consecutive steps the
# planner emitted the same (tool_name, tool_input) pair. The
# consecutive_error_threshold counts how many consecutive times tool
# dispatch failed.
#
# Crossing either fires a LoopGuardTrippedEvent. Detection only, like
# every signal in this tutorial: the loop is not aborted, max_steps
# remains the hard backstop, but your subscriber hears the early warning
# before the ceiling hits.
#
# We subscribe and run a normal two-tool task. On a good run the guard
# stays silent, and that silence is fine; it is the sound of an agent
# making progress. You wire the alarm anyway, because the run that needs
# it will not announce itself in advance.

# %%
def notice_loop_guard(event: LoopGuardTrippedEvent) -> None:
    print(
        f"  [guard] {event.guard_type.value} tripped at step {event.step} "
        f"({event.count} >= {event.threshold}) - the agent may be stuck"
    )


agent.events.subscribe(LoopGuardTrippedEvent, notice_loop_guard)


async def guarded_mission() -> None:
    question = "Use the calculator to compute 19 * 21 and 23 * 27, then report both results."
    print(f"You: {question}")
    answer = await agent.arun(question)
    print(f"Agent: {answer}")
    print("(no [guard] line above means neither guard tripped - a healthy run)")


asyncio.run(guarded_mission())

# %% [markdown]
# Step 7: debrief, the failure taxonomy.
#
# Each failure mode maps to a typed surface and a handler. When the
# answer is correct but unusable, because of wrong format or a policy
# violation, the surface is Verdict.reject(feedback), which drives a
# coached retry and raises ValidatorRejectedError on exhaustion; you
# reject with actionable feedback and catch the typed error for a
# deliberate fallback. When the model burns retries on near-identical
# rewrites, the surface is ResponseRepeatEvent; you flag the session and
# stop spending budget on a spinning model. When the provider times out,
# throttles, overflows, or errors, the surface is DegradedResponse with
# a kind and policy fields; you branch on should_compress, retryable,
# and retry_after, and escalate the rest. When the provider is down and
# every call fails, the surface is CircuitBreakerRegistry, which returns
# an instant kind=circuit_open and exposes BreakerState; you fail fast,
# let the cooldown probe recover, and route to a backup provider
# meanwhile. When the agent repeats the same tool call, or tools keep
# failing, the surface is LoopGuardTrippedEvent; you alert or escalate
# before max_steps ends the run.
#
# Every one of those is isinstance-catchable and event-observable.
# Nothing in this tutorial matched a string, guessed from a log line, or
# swallowed a failure silently, and nothing in your capstone should
# either.
#
# Capstone connection. 07-ics-exploitation and 08-next-gen-cyber-offense
# run agents over real networks against real targets, flaky by nature;
# their seam is exactly typed tools plus this resilience-and-timeout
# stack. And every project on the board will one day demo live in front
# of brass: the difference between "it crashed" and "it degraded, said
# so, and recovered" is this tutorial.
#
# Next: tutorial 08, 08_many_hands.py. One planner turn, many tool
# calls, batched dispatch and side-effect-aware scheduling.
