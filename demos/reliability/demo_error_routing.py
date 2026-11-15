# <REVIEWED_APPROVED>
# demos/reliability/demo_error_routing.py
"""
Every failure out of arun is a typed FairlibError, and its kind chooses the action.

Overview:
    Five agent runs share one except clause. The first agent's model is a
    ChatModel over an OllamaAdapter that points at a local port where nothing
    listens. The second points at the same port with max_retries=2, so the
    model resends twice before the same failure leaves. The third's points at
    a local server, opened by this demo, that accepts the connection and never
    answers; the model's 2 second timeout ends the wait. The fourth run hands
    arun an assistant Message instead of a user request. The fifth asks a real
    model a question and gets an answer. Each failure is caught as a FairlibError
    and routed on its type and its kind to the action this application takes.

Teaches:
    - FairlibError: the base class every failure out of arun shares, so one
        except clause catches them all
    - DegradedResponse.kind: CONNECTION when nothing answers, TIMEOUT when the
        model's deadline ends a call that hangs; retryable and
        should_compress follow from the kind
    - ChatModel(OllamaAdapter(host=...), timeout=...): the server the adapter
        calls and the wall-clock deadline of every call
    - ChatModel(..., max_retries=...) and ModelRetryEvent: how many times a
        retryable failure is resent, and what each resend publishes before its
        wait
    - DegradedResponseEvent: emitted on the agent's bus before the error
        leaves arun
    - InvalidAgentInputError: arun refuses a Message whose role is not user,
        before any model call

You will see:
    For each failing run the event the agent emitted, if any (the refused
    input emits none), the error's type and message, how long the run took
    (about 2 s for the silent server, not a hang), and the action chosen for
    it. The run with max_retries first prints each resend's attempt, kind and
    delay, then ends in the same CONNECTION failure as the first. Then the
    model's answer to the last run.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/reliability/demo_error_routing.py
"""

import asyncio
import os
import socket
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fairlib import (
    ChatModel,
    DegradedResponse,
    DegradedResponseEvent,
    FairlibError,
    HuggingFaceAdapter,
    InvalidAgentInputError,
    Message,
    ModelRetryEvent,
    OllamaAdapter,
    ReActPlanner,
    SimpleAgent,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
TIMEOUT_SECONDS = 2.0


def choose_action(error: FairlibError) -> str:
    """The action this application takes for one failure, chosen by its type and kind.

    The kind is fairlib's classification of what went wrong. What to do about
    it is the application's decision, so this function is yours to write.
    """
    if isinstance(error, InvalidAgentInputError):
        return "the calling code passed a bad request: fix the caller"
    if isinstance(error, DegradedResponse):
        if error.kind is DegradedResponse.Kind.CONNECTION:
            return "no server answered: check the host in settings and start it"
        if error.kind is DegradedResponse.Kind.TIMEOUT:
            return "the provider is too slow: tell the user to try again later"
        if error.should_compress:
            return "the request is too large: shorten the conversation"
        if error.retryable:
            return "a transient provider failure: tell the user to try again later"
        return "a permanent provider failure: report it to the operator"
    return "not routed here: log it with the run's trace and stop"


def show_degraded_event(event: DegradedResponseEvent) -> None:
    """Print the event the agent emits before a DegradedResponse leaves arun."""
    print(
        f"  [event] DegradedResponseEvent kind={event.kind} "
        f"provider={event.provider} retryable={event.retryable} "
        f"should_compress={event.should_compress}"
    )


def show_retry(event: ModelRetryEvent) -> None:
    """Print the event the model publishes before it resends a failed call."""
    print(
        f"  [event] ModelRetryEvent attempt {event.retry_attempt} of "
        f"{event.max_retries} kind={event.kind} delay={event.delay_seconds} s"
    )


def build_agent(llm: ChatModel) -> SimpleAgent:
    """An agent with no tools over llm, printing its degraded and retry events."""
    agent = SimpleAgent(llm=llm, planner=ReActPlanner(llm), max_steps=3)
    agent.events.subscribe(DegradedResponseEvent, show_degraded_event)
    agent.events.subscribe(ModelRetryEvent, show_retry)
    return agent


def free_port() -> int:
    """A local port with nothing listening on it: bound once to find it, then released."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@asynccontextmanager
async def silent_server() -> AsyncGenerator[int, None]:
    """A local TCP server that accepts every connection and never answers.

    It yields its port. On exit it closes the connections it held and stops.
    """
    held = []

    async def accept_and_say_nothing(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        held.append(writer)

    server = await asyncio.start_server(accept_and_say_nothing, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        for writer in held:
            writer.close()
        server.close()
        await server.wait_closed()


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    model = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 128}
    )

    async with silent_server() as silent_port:
        dead_host = f"http://127.0.0.1:{free_port()}"
        nothing_listens = ChatModel(
            OllamaAdapter(host=dead_host), timeout=TIMEOUT_SECONDS
        )
        resends_first = ChatModel(OllamaAdapter(host=dead_host), max_retries=2)
        never_answers = ChatModel(
            OllamaAdapter(host=f"http://127.0.0.1:{silent_port}"),
            timeout=TIMEOUT_SECONDS,
        )
        runs = [
            ("Nothing listens at the adapter's host", nothing_listens, "Say hello."),
            ("The same host, resending twice first", resends_first, "Say hello."),
            ("The server accepts and never answers", never_answers, "Say hello."),
            (
                "The request is an assistant message, not a user's",
                model,
                Message.assistant("Say hello."),
            ),
            (
                "A real model answers",
                model,
                "In one sentence, why does a library raise a typed error for each kind of failure instead of one generic error?",
            ),
        ]

        for title, llm, request in runs:
            print(f"\nRun: {title}")
            agent = build_agent(llm)
            start = time.monotonic()
            try:
                answer = await agent.arun(request)
            except FairlibError as error:
                elapsed = time.monotonic() - start
                print(f"  Caught {type(error).__name__} after {elapsed:.1f} s")
                print(f"  Message: {error}")
                print(f"  Action: {choose_action(error)}")
            else:
                print(f"  Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
