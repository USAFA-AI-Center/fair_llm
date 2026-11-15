# <REVIEWED_APPROVED>
# demos/reliability/demo_circuit_breaker.py
"""
A circuit breaker makes a failing provider fail fast, then lets it recover.

Overview:
    The demo puts a small proxy, opened by this file, between an OllamaAdapter
    and the running Ollama server. While its outage lasts, the proxy answers
    every request with HTTP 503 after a one second pause, the way an
    overloaded server does. The ChatModel around that adapter is built inside
    settings_overlay with breaker.enabled set, so the ChatModel holds a circuit
    breaker around its calls and the adapter knows nothing of it. Five slow
    failures open the breaker, and the calls after that fail at once
    without reaching the network. main() then ends the outage, waits out the
    cooldown, and asks again: the breaker lets one probe request (the
    adapter's first request, which reads the model's details) through to
    the real server, the probe succeeds, the breaker closes, and the model
    answers.

Teaches:
    - breaker.enabled, breaker.failure_threshold, breaker.cooldown_seconds:
        the settings a ChatModel reads when it is built; settings_overlay sets
        them for the construction only
    - BreakerStateChangeEvent: one per state change ("closed", "open",
        "half_open"), heard on the agent's bus while a run calls the model
    - DegradedResponse.Kind.SERVER_ERROR: a 5xx answer, one of the kinds the
        breaker counts, with CONNECTION, TIMEOUT and RATE_LIMIT
    - DegradedResponse.Kind.CIRCUIT_OPEN: the call refused by an open
        breaker, raised before any request is sent; retry_after says how much
        cooldown is left

You will see:
    Five failed calls of about one second each and the breaker opening after
    the fifth, then three calls refused in a few milliseconds. After the
    outage ends and the cooldown passes, the breaker goes half-open, closes,
    and the model's answer is printed.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: Ollama on localhost:11434
    - Model: llama3.1:8b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/reliability/demo_circuit_breaker.py
"""

import asyncio
import os
import time

from fairlib import (
    BreakerStateChangeEvent,
    ChatModel,
    DegradedResponse,
    OllamaAdapter,
    ReActPlanner,
    SimpleAgent,
    settings_overlay,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "llama3.1:8b")
OLLAMA_PORT = 11434
FAILURE_THRESHOLD = 5
COOLDOWN_SECONDS = 10.0
OUTAGE_PAUSE_SECONDS = 1.0
QUESTION = "In one sentence, what does a circuit breaker do in software?"


class OutageProxy:
    """A local HTTP proxy in front of Ollama that can be in an outage.

    During the outage it reads each request and answers it with HTTP 503
    after a pause. Once end_outage is called, each new connection is
    forwarded byte for byte to Ollama. Use it with async with; on exit it
    closes every connection it holds and stops listening.
    """

    def __init__(self) -> None:
        self.in_outage = True
        self.url = ""
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()

    def end_outage(self) -> None:
        """Forward every new connection to Ollama from now on."""
        self.in_outage = False

    async def __aenter__(self) -> "OutageProxy":
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        for writer in list(self._writers):
            writer.close()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._writers.add(writer)
        try:
            if self.in_outage:
                await self._answer_503(reader, writer)
            else:
                await self._forward(reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self._writers.discard(writer)
            writer.close()

    async def _answer_503(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = 0
        for line in head.decode("latin-1").split("\r\n"):
            name, _, value = line.partition(":")
            if name.strip().lower() == "content-length":
                length = int(value)
        await reader.readexactly(length)
        await asyncio.sleep(OUTAGE_PAUSE_SECONDS)
        body = b"the provider is overloaded\n"
        writer.write(
            b"HTTP/1.1 503 Service Unavailable\r\n"
            b"Content-Type: text/plain\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n"
            b"Connection: close\r\n\r\n" + body
        )
        await writer.drain()

    async def _forward(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        upstream_reader, upstream_writer = await asyncio.open_connection(
            "127.0.0.1", OLLAMA_PORT
        )
        self._writers.add(upstream_writer)

        async def pipe(
            source: asyncio.StreamReader, sink: asyncio.StreamWriter
        ) -> None:
            while data := await source.read(65536):
                sink.write(data)
                await sink.drain()
            sink.close()

        try:
            await asyncio.gather(
                pipe(reader, upstream_writer), pipe(upstream_reader, writer)
            )
        finally:
            self._writers.discard(upstream_writer)
            upstream_writer.close()


def show_state_changes(changes: list[BreakerStateChangeEvent]) -> None:
    """Print the breaker transitions heard since the last call, then forget them."""
    for event in changes:
        print(
            f"  [event] breaker for {event.provider}: {event.old_state} -> "
            f"{event.new_state} ({event.failure_count} failures in the window)"
        )
    changes.clear()


def build_agent(llm: ChatModel, changes: list[BreakerStateChangeEvent]) -> SimpleAgent:
    """An agent with no tools over llm, collecting the breaker's state changes."""
    agent = SimpleAgent(llm=llm, planner=ReActPlanner(llm), max_steps=3)
    agent.events.subscribe(BreakerStateChangeEvent, changes.append)
    return agent


async def main() -> None:
    async with OutageProxy() as proxy:
        # The ChatModel reads the breaker settings when it is built, so the
        # overlay only has to cover its construction.
        with settings_overlay(
            {
                "breaker.enabled": True,
                "breaker.failure_threshold": FAILURE_THRESHOLD,
                "breaker.cooldown_seconds": COOLDOWN_SECONDS,
            }
        ):
            llm = ChatModel(
                OllamaAdapter(model_name=MODEL_NAME, host=proxy.url),
                options={"temperature": 0.0},
                timeout=300,
            )
        changes: list[BreakerStateChangeEvent] = []
        agent = build_agent(llm, changes)

        print(f"Step 1: the provider is in an outage ({MODEL_NAME} behind a proxy)")
        for number in range(1, FAILURE_THRESHOLD + 4):
            start = time.monotonic()
            try:
                await agent.arun(QUESTION)
            except DegradedResponse as error:
                elapsed = time.monotonic() - start
                line = f"  Call {number}: {error.kind.value} after {elapsed:.3f} s"
                if error.kind is DegradedResponse.Kind.CIRCUIT_OPEN:
                    line += f", retry after {error.retry_after:.1f} s"
                print(line)
            show_state_changes(changes)

        print("\nStep 2: the outage ends; the proxy forwards to Ollama")
        proxy.end_outage()

        print(f"\nStep 3: wait out the {COOLDOWN_SECONDS:.0f} s cooldown and ask again")
        await asyncio.sleep(COOLDOWN_SECONDS)
        start = time.monotonic()
        answer = await agent.arun(QUESTION)
        print(f"  Answer after {time.monotonic() - start:.1f} s: {answer}")
        show_state_changes(changes)


if __name__ == "__main__":
    asyncio.run(main())
