# <NOT_REVIEWED>
"""One adapter serves calls from many event loops, shown with the real SDK clients.

Each provider adapter holds an async SDK client whose connection pool belongs to the
loop that opened it, and a caller may run each call on a fresh loop: asyncio.run
twice, ChatModel.invoke twice, or two threads at once. A mock cannot show what the
pool does across loops, so these tests point the real client at a real local server
with keep-alive on (http_stub) and read what arrives.
"""

import asyncio
import gc
import logging
import threading
import time
from typing import Any, Callable, Iterator, List, Tuple

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.message import Message
from tests.modules.mal.http_stub import REPLY_TEXT, Stub, running_stub

# The bound on one call, past which the test fails instead of holding the run.
CALL_SECONDS = 10.0
# The bound on a thread that runs calls, comfortably over its calls' own bounds.
THREAD_SECONDS = 40.0


def _openai(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("openai", reason="openai SDK not installed")
    from fairlib.modules.mal.openai_adapter import OpenAIAdapter

    monkeypatch.setenv("OPENAI_BASE_URL", stub.url)
    return OpenAIAdapter(api_key="stub-key", model_name="stub", timeout=CALL_SECONDS)


def _anthropic(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("anthropic", reason="anthropic SDK not installed")
    from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub.url)
    return AnthropicAdapter(api_key="stub-key", model_name="stub", timeout=CALL_SECONDS)


def _gemini(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("google.genai", reason="google-genai SDK not installed")
    from fairlib.modules.mal.gemini_adapter import GeminiAdapter

    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", stub.url)
    return GeminiAdapter(api_key="stub-key", model_name="stub", timeout=CALL_SECONDS)


def _gemini_on_httpx(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Gemini as the gemini extra installs it: aiohttp is not among its requirements."""
    adapter = _gemini(stub, monkeypatch)
    monkeypatch.setattr("google.genai._api_client.has_aiohttp", False)
    return adapter


def _ollama(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> Any:
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    return OllamaAdapter(model_name="stub", host=stub.url, timeout=CALL_SECONDS)


def _load_balancer(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> Any:
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

    return LoadBalancerAdapter(
        "127.0.0.1", "stub", port=stub.server_address[1], timeout=CALL_SECONDS
    )


@pytest.fixture(
    params=[_openai, _anthropic, _gemini, _gemini_on_httpx, _ollama, _load_balancer],
    ids=["openai", "anthropic", "gemini", "gemini-httpx", "ollama", "load-balancer"],
)
def served(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> Iterator[Tuple[ChatModel, Stub]]:
    """A ChatModel over one real SDK client aimed at a local server, and that server.

    After the test no task of the SDK's teardown may have failed unseen.
    """
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with running_stub() as stub:
        model = ChatModel(request.param(stub, monkeypatch))
        with caplog.at_level(logging.ERROR, logger="asyncio"):
            yield model, stub
            gc.collect()
    assert [r.getMessage() for r in caplog.records if r.name == "asyncio"] == []


async def _whole(llm: ChatModel) -> str:
    reply = await asyncio.wait_for(llm.ainvoke([Message.user("hi")]), CALL_SECONDS)
    return reply.text


async def _streamed(llm: ChatModel) -> str:
    async def read() -> str:
        return "".join(
            [chunk.text async for chunk in llm.astream([Message.user("hi")])]
        )

    return await asyncio.wait_for(read(), CALL_SECONDS)


def _on_a_thread(body: Callable[[], Any]) -> Any:
    """The body's value, run on a daemon thread with a bound, so a hang fails the test."""
    outcome: List[Any] = []
    failure: List[BaseException] = []

    def run() -> None:
        try:
            outcome.append(body())
        except BaseException as exc:  # noqa: BLE001 - read by the test
            failure.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(THREAD_SECONDS)
    assert not thread.is_alive(), f"the call was still running after {THREAD_SECONDS}s"
    if failure:
        raise failure[0]
    return outcome[0]


@pytest.mark.parametrize("read", [_whole, _streamed], ids=["whole", "streamed"])
def test_two_asyncio_runs_in_a_row(served: Tuple[ChatModel, Stub], read: Any) -> None:
    llm, stub = served

    def body() -> List[str]:
        return [asyncio.run(read(llm)), asyncio.run(read(llm))]

    assert _on_a_thread(body) == [REPLY_TEXT, REPLY_TEXT]
    assert len(stub.bodies()) == 2


def test_two_sync_invokes_in_a_row(served: Tuple[ChatModel, Stub]) -> None:
    llm, stub = served

    def body() -> List[str]:
        return [
            llm.invoke([Message.user("hi")]).text,
            llm.invoke([Message.user("hi")]).text,
        ]

    assert _on_a_thread(body) == [REPLY_TEXT, REPLY_TEXT]
    assert len(stub.bodies()) == 2


def test_two_sync_streams_in_a_row(served: Tuple[ChatModel, Stub]) -> None:
    llm, stub = served

    def body() -> List[str]:
        return [
            "".join(chunk.text for chunk in llm.stream([Message.user("hi")])),
            "".join(chunk.text for chunk in llm.stream([Message.user("hi")])),
        ]

    assert _on_a_thread(body) == [REPLY_TEXT, REPLY_TEXT]
    assert len(stub.bodies()) == 2


@pytest.mark.parametrize("read", [_whole, _streamed], ids=["whole", "streamed"])
def test_two_threads_each_on_its_own_loop_at_once(
    served: Tuple[ChatModel, Stub], read: Any
) -> None:
    llm, stub = served
    rounds = 5
    meet = threading.Barrier(2)

    async def many() -> List[str]:
        replies = []
        for _ in range(rounds):
            replies.append(await read(llm))
        return replies

    def one_thread() -> List[str]:
        meet.wait(CALL_SECONDS)
        return asyncio.run(many())

    results: List[Any] = [None, None]
    failures: List[BaseException] = []

    def run(slot: int) -> None:
        try:
            results[slot] = one_thread()
        except BaseException as exc:  # noqa: BLE001 - read by the test
            failures.append(exc)

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(THREAD_SECONDS * 2)
        assert not thread.is_alive(), "a thread's calls never ended"
    assert not failures, failures
    assert results == [[REPLY_TEXT] * rounds, [REPLY_TEXT] * rounds]
    assert len(stub.bodies()) == 2 * rounds


def test_a_caller_on_fresh_loops_keeps_no_more_than_one_spent_connection(
    served: Tuple[ChatModel, Stub],
) -> None:
    llm, stub = served

    def body() -> None:
        for _ in range(5):
            asyncio.run(_whole(llm))

    _on_a_thread(body)
    deadline = time.monotonic() + CALL_SECONDS
    while time.monotonic() < deadline:
        gc.collect()
        if stub.open_connections <= 1:
            break
        time.sleep(0.05)
    assert stub.open_connections <= 1
    assert len(stub.bodies()) == 5
