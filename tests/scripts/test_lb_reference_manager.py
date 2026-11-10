# <NOT_REVIEWED>
# tests/scripts/test_lb_reference_manager.py
"""The reference load manager the live load test runs LoadBalancerAdapter against.

The manager speaks the load balancer's wire on 127.0.0.1 and forwards each
chat request to the OpenAI-compatible endpoint of the backend with the
fewest requests in flight. These rows run it on its own event loop in a
background thread, in front of two fake Ollama backends that can hold their
replies, and talk to it through LoadBalancerAdapter and httpx.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from typing import Any, Dict, List

import httpx
import pytest
from aiohttp import web

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import DegradedResponse
from fairlib.core.message import Message
from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
from scripts import lb_reference_manager
from scripts.lb_reference_manager import ManagerConfig

MODEL = "llama3.1:8b"


class _Backend:
    """A fake Ollama backend: answers /v1/chat/completions, holding replies while held."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.bodies: List[Dict[str, Any]] = []
        self.in_flight = 0
        self.released = asyncio.Event()
        self.released.set()

    async def chat(self, request: web.Request) -> web.Response:
        self.bodies.append(await request.json())
        self.in_flight += 1
        try:
            await asyncio.wait_for(self.released.wait(), 10.0)
        finally:
            self.in_flight -= 1
        return web.json_response(
            {
                "model": MODEL,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": f"42 {self.name}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }
        )


class _Rig:
    """Two fake backends and the manager, served on one loop in a background thread."""

    def __init__(self, **knobs: Any) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()
        self._runners: List[web.AppRunner] = []
        self.backends = [_Backend("backend-0"), _Backend("backend-1")]
        urls = [self._run(self._serve(self._backend_app(b))) for b in self.backends]
        self.urls = urls
        self.config = ManagerConfig(backends=tuple(urls), model=MODEL, **knobs)
        manager = lb_reference_manager.build_app(self.config)
        self.url = self._run(self._serve(manager))
        self.port = int(self.url.rsplit(":", 1)[1])

    def _run(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(10.0)

    @staticmethod
    def _backend_app(backend: _Backend) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend.chat)
        return app

    async def _serve(self, app: web.Application) -> str:
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self._runners.append(runner)
        host, port = runner.addresses[0][:2]
        return f"http://{host}:{port}"

    def hold(self, *indexes: int) -> None:
        """Hold the replies of the given backends (every backend when none is named)."""
        for index in indexes or range(len(self.backends)):
            self.loop.call_soon_threadsafe(self.backends[index].released.clear)

    def release(self) -> None:
        for backend in self.backends:
            self.loop.call_soon_threadsafe(backend.released.set)

    def stats(self) -> Dict[str, Any]:
        return httpx.get(f"{self.url}/stats", timeout=5.0).json()

    def wait_in_flight(self, count: int) -> None:
        until = time.monotonic() + 5.0
        while self.stats()["in_flight"] != count:
            assert time.monotonic() < until, "the requests did not arrive"
            time.sleep(0.02)

    def stop(self) -> None:
        self.release()

        async def cleanup() -> None:
            for runner in reversed(self._runners):
                await runner.cleanup()

        self._run(cleanup())
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(5.0)
        self.loop.close()


@pytest.fixture
def rigs():
    built: List[_Rig] = []

    def build(**knobs: Any) -> _Rig:
        rig = _Rig(**knobs)
        built.append(rig)
        return rig

    yield build
    for rig in built:
        rig.stop()


def _chat(index: int) -> Dict[str, Any]:
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": f"call {index}"}],
        "max_tokens": 8,
    }


def _post_together(url: str, count: int) -> List[httpx.Response]:
    async def main() -> List[httpx.Response]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            return list(
                await asyncio.gather(
                    *(client.post(f"{url}/chat", json=_chat(i)) for i in range(count))
                )
            )

    return asyncio.run(main())


def _adapter(rig: _Rig) -> LoadBalancerAdapter:
    return LoadBalancerAdapter("127.0.0.1", MODEL, port=rig.port)


def test_the_manager_speaks_the_load_balancers_wire_and_reports_health(rigs):
    rig = rigs()
    adapter = _adapter(rig)
    reply = asyncio.run(
        ChatModel(adapter, timeout=10.0).ainvoke([Message.user("call 1")])
    )
    assert reply.text.startswith("42 backend-")
    assert reply.usage is not None and reply.usage.prompt_tokens == 5
    (body,) = [b for backend in rig.backends for b in backend.bodies]
    assert body["model"] == MODEL
    assert body["messages"][-1] == {"role": "user", "content": "call 1"}
    assert asyncio.run(adapter.get_health_status()) == {
        f"backend-{i}": {
            "status": "online",
            "model": MODEL,
            "url": rig.urls[i],
            "in_flight": 0,
        }
        for i in range(2)
    }


def test_requests_spread_to_the_backend_with_the_fewest_in_flight(rigs):
    rig = rigs()
    rig.hold()
    done: List[List[httpx.Response]] = []
    sender = threading.Thread(target=lambda: done.append(_post_together(rig.url, 8)))
    sender.start()
    rig.wait_in_flight(8)
    health = httpx.get(f"{rig.url}/health", timeout=5.0).json()
    assert [health[f"backend-{i}"]["in_flight"] for i in range(2)] == [4, 4]
    rig.release()
    sender.join(10.0)
    assert [r.status_code for r in done[0]] == [200] * 8
    per_backend = rig.stats()["per_backend"]
    assert [per_backend[f"backend-{i}"]["requests"] for i in range(2)] == [4, 4]


def _in_background(call: Any) -> tuple:
    """Run call on a thread of its own; the thread and the list its result lands in."""
    done: List[Any] = []
    thread = threading.Thread(target=lambda: done.append(call()))
    thread.start()
    return thread, done


def test_a_slow_backend_answers_late(rigs):
    rig = rigs(slow_backend=1, slow_seconds=0.4)
    # Backend 0 holds a first request, so the next one goes to backend 1.
    rig.hold(0)
    sender, _ = _in_background(lambda: _post_together(rig.url, 1))
    rig.wait_in_flight(1)
    began = time.monotonic()
    slow = httpx.post(f"{rig.url}/chat", json=_chat(1), timeout=5.0)
    slow_elapsed = time.monotonic() - began
    rig.release()
    sender.join(10.0)
    fast = httpx.post(f"{rig.url}/chat", json=_chat(2), timeout=5.0)
    assert slow.json()["choices"][0]["message"]["content"] == "42 backend-1"
    assert slow_elapsed >= 0.4
    # The reply names the backend that served it, so the fast backend's
    # answer is told from the slow one's without a wall-clock bound.
    assert fast.json()["choices"][0]["message"]["content"] == "42 backend-0"


def test_a_down_backend_answers_500_with_the_lab_managers_error_body(rigs):
    rig = rigs(down_backend=1)
    # Backend 0 holds a first request, so the next one goes to backend 1.
    rig.hold(0)
    sender, done = _in_background(lambda: _post_together(rig.url, 1))
    rig.wait_in_flight(1)
    failed = httpx.post(f"{rig.url}/chat", json=_chat(1), timeout=5.0)
    assert failed.status_code == 500
    assert set(failed.json()) == {"error"} and failed.json()["error"]
    assert rig.backends[1].bodies == []
    assert rig.stats()["per_backend"]["backend-1"]["failed"] == 1
    adapter = _adapter(rig)
    with pytest.raises(DegradedResponse) as caught:
        asyncio.run(ChatModel(adapter, timeout=10.0).ainvoke([Message.user("call 2")]))
    rig.release()
    sender.join(10.0)
    assert [r.status_code for r in done[0]] == [200]
    # The manager does not fail over, and the adapter does not retry a 500.
    assert caught.value.kind is DegradedResponse.Kind.SERVER_ERROR
    assert caught.value.status_code == 500
    assert rig.stats()["per_backend"]["backend-1"]["failed"] == 2


def test_admission_beyond_the_cap_is_a_503_with_retry_after_one(rigs):
    rig = rigs(admit=2)
    rig.hold()
    done: List[List[httpx.Response]] = []
    sender = threading.Thread(target=lambda: done.append(_post_together(rig.url, 2)))
    sender.start()
    rig.wait_in_flight(2)
    refused = httpx.post(f"{rig.url}/chat", json=_chat(9), timeout=5.0)
    assert refused.status_code == 503
    assert refused.headers["Retry-After"] == "1"
    assert refused.json() == {"error": "Node is busy, please try again"}
    rig.release()
    sender.join(10.0)
    assert [r.status_code for r in done[0]] == [200, 200]
    assert rig.stats()["refused"] == 1


def test_chat_down_serves_the_reads_and_closes_every_chat(rigs):
    rig = rigs(chat_down=True)
    adapter = _adapter(rig)
    assert set(asyncio.run(adapter.get_health_status())) == {"backend-0", "backend-1"}
    with pytest.raises(httpx.RemoteProtocolError):
        httpx.post(f"{rig.url}/chat", json=_chat(0), timeout=5.0)
    with pytest.raises(DegradedResponse) as caught:
        asyncio.run(ChatModel(adapter, timeout=10.0).ainvoke([Message.user("call 1")]))
    assert caught.value.kind is DegradedResponse.Kind.CONNECTION
    assert rig.stats()["dropped"] == 2
    assert [b.bodies for b in rig.backends] == [[], []]


def test_chat_down_closes_a_chat_whose_body_arrives_late_without_a_reset(
    rigs, monkeypatch
):
    """The body reaches the manager after its headers: the close is a FIN, not a reset.

    The manager's loop is held inside the handler while the body arrives, so
    the body sits unread in the socket's receive buffer when the handler runs.
    A socket closed with unread bytes is reset by the kernel; the client would
    see a reset instead of a connection closed without a reply.
    """
    entered = threading.Event()
    body_sent = threading.Event()
    chat = lb_reference_manager.ReferenceManager.chat

    async def held_chat(manager: Any, request: web.Request) -> web.StreamResponse:
        entered.set()
        body_sent.wait(5.0)
        time.sleep(0.05)
        return await chat(manager, request)

    monkeypatch.setattr(lb_reference_manager.ReferenceManager, "chat", held_chat)
    rig = rigs(chat_down=True)
    body = b'{"model": "llama3.1:8b", "messages": []}'
    head = (
        b"POST /chat HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", rig.port), timeout=5.0) as sock:
        sock.sendall(head)
        assert entered.wait(5.0)
        sock.sendall(body)
        body_sent.set()
        try:
            received: Any = sock.recv(1024)
        except ConnectionResetError as exc:
            received = exc
    assert received == b""
    assert rig.stats()["dropped"] == 1


def test_stats_report_the_peak_admitted_in_flight(rigs):
    rig = rigs(admit=5)
    rig.hold()
    done: List[List[httpx.Response]] = []
    sender = threading.Thread(target=lambda: done.append(_post_together(rig.url, 12)))
    sender.start()
    rig.wait_in_flight(5)
    # The seven beyond the cap are refused at once while the five are held.
    until = time.monotonic() + 5.0
    while rig.stats()["refused"] < 7:
        assert time.monotonic() < until
        time.sleep(0.02)
    rig.release()
    sender.join(10.0)
    stats = rig.stats()
    assert sorted(r.status_code for r in done[0]) == [200] * 5 + [503] * 7
    assert stats["peak_in_flight"] == 5
    assert stats["in_flight"] == 0
    assert stats["admitted"] == 5
    assert stats["refused"] == 7
