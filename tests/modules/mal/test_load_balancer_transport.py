# <NOT_REVIEWED>
"""LoadBalancerAdapter's transport: one async path, bounded by the timeout, on every call entry.

The rows run against the loopback manager stub of the concurrency tests,
with a few outcomes of their own: a reply that trickles in, a request held
until the caller closes it, and a busy answer with a long Retry-After.
"""

import asyncio
import json
import logging
import select
import socket
import ssl
import threading
import time
from concurrent.futures import Future
from typing import Any, Coroutine, Dict, List, Optional
from unittest.mock import AsyncMock

import httpx
import pytest

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.message import Message
from fairlib.modules.mal import load_balancer_adapter as lb_module
from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
from fairlib.modules.mal.resilience import Resilience
from tests.modules.mal.lb_transport import json_response, patched_transport
from tests.modules.mal.test_load_balancer_concurrency import (
    MODEL,
    _call_all,
    _kind,
    _request,
    _Stub,
    _usage_of,
)
from tests.wall_clock import within

MODES = ["sync", "async", "stream"]
# Room for scheduling on a loaded host; a call that retried or waited a
# second attempt takes at least twice its timeout.
_SLACK = 0.35


class _Manager(_Stub):
    """The stub, with outcomes for the transport rows.

    trickle sends a reply one slice every 0.1 s (2 s in all); hold keeps
    the request open until the caller closes the connection (or 3 s pass)
    and records the close; gated answers once the test sets gate (or 5 s
    pass); busy_slow and busy_long answer 503 with a Retry-After of 0.3 s
    and 5 s.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.arrived = threading.Event()
        self.closed_by_caller = threading.Event()
        # A "gated" request is answered once the test sets this event.
        self.gate = threading.Event()
        # When set, replies speak HTTP/1.1 without "Connection: close", so the
        # caller pools the connection, and the manager then closes it.
        self.close_after_reply = False
        super().__init__(*args, **kwargs)

    def _answer(self, handler: Any, call_id: int, outcome: str) -> None:
        if self.close_after_reply:
            handler.protocol_version = "HTTP/1.1"
            super()._answer(handler, call_id, outcome)
            handler.wfile.flush()
            handler.close_connection = True
        elif outcome == "trickle":
            self._trickle(handler, call_id)
        elif outcome == "hold":
            self._hold(handler, call_id)
        elif outcome == "gated":
            self.arrived.set()
            self.gate.wait(5.0)
            super()._answer(handler, call_id, "ok")
        elif outcome in ("busy_slow", "busy_long"):
            delay = "0.3" if outcome == "busy_slow" else "5"
            self._reply(handler, 503, {"error": "busy"}, {"Retry-After": delay})
        else:
            super()._answer(handler, call_id, outcome)

    def _trickle(self, handler: Any, call_id: int) -> None:
        body = json.dumps(
            {
                "model": MODEL,
                "choices": [{"message": {"content": f"reply {call_id}"}}],
                "usage": _usage_of(call_id),
            }
        ).encode()
        try:
            handler.send_response(200)
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.flush()
            step = max(1, len(body) // 20)
            for start in range(0, len(body), step):
                handler.wfile.write(body[start : start + step])
                handler.wfile.flush()
                time.sleep(0.1)
        except OSError:
            pass

    def _hold(self, handler: Any, call_id: int) -> None:
        self.arrived.set()
        connection = handler.connection
        until = time.monotonic() + 3.0
        while time.monotonic() < until:
            readable, _, _ = select.select([connection], [], [], 0.02)
            if readable:
                try:
                    if connection.recv(1, socket.MSG_PEEK) == b"":
                        self.closed_by_caller.set()
                        return
                except OSError:
                    self.closed_by_caller.set()
                    return
        super()._answer(handler, call_id, "ok")


@pytest.fixture
def managers():
    """Builds managers for a test and stops every one of them after it."""
    built: List[_Manager] = []

    def build(**kwargs: Any) -> _Manager:
        manager = _Manager(**kwargs)
        built.append(manager)
        return manager

    yield build
    for manager in built:
        manager.stop()


def _adapter(manager: _Stub, timeout: Optional[float] = 10.0) -> LoadBalancerAdapter:
    return LoadBalancerAdapter(
        manager_ip="127.0.0.1",
        port=manager.port,
        model=MODEL,
        timeout=timeout,
        preload_model=False,
        verbose=False,
    )


def _one(adapter: LoadBalancerAdapter, mode: str, call_id: int) -> object:
    return _call_all(adapter, mode, [call_id])[0]


def _caught_any(call: Any) -> object:
    """call's result, or the exception it raised."""
    try:
        return call()
    except Exception as exc:
        return exc


async def _drained(stream: Any) -> List[Any]:
    return [chunk async for chunk in stream]


def _caught(call: Any) -> object:
    """call's result, or the DegradedResponse it raised."""
    try:
        return call()
    except DegradedResponse as exc:
        return exc


@pytest.mark.parametrize("mode", ["async", "stream"])
def test_calls_far_above_a_connection_pool_reach_the_manager_together(mode, managers):
    manager = managers(together=120)
    adapter = _adapter(manager)
    call_ids = list(range(120))
    outcomes = within(15, lambda: _call_all(adapter, mode, call_ids))
    assert [_kind(o) for o in outcomes] == [f"reply {i}" for i in call_ids]
    assert manager.peak == 120


@pytest.mark.parametrize("mode", MODES)
def test_the_timeout_bounds_the_whole_call(mode, managers):
    manager = managers(script=lambda call_id: "stall")
    adapter = _adapter(manager, timeout=0.5)
    began = time.monotonic()
    outcome = within(10, lambda: _one(adapter, mode, 0))
    elapsed = time.monotonic() - began
    assert _kind(outcome) == "timeout"
    assert elapsed < 0.5 + _SLACK


def test_a_reply_that_trickles_in_ends_at_the_deadline(managers):
    manager = managers(script=lambda call_id: "trickle")
    adapter = _adapter(manager, timeout=0.5)
    began = time.monotonic()
    outcome = within(10, lambda: _one(adapter, "sync", 0))
    elapsed = time.monotonic() - began
    assert _kind(outcome) == "timeout"
    assert elapsed < 0.5 + _SLACK


@pytest.mark.parametrize("entry", ["ainvoke", "astream"])
def test_a_cancelled_call_closes_its_request_and_is_not_charged(entry, managers):
    manager = managers(script=lambda call_id: "hold")
    adapter = _adapter(manager)
    budget = CostBudget(
        rates=CostRates(usd_per_prompt_token=1e-6, usd_per_completion_token=1e-6)
    )
    adapter.bind_cost_budget(budget)

    async def call() -> None:
        if entry == "ainvoke":
            await adapter.ainvoke(_request(0))
        else:
            async for _ in adapter.astream(_request(0)):
                pass

    async def main() -> None:
        task = asyncio.ensure_future(call())
        arrived = await asyncio.to_thread(manager.arrived.wait, 5.0)
        assert arrived
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    within(10, lambda: asyncio.run(main()))
    assert manager.closed_by_caller.wait(1.0)
    # Nothing is charged afterwards either: the request did not complete.
    time.sleep(0.2)
    assert budget.session_spent_usd == 0.0
    assert budget.reserved_usd == 0.0


def test_the_breaker_refuses_every_call_entry_once_open(managers, monkeypatch):
    monkeypatch.setattr(lb_module, "back_off", AsyncMock())
    manager = managers()
    adapter = _adapter(manager)
    manager.stop()
    adapter._resilience = Resilience(
        provider="load_balancer",
        timeout=10.0,
        breaker=CircuitBreakerRegistry(enabled=True, failure_threshold=1),
        emit=adapter._emit_event,
    )
    first = within(10, lambda: _one(adapter, "sync", 0))
    assert _kind(first) == "connection"

    async def astreamed() -> object:
        try:
            async for chunk in adapter.astream(_request(1)):
                return chunk
        except DegradedResponse as exc:
            return exc
        return None

    def caught(call: Any) -> object:
        try:
            return call()
        except DegradedResponse as exc:
            return exc

    outcomes = [
        caught(lambda: adapter.invoke(_request(1))),
        caught(lambda: asyncio.run(adapter.ainvoke(_request(1)))),
        caught(lambda: list(adapter.stream(_request(1)))),
        asyncio.run(astreamed()),
    ]
    assert [_kind(o) for o in outcomes] == ["circuit_open"] * 4


def test_a_back_off_holds_no_worker(managers):
    # The manager answers every first try busy, with a Retry-After of 0.3 s,
    # and holds each wave until all 64 calls are inside it.
    holder: dict = {}

    def script(call_id: int) -> str:
        return "busy_slow" if holder["manager"].hits[call_id] == 1 else "ok"

    manager = managers(script=script, together=64)
    holder["manager"] = manager
    adapter = _adapter(manager)
    call_ids = list(range(64))

    async def main() -> tuple:
        ticks = 0
        done = False

        async def tick() -> None:
            nonlocal ticks
            while not done:
                ticks += 1
                await asyncio.sleep(0.01)

        ticker = asyncio.ensure_future(tick())
        outcomes = await asyncio.gather(
            *(adapter.ainvoke(_request(i)) for i in call_ids), return_exceptions=True
        )
        done = True
        await ticker
        return outcomes, ticks

    outcomes, ticks = within(15, lambda: asyncio.run(main()))
    assert [_kind(o) for o in outcomes] == [f"reply {i}" for i in call_ids]
    assert all(manager.hits[i] == 2 for i in call_ids)
    assert manager.peak == 64
    assert ticks >= 10


def test_a_back_off_that_would_end_past_the_deadline_is_not_slept(managers):
    manager = managers(script=lambda call_id: "busy_long")
    adapter = _adapter(manager, timeout=0.5)
    began = time.monotonic()
    outcome = within(10, lambda: _one(adapter, "async", 0))
    elapsed = time.monotonic() - began
    assert type(outcome) is DegradedResponse
    assert outcome.kind is DegradedResponse.Kind.SERVER_ERROR
    assert outcome.status_code == 503
    # The header's 5 s is bounded by the timeout, and that back-off would
    # end past the deadline, so the call ends with the busy answer at once.
    assert outcome.retry_after == 0.5
    # One request reached the manager, so no back-off was waited; the call
    # ended inside its own timeout.
    assert manager.hits[0] == 1
    assert elapsed < 0.5 + _SLACK


def test_the_synchronous_client_is_built_with_no_connection_cap():
    with patched_transport() as transport:
        transport.get.return_value = json_response({"supported_models": [MODEL]})
        adapter = LoadBalancerAdapter(
            manager_ip="10.0.0.1", model=MODEL, preload_model=False, verbose=False
        )
        adapter.get_health_status()
    assert len(transport.sync_clients) == 2
    for built in transport.sync_clients:
        assert built["limits"].max_connections is None
        assert built["limits"].max_keepalive_connections is None
        assert built["timeout"] == 30.0


def test_the_asynchronous_client_is_built_with_no_connection_cap():
    with patched_transport() as transport:
        transport.get.return_value = json_response({"supported_models": [MODEL]})
        LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model=MODEL,
            timeout=12.0,
            preload_model=False,
            verbose=False,
        )
    assert len(transport.async_clients) == 1
    built = transport.async_clients[0]
    assert built["limits"].max_connections is None
    assert built["limits"].max_keepalive_connections is None
    assert built["timeout"] == 12.0


@pytest.mark.parametrize("entry", ["invoke", "stream"])
def test_a_sync_entry_works_from_a_running_event_loop(entry, managers):
    manager = managers(script=lambda call_id: "ok" if call_id == 3 else "stall")
    adapter = _adapter(manager, timeout=0.5)

    def call(call_id: int) -> object:
        try:
            if entry == "invoke":
                return adapter.invoke(_request(call_id))
            return list(adapter.stream(_request(call_id)))[0]
        except DegradedResponse as exc:
            return exc

    async def main() -> tuple:
        replied = call(3)
        began = time.monotonic()
        stalled = call(4)
        return replied, stalled, time.monotonic() - began

    replied, stalled, elapsed = within(10, lambda: asyncio.run(main()))
    assert isinstance(replied, Message)
    assert replied.content == "reply 3"
    # A stalled call from the loop still ends at its deadline.
    assert _kind(stalled) == "timeout"
    assert elapsed < 0.5 + _SLACK


# The retry policy: a request is retried once only when it was never sent,
# or when the manager answered that it did not process it (503, 429).


def _scripted_adapter(transport: Any, *, verbose: bool = False) -> LoadBalancerAdapter:
    transport.get.return_value = json_response({"supported_models": [MODEL]})
    return LoadBalancerAdapter(
        manager_ip="10.0.0.1",
        model=MODEL,
        timeout=10.0,
        preload_model=False,
        verbose=verbose,
    )


def _reply() -> Any:
    return json_response({"choices": [{"message": {"content": "retried"}}]})


def test_a_read_timeout_on_the_async_entry_is_final(monkeypatch):
    back_off = AsyncMock()
    monkeypatch.setattr(lb_module, "back_off", back_off)
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        transport.post.side_effect = [httpx.ReadTimeout("read timed out"), _reply()]
        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(adapter.ainvoke(_request(0)))
    assert caught.value.kind is DegradedResponse.Kind.TIMEOUT
    assert transport.post.call_count == 1
    back_off.assert_not_called()


def test_a_connect_timeout_is_retried_once(monkeypatch):
    monkeypatch.setattr(lb_module, "back_off", AsyncMock())
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        transport.post.side_effect = [
            httpx.ConnectTimeout("connect timed out"),
            _reply(),
        ]
        reply = adapter.invoke(_request(0))
    assert reply.content == "retried"
    assert transport.post.call_count == 2


def test_a_connection_failure_is_retried_once_after_two_seconds(monkeypatch):
    back_off = AsyncMock()
    monkeypatch.setattr(lb_module, "back_off", back_off)
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        transport.post.side_effect = [httpx.ConnectError("refused"), _reply()]
        reply = adapter.invoke(_request(0))
    assert reply.content == "retried"
    assert transport.post.call_count == 2
    back_off.assert_called_once_with(2.0)


@pytest.mark.parametrize(
    ("raised", "kind"),
    [
        (httpx.ReadError("connection reset"), "connection"),
        (httpx.RemoteProtocolError("server disconnected"), "connection"),
        (httpx.WriteError("broken pipe"), "connection"),
        (httpx.WriteTimeout("write timed out"), "timeout"),
    ],
    ids=["read-error", "remote-protocol-error", "write-error", "write-timeout"],
)
def test_a_failure_after_the_request_was_sent_is_final(raised, kind, monkeypatch):
    back_off = AsyncMock()
    monkeypatch.setattr(lb_module, "back_off", back_off)
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        transport.post.side_effect = [raised, _reply()]
        outcome = _caught(lambda: adapter.invoke(_request(0)))
    assert _kind(outcome) == kind
    assert transport.post.call_count == 1
    back_off.assert_not_called()


@pytest.mark.parametrize("status", [500, 502, 504])
def test_a_server_error_the_work_may_have_run_behind_is_final(status, monkeypatch):
    back_off = AsyncMock()
    monkeypatch.setattr(lb_module, "back_off", back_off)
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        transport.post.side_effect = [
            json_response({"error": "forward failed"}, status_code=status),
            _reply(),
        ]
        outcome = _caught(lambda: adapter.invoke(_request(0)))
    assert _kind(outcome) == "server_error"
    assert outcome.status_code == status  # type: ignore[union-attr]
    assert transport.post.call_count == 1
    back_off.assert_not_called()


def _rate_limited(retry_after: Optional[str] = None) -> Any:
    response = json_response({"error": "throttled"}, status_code=429)
    if retry_after is not None:
        response.headers = {"Retry-After": retry_after}
    return response


@pytest.mark.parametrize(
    ("header", "cap", "delay"),
    [(None, 0.0, 2.0), ("3", 0.0, 3.0), ("1e308", 4.0, 4.0)],
    ids=["no-header-two-seconds", "retry-after-honoured", "retry-after-capped"],
)
def test_a_429_is_retried_once_after_its_back_off(header, cap, delay, monkeypatch):
    back_off = AsyncMock()
    monkeypatch.setattr(lb_module, "back_off", back_off)
    monkeypatch.setattr(lb_module, "limit_float", lambda *path: cap)
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        transport.post.side_effect = [_rate_limited(header), _reply()]
        reply = adapter.invoke(_request(0))
    assert reply.content == "retried"
    assert transport.post.call_count == 2
    back_off.assert_called_once_with(delay)


def test_a_final_429_carries_its_retry_after(monkeypatch):
    back_off = AsyncMock()
    monkeypatch.setattr(lb_module, "back_off", back_off)
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        transport.post.side_effect = [_rate_limited("3"), _rate_limited("3")]
        outcome = _caught(lambda: adapter.invoke(_request(0)))
    assert type(outcome) is DegradedResponse
    assert outcome.kind is DegradedResponse.Kind.RATE_LIMIT
    assert outcome.status_code == 429
    assert outcome.retry_after == 3.0
    assert transport.post.call_count == 2
    back_off.assert_called_once_with(3.0)


def test_a_429_whose_back_off_would_end_past_the_deadline_is_not_slept(monkeypatch):
    back_off = AsyncMock()
    monkeypatch.setattr(lb_module, "back_off", back_off)
    monkeypatch.setattr(lb_module, "limit_float", lambda *path: 0.0)
    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
        adapter.timeout = 0.5
        transport.post.side_effect = [_rate_limited("5"), _reply()]
        outcome = _caught(lambda: adapter.invoke(_request(0)))
    assert type(outcome) is DegradedResponse
    assert outcome.kind is DegradedResponse.Kind.RATE_LIMIT
    # The header's 5 s is bounded by the 0.5 s timeout, which would still
    # end past the deadline, so the refusal ends the call at once.
    assert outcome.retry_after == 0.5
    assert transport.post.call_count == 1
    back_off.assert_not_called()


@pytest.mark.parametrize("entry", ["ainvoke", "health"])
def test_a_manager_url_edited_after_construction_fails_typed(entry, managers):
    manager = managers()
    adapter = _adapter(manager)
    adapter.base_url = f"http://127.0.0.1:{manager.port}x"
    if entry == "ainvoke":
        outcome = _caught(lambda: asyncio.run(adapter.ainvoke(_request(0))))
    else:
        outcome = _caught(adapter.get_health_status)
    assert isinstance(outcome, DegradedResponse)
    assert manager.hits == {}


def test_a_client_that_raises_outside_httpx_fails_typed():
    class _WrongLoopClient:
        async def post(self, url: str, **kwargs: Any) -> Any:
            raise RuntimeError("bound to a different event loop")

    with patched_transport() as transport:
        adapter = _scripted_adapter(transport)
    adapter.client = _WrongLoopClient()
    outcome = _caught(lambda: asyncio.run(adapter.ainvoke(_request(0))))
    assert type(outcome) is DegradedResponse
    assert "different event loop" in (outcome.raw_output or "")


class _LoopThread:
    """An event loop running on a named thread of its own, for calls from two loops at once."""

    def __init__(self, name: str) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self.loop.run_forever, name=name, daemon=True
        )
        self._thread.start()

    def submit(self, coro: Coroutine[Any, Any, Any]) -> "Future[Any]":
        return asyncio.run_coroutine_threadsafe(_outcome(coro), self.loop)

    def run(self, coro: Coroutine[Any, Any, Any]) -> object:
        return self.submit(coro).result(10.0)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(5.0)
        self.loop.close()


async def _outcome(coro: Coroutine[Any, Any, Any]) -> object:
    """The coroutine's result, or the exception it raised."""
    try:
        return await coro
    except Exception as exc:
        return exc


class _ParkedSetter(LoadBalancerAdapter):
    """A balancer whose client attribute parks the thread named B inside its setter.

    While park is set, a write of the client from thread B signals inside
    and waits for go, which opens the window between replacing the client
    and storing it that a second loop could otherwise slip through. Every
    client it builds records, in posts, the loop each of its requests was
    sent from.
    """

    def _new_client(self) -> Any:
        client = super()._new_client()
        send = client.post
        posts = self.__dict__.setdefault("posts", [])

        async def post(*args: Any, **kwargs: Any) -> Any:
            posts.append((client, asyncio.get_running_loop()))
            return await send(*args, **kwargs)

        client.post = post
        return client

    @property  # type: ignore[override]
    def client(self) -> Any:
        return self.__dict__["client"]

    @client.setter
    def client(self, value: Any) -> None:
        park: Optional[Dict[str, threading.Event]] = self.__dict__.get("park")
        if park is not None and threading.current_thread().name == "B":
            park["inside"].set()
            park["go"].wait(5.0)
        self.__dict__["client"] = value


def test_two_loops_racing_for_the_shared_client_keep_it_bound_to_its_loop(managers):
    manager = managers()
    adapter = _ParkedSetter(
        manager_ip="127.0.0.1",
        port=manager.port,
        model=MODEL,
        timeout=10.0,
        preload_model=False,
        verbose=False,
    )
    loop_a, loop_b = _LoopThread("A"), _LoopThread("B")
    try:
        first = loop_a.run(adapter.ainvoke(_request(0)))
        park = {"inside": threading.Event(), "go": threading.Event()}
        adapter.park = park  # type: ignore[attr-defined]
        # B's call replaces the client bound to loop A and parks before
        # storing it; A's next call arrives in that window.
        on_b = loop_b.submit(adapter.ainvoke(_request(1)))
        assert park["inside"].wait(5.0)
        on_a = loop_a.submit(adapter.ainvoke(_request(2)))
        time.sleep(0.2)
        park["go"].set()
        raced = [on_a.result(10.0), on_b.result(10.0)]
        adapter.park = None  # type: ignore[attr-defined]
        later = loop_a.run(adapter.ainvoke(_request(3)))
    finally:
        loop_a.stop()
        loop_b.stop()
    assert [_kind(o) for o in [first, *raced, later]] == [
        "reply 0",
        "reply 2",
        "reply 1",
        "reply 3",
    ]
    # An httpx client is bound to the loop it first sent from; none of
    # them was handed to a call on another loop.
    loops: Dict[int, set] = {}
    for client, loop in adapter.posts:  # type: ignore[attr-defined]
        loops.setdefault(id(client), set()).add(loop)
    assert len(adapter.posts) == 4  # type: ignore[attr-defined]
    assert all(len(seen) == 1 for seen in loops.values())


def test_a_client_replaced_by_another_loop_is_closed_on_its_own_loop(managers):
    manager = managers()
    adapter = _adapter(manager)
    built: List[httpx.AsyncClient] = []
    build = adapter._new_client

    def counted() -> httpx.AsyncClient:
        client = build()
        built.append(client)
        return client

    adapter._new_client = counted  # type: ignore[method-assign]
    adapter._client_binding._factory = counted
    loop_a, loop_b = _LoopThread("A"), _LoopThread("B")
    try:
        outcomes = []
        for call_id in range(6):
            loop = loop_a if call_id % 2 == 0 else loop_b
            outcomes.append(loop.run(adapter.ainvoke(_request(call_id))))
        # Each switch of loop replaced the client; every replaced one is
        # closed on the loop it belonged to, which is still running.
        until = time.monotonic() + 5.0
        while not all(client.is_closed for client in built[:-1]):
            assert time.monotonic() < until, "a replaced client was left open"
            time.sleep(0.02)
        current = adapter.client
    finally:
        loop_a.stop()
        loop_b.stop()
    assert [_kind(o) for o in outcomes] == [f"reply {i}" for i in range(6)]
    assert len(built) == 5
    assert current is built[-1] and not current.is_closed


def test_a_replaced_client_is_closed_only_after_the_call_holding_it_ends(managers):
    manager = managers(script=lambda call_id: "gated" if call_id == 0 else "ok")
    adapter = _adapter(manager)
    loop_a, loop_b = _LoopThread("A"), _LoopThread("B")
    try:
        held = loop_a.submit(adapter.ainvoke(_request(0)))
        assert manager.arrived.wait(5.0)
        holding = adapter.client
        other = loop_b.run(adapter.ainvoke(_request(1)))
        open_while_held = not holding.is_closed
        manager.gate.set()
        first = held.result(10.0)
        until = time.monotonic() + 5.0
        while not holding.is_closed:
            assert time.monotonic() < until, "the replaced client was left open"
            time.sleep(0.02)
    finally:
        manager.gate.set()
        loop_a.stop()
        loop_b.stop()
    assert open_while_held
    assert [_kind(first), _kind(other)] == ["reply 0", "reply 1"]
    assert adapter.client is not holding


class _FactoryFailed(Exception):
    """The error the failing client factory raises."""


def test_a_client_factory_that_fails_leaves_the_held_client_in_service(managers):
    manager = managers(script=lambda call_id: "gated" if call_id == 0 else "ok")
    adapter = _adapter(manager)

    def failing() -> httpx.AsyncClient:
        raise _FactoryFailed("no client")

    loop_a, loop_b = _LoopThread("A"), _LoopThread("B")
    try:
        held = loop_a.submit(adapter.ainvoke(_request(0)))
        assert manager.arrived.wait(5.0)
        holding = adapter.client
        # A call on loop B would replace the client loop A's call holds,
        # but building the new one fails.
        adapter._client_binding._factory = failing
        refused = loop_b.run(adapter.ainvoke(_request(1)))
        manager.gate.set()
        first = held.result(10.0)
        # The held client was never replaced, so the call that held it does
        # not close it and the next call on its loop still uses it.
        later = loop_a.run(adapter.ainvoke(_request(2)))
        closed = holding.is_closed
    finally:
        manager.gate.set()
        loop_a.stop()
        loop_b.stop()
    # The factory's failure reaches the caller as a ConfigurationError that
    # names its type and text, the raw error chained.
    assert type(refused) is ConfigurationError
    assert "_FactoryFailed: no client" in str(refused)
    assert type(refused.__cause__) is _FactoryFailed
    assert [_kind(first), _kind(later)] == ["reply 0", "reply 2"]
    assert adapter.client is holding
    assert not closed


def test_a_tls_context_that_cannot_be_built_refuses_the_call_typed(
    managers, break_tls_context
):
    manager = managers()
    adapter = _adapter(manager)
    holding = adapter.client

    async def bind() -> None:
        async with adapter._live_client():
            pass

    # The shared client is bound to a loop that has ended, so the next async
    # call builds a new one, and a synchronous call builds its own.
    asyncio.run(bind())
    expected = break_tls_context()
    outcomes = [
        _caught_any(lambda: asyncio.run(adapter.ainvoke(_request(0)))),
        _caught_any(lambda: asyncio.run(_drained(adapter.astream(_request(1))))),
        _caught_any(lambda: adapter.invoke(_request(2))),
    ]
    for outcome in outcomes:
        assert type(outcome) is ConfigurationError
        assert type(outcome.__cause__) is expected
        assert expected.__name__ in str(outcome)
    # No request was sent, and the held client is still the adapter's, open.
    assert manager.hits == {}
    assert adapter.client is holding
    assert not holding.is_closed


def test_a_tls_context_that_cannot_be_built_refuses_construction_typed(
    managers, break_tls_context
):
    manager = managers()
    expected = break_tls_context()
    with pytest.raises(ConfigurationError) as info:
        _adapter(manager)
    assert type(info.value.__cause__) is expected
    assert expected.__name__ in str(info.value)


def test_a_tls_context_that_cannot_be_built_refuses_the_manager_reads_typed(
    managers, break_tls_context
):
    manager = managers()
    adapter = _adapter(manager)
    holding = adapter.client
    expected = break_tls_context()
    # The manager reads build a synchronous client of their own per read.
    outcomes = [
        _caught_any(adapter.get_health_status),
        _caught_any(adapter.get_supported_models),
        _caught_any(adapter._validate_model),
    ]
    for outcome in outcomes:
        assert type(outcome) is ConfigurationError
        assert type(outcome.__cause__) is expected
        assert expected.__name__ in str(outcome)
    assert adapter.client is holding
    assert not holding.is_closed


def test_a_pooled_connection_the_manager_closed_is_not_reused(managers):
    # The manager closes every connection after its reply; the next call
    # opens a new one instead of failing on the closed socket.
    manager = managers()
    manager.close_after_reply = True
    adapter = _adapter(manager)

    async def main() -> list:
        first = await adapter.ainvoke(_request(0))
        await asyncio.sleep(0.1)
        second = await adapter.ainvoke(_request(1))
        return [first, second]

    outcomes = within(10, lambda: asyncio.run(main()))
    assert [_kind(o) for o in outcomes] == ["reply 0", "reply 1"]
    assert manager.hits == {0: 1, 1: 1}


def test_retry_lines_are_warnings_only_when_verbose(monkeypatch, caplog):
    monkeypatch.setattr(lb_module, "back_off", AsyncMock())
    busy = json_response({"error": "queue full"}, status_code=503)
    caplog.set_level(logging.DEBUG, logger=lb_module.__name__)
    with patched_transport() as transport:
        quiet = _scripted_adapter(transport, verbose=False)
        transport.post.side_effect = [busy, _reply()]
        quiet.invoke(_request(0))
        quiet_levels = {
            r.levelno for r in caplog.records if "Retrying" in r.getMessage()
        }
        caplog.clear()
        loud = _scripted_adapter(transport, verbose=True)
        transport.post.side_effect = [busy, _reply()]
        loud.invoke(_request(0))
        loud_levels = {
            r.levelno for r in caplog.records if "Retrying" in r.getMessage()
        }
    assert quiet_levels == {logging.DEBUG}
    assert loud_levels == {logging.WARNING}


def test_every_client_the_adapter_builds_shares_one_tls_context(monkeypatch, managers):
    # A synchronous call builds a client of its own; none of them, nor the
    # shared async client or the manager reads, builds a TLS context.
    verifies: List[Any] = []

    class RecordingAsyncClient(httpx.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            verifies.append(kwargs.get("verify"))
            super().__init__(**kwargs)

    class RecordingClient(httpx.Client):
        def __init__(self, **kwargs: Any) -> None:
            verifies.append(kwargs.get("verify"))
            super().__init__(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", RecordingAsyncClient)
    monkeypatch.setattr(httpx, "Client", RecordingClient)
    manager = managers()
    adapter = _adapter(manager)
    outcomes = within(
        10,
        lambda: (
            [_one(adapter, "sync", i) for i in range(3)] + [_one(adapter, "async", 3)]
        ),
    )
    adapter.get_supported_models()
    assert [_kind(o) for o in outcomes] == [f"reply {i}" for i in range(4)]
    # One construction read, the shared client, three per-call clients, one read.
    assert len(verifies) == 6
    assert isinstance(verifies[0], ssl.SSLContext)
    assert all(verify is verifies[0] for verify in verifies)
