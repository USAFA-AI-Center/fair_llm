# <NOT_REVIEWED>
"""LoadBalancerAdapter under concurrent callers, on a loopback load manager stub.

The stub speaks the manager's wire (GET /supported_models, POST /chat) on
127.0.0.1 and answers each request by the call id in its last user message,
never by arrival order, so a retried request meets the same outcome and
every assertion is about the call, not the scheduling. Each property runs
on the sync entry (one thread per caller), the async entry (tasks on one
loop) and the stream entry (consume_model_stream over astream).
"""

import asyncio
import contextvars
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, List, Optional

import pytest

from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import BudgetExceededError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, ModelStreamEndEvent, StreamSource
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import request_digest
from fairlib.core.streaming import consume_model_stream
from fairlib.modules.mal import load_balancer_adapter as lb_module
from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
from tests.wall_clock import within

MODEL = "stub-model"
MODES = ["sync", "async", "stream"]
_RATES = CostRates(usd_per_prompt_token=1e-6, usd_per_completion_token=2e-6)


def _usage_of(call_id: int) -> Dict[str, int]:
    """The usage the stub reports for a call: distinct per call, so a crossed charge shows."""
    return {"prompt_tokens": call_id + 1, "completion_tokens": 2 * call_id + 1}


class _Stub:
    """A loopback load manager that answers each call by its id.

    script maps a call id to an outcome: ok, busy (503), rate (429),
    error (500), malformed (a body that is not JSON), refusal (a billed
    refusal), drop (the connection closes with no reply) or stall (no reply
    until the stub stops or ten seconds pass). together, when set, holds
    every chat request until that many are inside the stub at once.
    """

    def __init__(
        self,
        script: Callable[[int], str] = lambda call_id: "ok",
        together: int = 0,
    ) -> None:
        self.script = script
        self.hits: Counter = Counter()
        self.in_flight = 0
        self.peak = 0
        self._lock = threading.Lock()
        self._released = threading.Event()
        self._together = threading.Barrier(together, timeout=5.0) if together else None
        stub = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                stub._reply(self, 200, {"supported_models": [MODEL]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub._chat(self, body)

            def log_message(self, *args: object) -> None:
                pass

        class _Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 512

        self._server = _Server(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_port
        self._serving = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._serving.start()

    def stop(self) -> None:
        self._released.set()
        self._server.shutdown()
        self._server.server_close()

    @staticmethod
    def _reply(
        handler: BaseHTTPRequestHandler,
        status: int,
        body: object,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        handler.send_response(status)
        for name, value in (headers or {}).items():
            handler.send_header(name, value)
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def _chat(self, handler: BaseHTTPRequestHandler, body: dict) -> None:
        call_id = int(body["messages"][-1]["content"].split()[-1])
        with self._lock:
            self.hits[call_id] += 1
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            if self._together is not None:
                try:
                    self._together.wait()
                except threading.BrokenBarrierError:
                    self._reply(
                        handler, 500, {"error": "the calls did not arrive together"}
                    )
                    return
            self._answer(handler, call_id, self.script(call_id))
        finally:
            with self._lock:
                self.in_flight -= 1

    def _answer(
        self, handler: BaseHTTPRequestHandler, call_id: int, outcome: str
    ) -> None:
        if outcome == "drop":
            handler.close_connection = True
            return
        if outcome == "stall":
            self._released.wait(10.0)
            outcome = "ok"
        if outcome == "ok":
            self._reply(
                handler,
                200,
                {
                    "model": MODEL,
                    "choices": [
                        {
                            "message": {"content": f"reply {call_id}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": _usage_of(call_id),
                },
            )
        elif outcome == "refusal":
            self._reply(
                handler,
                200,
                {
                    "model": MODEL,
                    "choices": [{"message": {"content": None, "refusal": "No."}}],
                    "usage": _usage_of(call_id),
                },
            )
        elif outcome == "malformed":
            self._reply(handler, 200, b"<html>not json</html>")
        else:
            status = {"busy": 503, "rate": 429, "error": 500}[outcome]
            self._reply(
                handler, status, {"error": outcome}, headers={"Retry-After": "0"}
            )


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    """The adapter's retry back-off returns at once; the delays are recorded."""
    slept: List[float] = []

    async def back_off(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(lb_module, "back_off", back_off)
    return slept


@pytest.fixture
def stubs():
    """Builds stubs for a test and stops every one of them after it."""
    built: List[_Stub] = []

    def build(**kwargs: object) -> _Stub:
        stub = _Stub(**kwargs)  # type: ignore[arg-type]
        built.append(stub)
        return stub

    yield build
    for stub in built:
        stub.stop()


def _adapter(stub: _Stub, timeout: float = 10.0) -> ChatModel:
    return ChatModel(
        LoadBalancerAdapter("127.0.0.1", MODEL, port=stub.port, timeout=timeout)
    )


def _request(call_id: int) -> List[Message]:
    return [Message.user(f"call {call_id}")]


def _call_all(
    adapter: ChatModel,
    mode: str,
    call_ids: List[int],
    bus: Optional[AgentEventBus] = None,
) -> List[object]:
    """Every call at once on one entry; each outcome is a reply Message or the exception."""
    if mode == "sync":

        def one(call_id: int) -> object:
            try:
                return adapter.invoke(_request(call_id))
            except Exception as exc:
                return exc

        # Each caller thread runs in a copy of this context, as an agent's do,
        # so the budget in force reaches it.
        contexts = [contextvars.copy_context() for _ in call_ids]
        with ThreadPoolExecutor(max_workers=min(len(call_ids), 64)) as pool:
            return list(
                pool.map(
                    lambda context, call_id: context.run(one, call_id),
                    contexts,
                    call_ids,
                )
            )

    async def aone(call_id: int) -> object:
        if mode == "async":
            return await adapter.ainvoke(_request(call_id))
        result = await consume_model_stream(
            adapter, _request(call_id), events=bus, source=StreamSource.PLANNER
        )
        return Message.assistant(result.text, usage=result.usage)

    async def main() -> List[object]:
        return list(
            await asyncio.gather(*(aone(i) for i in call_ids), return_exceptions=True)
        )

    return asyncio.run(main())


def _kind(outcome: object) -> str:
    """A reply's content, or the DegradedResponse kind; anything else is named as untyped."""
    if isinstance(outcome, Message):
        return outcome.text
    if type(outcome) is DegradedResponse:
        return outcome.kind.value
    return f"untyped {type(outcome).__name__}"


@pytest.mark.parametrize("mode", MODES)
def test_concurrent_calls_reach_the_manager_together(mode, stubs):
    stub = stubs(together=16)
    adapter = _adapter(stub)
    outcomes = within(10, lambda: _call_all(adapter, mode, list(range(16))))
    assert [_kind(o) for o in outcomes] == [f"reply {i}" for i in range(16)]
    assert stub.peak == 16


@pytest.mark.parametrize("mode", MODES)
def test_every_call_is_sent_once_and_answered_with_its_own_reply(mode, stubs):
    stub = stubs()
    adapter = _adapter(stub)
    call_ids = list(range(64))
    outcomes = within(10, lambda: _call_all(adapter, mode, call_ids))
    assert [_kind(o) for o in outcomes] == [f"reply {i}" for i in call_ids]
    assert [o.usage for o in outcomes] == [  # type: ignore[union-attr]
        Usage(
            prompt_tokens=_usage_of(i)["prompt_tokens"],
            completion_tokens=_usage_of(i)["completion_tokens"],
            model=MODEL,
            done_reason=outcomes[i].usage.done_reason,  # type: ignore[union-attr]
            raw_done_reason=outcomes[i].usage.raw_done_reason,  # type: ignore[union-attr]
        )
        for i in call_ids
    ]
    assert stub.hits == Counter({i: 1 for i in call_ids})


# Each outcome the stub can answer with, and the kind the caller sees.
_FAULTS = {
    "ok": None,
    "busy": "server_error",
    "rate": "rate_limit",
    "error": "server_error",
    "malformed": "malformed_response",
    "refusal": "malformed_response",
    "drop": "connection",
    "stall": "timeout",
}
_FAULT_NAMES = list(_FAULTS)


@pytest.mark.parametrize("mode", MODES)
def test_a_fault_mix_ends_every_call_in_its_reply_or_its_typed_kind(mode, stubs):
    def script(call_id: int) -> str:
        return _FAULT_NAMES[call_id % len(_FAULT_NAMES)]

    stub = stubs(script=script)
    # The budget is what a stalled call spends, so it stays well inside the wall
    # clock limit below, and long beside a healthy batch on a loaded box (under
    # 0.6 s with four busy processes per core).
    adapter = _adapter(stub, timeout=3.0)
    call_ids = list(range(32))
    outcomes = within(10, lambda: _call_all(adapter, mode, call_ids))
    expected = [_FAULTS[script(i)] or f"reply {i}" for i in call_ids]
    assert [_kind(o) for o in outcomes] == expected


@pytest.mark.parametrize("mode", MODES)
def test_the_budget_is_exact_under_concurrent_calls(mode, stubs):
    def script(call_id: int) -> str:
        return ("ok", "refusal", "busy", "ok")[call_id % 4]

    stub = stubs(script=script)
    adapter = _adapter(stub)
    budget = CostBudget(rates=_RATES)
    with cost_budget_scope(budget):
        call_ids = list(range(32))
        outcomes = within(10, lambda: _call_all(adapter, mode, call_ids))
        charged = [i for i in call_ids if script(i) in ("ok", "refusal")]
        owed = sum(
            budget.cost_usd(
                _usage_of(i)["prompt_tokens"], _usage_of(i)["completion_tokens"]
            )
            for i in charged
        )
        assert [_kind(o) for o in outcomes].count("server_error") == 8
        assert budget.session_spent_usd == pytest.approx(owed, rel=1e-12)
        assert budget.reserved_usd == 0.0


def test_a_session_ceiling_refuses_concurrent_calls_typed(stubs):
    stub = stubs()
    adapter = _adapter(stub)
    budget = CostBudget(
        session_usd_ceiling=0.0015, rates=_RATES, estimated_completion_tokens=200
    )
    with cost_budget_scope(budget):
        outcomes = within(10, lambda: _call_all(adapter, "async", list(range(32))))
        replies = [o for o in outcomes if isinstance(o, Message)]
        refused = [o for o in outcomes if type(o) is BudgetExceededError]
        assert len(replies) + len(refused) == 32
        assert replies and refused
        assert budget.session_spent_usd <= 0.0015
        assert budget.reserved_usd == 0.0
        # A refused call never reached the manager.
        assert sum(stub.hits.values()) == len(replies)


@pytest.mark.parametrize("mode", MODES)
def test_past_admission_every_call_is_answered_or_refused_typed(mode, stubs):
    # The manager admits calls 0 to 7 and answers the rest busy, on every try.
    stub = stubs(script=lambda call_id: "ok" if call_id < 8 else "busy")
    adapter = _adapter(stub)
    call_ids = list(range(32))
    outcomes = within(10, lambda: _call_all(adapter, mode, call_ids))
    kinds = [_kind(o) for o in outcomes]
    assert kinds == [f"reply {i}" for i in range(8)] + ["server_error"] * 24
    assert all(
        o.status_code == 503 and o.retryable  # type: ignore[union-attr]
        for o in outcomes[8:]
    )


@pytest.mark.parametrize("mode", MODES)
def test_one_invocation_event_per_concurrent_call(mode, stubs):
    stub = stubs()
    adapter = _adapter(stub)
    bus = AgentEventBus()
    invocations: List[ModelInvocationEvent] = []
    stream_ends: List[ModelStreamEndEvent] = []
    lock = threading.Lock()

    def heard(store: list) -> Callable[[object], None]:
        def record(event: object) -> None:
            with lock:
                store.append(event)

        return record

    bus.subscribe(ModelInvocationEvent, heard(invocations))
    bus.subscribe(ModelStreamEndEvent, heard(stream_ends))
    adapter.bind_event_bus(bus)
    call_ids = list(range(24))
    within(10, lambda: _call_all(adapter, mode, call_ids, bus=bus))
    # A stream is accounted by its end event, and a whole call by its invocation.
    heard_events = stream_ends if mode == "stream" else invocations
    assert sorted(e.request_digest for e in heard_events) == sorted(
        request_digest(_request(i)) for i in call_ids
    )
    assert len(stream_ends) == (24 if mode == "stream" else 0)
    assert len(invocations) == (0 if mode == "stream" else 24)


@pytest.mark.parametrize("mode", MODES)
def test_a_manager_gone_after_construction_is_a_connection_failure(mode, stubs):
    stub = stubs()
    adapter = _adapter(stub)
    stub.stop()
    outcomes = within(10, lambda: _call_all(adapter, mode, list(range(4))))
    assert [_kind(o) for o in outcomes] == ["connection"] * 4
