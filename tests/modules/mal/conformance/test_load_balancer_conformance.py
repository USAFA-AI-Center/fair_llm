# <NOT_REVIEWED>
# test_load_balancer_conformance.py

"""The LoadBalancerAdapter through the shared chat-model conformance suite.

The load manager does not stream, so the adapter yields one full-reply
chunk; that shape satisfies the streaming check because the single chunk
concatenates to the complete ainvoke content.
"""

import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from fairlib.conformance import (
    ChatModelConformanceCase,
    CheckStatus,
    acheck_chat_model_conformance,
)
from fairlib.core.message import (
    MediaBlock,
    Message,
    TextBlock,
    Usage,
)
from tests.modules.mal.lb_transport import patched_transport

_MODULE = "fairlib.modules.mal.load_balancer_adapter"
_REPLY = "ready."


def _json_response(payload) -> MagicMock:
    response = MagicMock()
    response.json.return_value = payload
    response.raise_for_status = MagicMock()
    response.status_code = 200
    return response


def test_load_balancer_adapter_conforms():
    with patched_transport() as transport:
        transport.get.return_value = _json_response(
            {"supported_models": ["conformance-model"]}
        )
        reply = _json_response(
            {
                "model": "conformance-model",
                "choices": [{"message": {"content": _REPLY}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1},
            }
        )
        held: dict = {"gate": None}

        @contextlib.contextmanager
        def install_gate(gate):
            # Every reply the transport serves waits in the gate while it is
            # installed.
            held["gate"] = gate
            try:
                yield
            finally:
                held["gate"] = None

        async def post(url: str, **kwargs: object) -> MagicMock:
            gate = held["gate"]
            if gate is None:
                return reply
            # Every call entry posts here; a synchronous call runs this on a
            # loop of its own.
            async with gate.ahold():
                return reply

        transport.post = AsyncMock(side_effect=post)

        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        adapter = LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model="conformance-model",
            port=8123,
            preload_model=False,
            verbose=False,
        )

        def recorded_request() -> object:
            call = transport.post.call_args
            return call.kwargs.get("json") if call else None

        @contextlib.contextmanager
        def failure_mode():
            healthy = transport.post
            transport.post = MagicMock(side_effect=httpx.ConnectError("transport down"))
            try:
                yield
            finally:
                transport.post = healthy

        @contextlib.contextmanager
        def billed_failure_mode():
            # A strict-mode refusal: the server counted the call.
            healthy = transport.post
            transport.post = MagicMock(
                return_value=_json_response(
                    {
                        "model": "conformance-model",
                        "choices": [{"message": {"content": None, "refusal": "No."}}],
                        "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
                    }
                )
            )
            try:
                yield Usage(prompt_tokens=1000, completion_tokens=50)
            finally:
                transport.post = healthy

        def construction_stop_case(stop: str) -> ChatModelConformanceCase:
            # The default declaration carries no stop, so the adapter built
            # with a construction stop declares it beside the defaults; it
            # posts through the same scripted transport the hook reads.
            built = LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="conformance-model",
                port=8123,
                preload_model=False,
                verbose=False,
                generation_options={"max_tokens", "temperature", "top_p", "stop"},
                options={"stop": [stop]},
            )
            return ChatModelConformanceCase(
                model=built, recorded_request=recorded_request
            )

        case = ChatModelConformanceCase(
            model=adapter,
            recorded_request=recorded_request,
            failure_mode=failure_mode,
            billed_failure_mode=billed_failure_mode,
            vision_sample=Message(
                role="user",
                content=(
                    TextBlock("what is in this image?"),
                    MediaBlock("image/png", b"\xff\xd8\xffconformance-frame"),
                ),
            ),
            timeout_seconds=10,
            construction_stop_case=construction_stop_case,
            concurrency_gate=install_gate,
        )
        # The failure mode's connection error is retried once; the back-off
        # is patched so the run spends no real time waiting.
        with patch(f"{_MODULE}.back_off", new_callable=AsyncMock):
            report = asyncio.run(
                asyncio.wait_for(acheck_chat_model_conformance(case), 60)
            )
        assert report.ok, report.render()
        off_loop = next(
            f for f in report.findings if f.check == "ainvoke_budget_steps_off_loop"
        )
        assert off_loop.status is CheckStatus.PASSED, report.render()
        merge = next(f for f in report.findings if f.check == "construction_stop_merge")
        assert merge.status is CheckStatus.PASSED, report.render()
        billed = next(
            f for f in report.findings if f.check == "billed_failure_accounting"
        )
        assert billed.status is CheckStatus.PASSED, report.render()
        concurrent = next(f for f in report.findings if f.check == "concurrent_calls")
        assert concurrent.status is CheckStatus.PASSED, report.render()
        assert "64 in flight together" in concurrent.detail, report.render()
