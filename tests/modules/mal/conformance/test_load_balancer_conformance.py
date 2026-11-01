# <NOT_REVIEWED>
# test_load_balancer_conformance.py

"""The LoadBalancerAdapter through the model adapter suite, on a fake HTTP transport.

Every httpx client the adapter builds is the real one, answering through one fake
transport, so a body, a status and a manager read reach the adapter as they do from a
manager. Each adapter the suite asks for names a manager host of its own, which is how
the transport tells their scenarios apart.
"""

import asyncio
import itertools
import json
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from fairlib.conformance import CheckStatus, check_conformance
from fairlib.conformance.model_adapters import ModelAdapterCase, ModelScenario
from fairlib.modules.mal import load_balancer_adapter as lb_module
from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

_MODEL = "conformance-model"
_DECLARED = frozenset({"max_tokens", "temperature", "top_p", "stop", "response_schema"})

_Serve = Callable[[httpx.Request], httpx.Response]
_SERVED: Dict[str, _Serve] = {}
_HOSTS = itertools.count(1)


def _body(
    content: Optional[str], reason: str = "stop", **message: Any
) -> Dict[str, Any]:
    completion = 1 if reason == "length" else 2
    return {
        "model": _MODEL,
        "choices": [
            {"message": {"content": content, **message}, "finish_reason": reason}
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": completion},
    }


def _chat(scenario: ModelScenario, body: Dict[str, Any]) -> httpx.Response:
    """What the chat endpoint answers; a reply names the last turn, so a crossing shows."""
    if scenario is ModelScenario.TRANSIENT_FAILURE:
        raise httpx.ConnectError("transport down")
    if scenario is ModelScenario.CONTEXT_OVERFLOW:
        # The fronted server's own refusal, which the manager passes on.
        return httpx.Response(
            400, json={"error": "This model's maximum context length is 4096 tokens."}
        )
    if scenario is ModelScenario.BILLED_REFUSAL:
        return httpx.Response(200, json=_body(None, refusal="No."))
    if scenario is ModelScenario.CUT_OFF:
        return httpx.Response(200, json=_body("cut", "length"))
    return httpx.Response(200, json=_body(f"ready: {body['messages'][-1]['content']}"))


def _make(scenario: ModelScenario) -> LoadBalancerAdapter:
    failures: List[Exception] = []
    if scenario is ModelScenario.SETTLE_FAILURE:
        failures.append(httpx.ConnectError("the manager is still starting"))

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/supported_models":
            if failures:
                raise failures.pop()
            return httpx.Response(200, json={"supported_models": [_MODEL]})
        return _chat(scenario, json.loads(request.content))

    host = f"manager-{next(_HOSTS)}"
    _SERVED[host] = serve
    return LoadBalancerAdapter(host, _MODEL, generation_options=_DECLARED)


async def _route(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(0)
    return _SERVED[request.url.host](request)


def _fake_client(*, timeout: Optional[float]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(_route), timeout=timeout)


def _report() -> Any:
    case = ModelAdapterCase(
        make=_make,
        cannot_happen=frozenset(
            {
                # The adapter holds no credential and sends none, and the manager
                # asks for none.
                ModelScenario.AUTH_FAILURE,
                # The manager answers a chat whole, so no usage comes ahead of a
                # failure; a reply it counted and the adapter refuses is the billed
                # refusal row.
                ModelScenario.BILLED_STREAM_FAILURE,
            }
        ),
    )
    # A connection failure waits a back-off before its second attempt, and the run
    # spends no real time waiting.
    with (
        patch.object(lb_module, "new_http_client", _fake_client),
        patch.object(lb_module, "back_off", AsyncMock()),
    ):
        return asyncio.run(asyncio.wait_for(check_conformance(case), 120))


def test_load_balancer_adapter_conforms() -> None:
    report = _report()
    assert report.ok, report.render()
    assert report.subject == "LoadBalancerAdapter", report.render()


@pytest.mark.parametrize(
    "row",
    [
        "billed_refusal_carries_usage",
        "cut_off_maps_to_length",
        "failure_classified",
        "schema_carried",
        "stop_carried",
        "output_budget_carried",
        "settle_answers_at_once_after_it_reads",
        "declarations_around_settle",
        "settle_failure_reads_again",
        "serves_concurrent_calls",
    ],
)
def test_the_rows_that_prove_this_adapter_pass_rather_than_step_aside(row: str) -> None:
    (finding,) = [f for f in _report().findings if f.check == row]
    assert finding.status is CheckStatus.PASSED, finding.detail
