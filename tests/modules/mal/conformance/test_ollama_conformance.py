# <NOT_REVIEWED>
# tests/modules/mal/conformance/test_ollama_conformance.py

"""The OllamaAdapter through the model adapter suite, on a fake HTTP transport.

The httpx client is the real one, so a body, a status and a stream line reach the
adapter as they do from a server.
"""

import asyncio
import json
from typing import Any, Dict, List

import pytest

httpx = pytest.importorskip("httpx", reason="httpx not installed")

from fairlib.conformance import CheckStatus, check_conformance
from fairlib.conformance.model_adapters import ModelAdapterCase, ModelScenario
from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
from tests.modules.mal.adapter_access import use_client

_CONTROL_TEXTS = frozenset({"<|im_start|>", "<|im_end|>"})
_RENDERED = "<|im_start|>the text the template renders"

# A served model whose template renders a paired tool turn, so the tool turn row runs.
_SHOW = {
    "capabilities": ["completion", "tools"],
    "template": (
        '<|im_start|>{{ if eq .Role "tool" }}{{ .Content }}{{ end }}'
        "{{ .ToolCalls }}<|im_end|>"
    ),
    "model_info": {
        "tokenizer.ggml.tokens": ["hi", "<|im_start|>", "<|im_end|>"],
        "tokenizer.ggml.token_type": [1, 3, 3],
    },
}


def _counted(done_reason: str = "stop", completion: int = 2) -> Dict[str, Any]:
    return {
        "model": "conformance-llama",
        "prompt_eval_count": 9,
        "eval_count": completion,
        "total_duration": 3_000_000,
        "done": True,
        "done_reason": done_reason,
    }


def _lines(*frames: Dict[str, Any]) -> bytes:
    return b"".join(json.dumps(frame).encode() + b"\n" for frame in frames)


def _chat(scenario: ModelScenario, body: Dict[str, Any]) -> httpx.Response:
    """What the chat endpoint answers; a reply names the last turn, so a crossing shows."""
    text = f"ready: {body['messages'][-1]['content']}"
    if scenario is ModelScenario.TRANSIENT_FAILURE:
        raise httpx.ConnectError("transport down")
    if body.get("_debug_render_only"):
        return httpx.Response(
            200, json={"_debug_info": {"rendered_template": _RENDERED}}
        )
    if body["stream"]:
        if scenario is ModelScenario.BILLED_STREAM_FAILURE:
            # The server has counted the reply, and its last line cannot be read.
            unreadable = {"message": {"content": ["not", "text"]}, **_counted()}
            return httpx.Response(
                200, content=_lines({"message": {"content": text}}, unreadable)
            )
        return httpx.Response(
            200,
            content=_lines(
                {"message": {"content": text[:3]}},
                {"message": {"content": text[3:]}},
                {"message": {"content": ""}, **_counted()},
            ),
        )
    if scenario is ModelScenario.BILLED_REFUSAL:
        return httpx.Response(
            200, json={"message": {"content": ["not", "text"]}, **_counted()}
        )
    if scenario is ModelScenario.CUT_OFF:
        return httpx.Response(
            200,
            json={"message": {"content": "cut"}, **_counted("length", completion=1)},
        )
    return httpx.Response(200, json={"message": {"content": text}, **_counted()})


def _make(scenario: ModelScenario) -> OllamaAdapter:
    failures: List[Exception] = []
    if scenario is ModelScenario.SETTLE_FAILURE:
        failures.append(httpx.ConnectError("the server is still starting"))

    hung: List[bool] = []

    async def serve(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        if request.url.path == "/api/show":
            if failures:
                raise failures.pop()
            return httpx.Response(200, json=_SHOW)
        if scenario is ModelScenario.HANGS and not hung:
            hung.append(True)
            await asyncio.Event().wait()
        return _chat(scenario, json.loads(request.content))

    adapter = OllamaAdapter(model_name="conformance-llama", vision=True)
    use_client(adapter, httpx.AsyncClient(transport=httpx.MockTransport(serve)))
    return adapter


def _report() -> Any:
    case = ModelAdapterCase(
        make=_make,
        expected_control_texts=_CONTROL_TEXTS,
        media_samples={
            "image/jpeg": b"\xff\xd8\xffconformance-frame",
            "image/webp": b"RIFF\x00\x00\x00\x00WEBPconformance-frame",
        },
        cannot_happen=frozenset(
            {
                # The adapter holds no credential and sends none, and the server
                # asks for none.
                ModelScenario.AUTH_FAILURE,
                # The server trims an over-long prompt to num_ctx and answers; its
                # chat endpoint refuses no prompt for length.
                ModelScenario.CONTEXT_OVERFLOW,
            }
        ),
    )
    return asyncio.run(asyncio.wait_for(check_conformance(case), 120))


def test_ollama_adapter_conforms() -> None:
    report = _report()
    assert report.ok, report.render()
    assert report.subject == "OllamaAdapter", report.render()


@pytest.mark.parametrize(
    "row",
    [
        "billed_refusal_carries_usage",
        "billed_stream_failure_carries_usage",
        "control_token_texts_declared",
        "control_token_texts_complete",
        "tool_turn_carried",
        "image_carried",
        "schema_carried",
        "settle_answers_at_once_after_it_reads",
        "declarations_around_settle",
        "settle_failure_reads_again",
    ],
)
def test_the_rows_that_prove_this_adapter_pass_rather_than_step_aside(row: str) -> None:
    (finding,) = [f for f in _report().findings if f.check == row]
    assert finding.status is CheckStatus.PASSED, finding.detail
