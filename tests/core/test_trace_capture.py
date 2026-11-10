# <NOT_REVIEWED>
# tests/core/test_trace_capture.py
"""With capture on, a saved trace alone holds the exact requests its run sent.

The agent runs on a remote adapter over a fake client that records each
request body it is sent. The saved trace is read with the standard library's
json and nothing else, no planner and no build: each ModelRequestEvent's
rendered text is the payload the adapter prepared, and its request is the body
the client received, in order, the validator's rewrites included.

The client is put in place by use_client, the test helper that reaches the
adapter's private client holder, since an adapter takes no client in public.
"""

import asyncio
import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.trace import TraceRecorder
from tests.core.recorded_run import MAX_RETRIES, SCRIPT, build, validator
from tests.modules.mal.adapter_access import use_client

pytest.importorskip("openai", reason="openai SDK not installed")

from fairlib.modules.mal.openai_adapter import OpenAIAdapter  # noqa: E402


def _completion(text: str) -> SimpleNamespace:
    message = SimpleNamespace(content=text, refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=9, completion_tokens=2),
        model="gpt-4o",
    )


def _recording_model(bodies: list, *, capture: bool) -> ChatModel:
    """A ChatModel over an OpenAI adapter whose client records each body and replies in SCRIPT's order."""
    replies = iter(SCRIPT)

    async def create(**arguments: Any) -> SimpleNamespace:
        bodies.append(copy.deepcopy(arguments))
        return _completion(next(replies))

    adapter = OpenAIAdapter(api_key="capture-key", model_name="gpt-4o")
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    use_client(adapter, client)
    return ChatModel(adapter, capture_rendered_prompt=capture)


async def _record_run_2(path: Any, *, capture: bool) -> list:
    """Run the agent twice, save the second run's trace, return its bodies."""
    bodies: list = []
    agent = build(_recording_model(bodies, capture=capture))
    await asyncio.wait_for(agent.arun("first question"), 5)
    del bodies[:]
    recorder = TraceRecorder(agent.events)
    try:
        await asyncio.wait_for(
            recorder.arun(
                agent,
                "second question",
                validator=validator,
                max_retries=MAX_RETRIES,
            ),
            5,
        )
    finally:
        assert recorder.trace is not None
        await recorder.trace.save(path)
    return bodies


def _sent_requests(path: Any) -> list:
    """Each ModelRequestEvent's rendered payload, read with json alone."""
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    return [
        event["payload"]["rendered"]
        for event in document["events"]
        if event["event_type"] == "ModelRequestEvent"
    ]


def test_a_captured_trace_alone_holds_each_body_the_provider_received(tmp_path):
    path = tmp_path / "run.json"
    bodies = asyncio.run(_record_run_2(path, capture=True))

    rendered = [json.loads(text) for text in _sent_requests(path)]

    # Three planner requests and the validator's three rewrites.
    assert len(bodies) == 6
    assert [entry["request"] for entry in rendered] == [
        json.loads(json.dumps(body)) for body in bodies
    ]
    assert all(entry["stream"] is False for entry in rendered)
    for entry, draft in zip(rendered[3:], ("draft", "rewrite one", "rewrite two")):
        rewrite = entry["request"]["messages"]
        assert rewrite[-1]["content"].startswith(
            "Your previous response was not accepted"
        )
        assert f"'{draft}' does not name" in rewrite[-1]["content"]
        assert rewrite[-2] == {"role": "assistant", "content": draft}


def test_with_capture_off_the_trace_holds_no_request_text(tmp_path):
    path = tmp_path / "run.json"
    bodies = asyncio.run(_record_run_2(path, capture=False))

    assert len(bodies) == 6
    assert _sent_requests(path) == [None] * 6
