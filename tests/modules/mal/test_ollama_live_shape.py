# <NOT_REVIEWED>
"""The portable message shape on a live Ollama server, when one answers here.

The adapter sends fairlib's messages as given; the server's own template
renders them. These tests read the render the server makes for the
adapter's payload (the render-only request), the server's /api/show reply,
and the prompt the server evaluates, for the two tags the evaluation grid
serves. A host without the server or the tag skips.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import urllib.request
from typing import Any, Dict, List

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelRequestEvent
from fairlib.core.message import (
    Message,
    ToolCallBlock,
)

HOST = "http://localhost:11434"
TAGS = ("qwen2.5:14b", "llama3.1:8b")


def _post(path: str, body: Dict[str, Any], timeout: float = 600) -> Dict[str, Any]:
    request = urllib.request.Request(
        f"{HOST}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _served_tags() -> List[str]:
    try:
        with urllib.request.urlopen(f"{HOST}/api/version", timeout=2):
            pass
        with urllib.request.urlopen(f"{HOST}/api/tags", timeout=5) as response:
            return [m["name"] for m in json.loads(response.read())["models"]]
    except Exception:  # noqa: BLE001 - no server on this host is a skip
        return []


_SERVED = _served_tags()
pytestmark = pytest.mark.skipif(not _SERVED, reason="no Ollama server answers here")


def _require(tag: str) -> None:
    if tag not in _SERVED:
        pytest.skip(f"{tag} is not served here")


def _portable(nonce: str) -> List[Message]:
    return [
        Message.system(f"You are a calculator agent {nonce}."),
        Message.user("What is 2 + 3?"),
        Message.assistant("I will use the calculator."),
        Message.user("Observation: 5\n\nContinue."),
    ]


def _adapter(tag: str):
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    return OllamaAdapter(
        model_name=tag,
        host=HOST,
        capture_rendered_prompt=True,
        options={"num_predict": 1, "temperature": 0},
    )


@pytest.mark.parametrize("tag", TAGS)
def test_the_server_states_both_tool_turn_signals(tag):
    _require(tag)
    show = _post("/api/show", {"model": tag})
    assert "tools" in show["capabilities"]
    assert '.Role "tool"' in show["template"]
    assert ".ToolCalls" in show["template"]


@pytest.mark.parametrize("tag", TAGS)
def test_the_portable_shape_renders_in_place_and_is_what_the_server_evaluates(tag):
    _require(tag)
    adapter = _adapter(tag)
    bus = AgentEventBus()
    requests: List[ModelRequestEvent] = []
    bus.subscribe(ModelRequestEvent, requests.append)
    adapter.bind_event_bus(bus)
    reply = asyncio.run(adapter.ainvoke(_portable(f"{secrets.randbelow(10**6):06d}")))
    (request,) = requests
    assert request.roles == ("system", "user", "assistant", "user")
    rendered = request.rendered
    assert isinstance(rendered, str)
    assert rendered.count("calculator agent") == 1
    assert rendered.index("calculator agent") < rendered.index("What is 2 + 3?")
    assert (
        rendered.index("What is 2 + 3?")
        < rendered.index("I will use the calculator.")
        < rendered.index("Observation: 5")
        < rendered.index("Continue.")
    )
    # The same render sent raw under a fresh nonce of the same length is
    # evaluated as the same number of prompt tokens as the adapter's call.
    other = _portable(f"{secrets.randbelow(10**6):06d}")
    raw = asyncio.run(
        _adapter(tag)._server_render(
            {
                "model": tag,
                "messages": [{"role": m.role, "content": m.text} for m in other],
                "stream": False,
                "options": {},
            },
            _client(),
        )
    )
    generated = _post(
        "/api/generate",
        {
            "model": tag,
            "prompt": raw,
            "raw": True,
            "stream": False,
            "options": {"num_predict": 1, "temperature": 0},
        },
    )
    assert reply.usage is not None
    assert generated["prompt_eval_count"] == reply.usage.prompt_tokens


def _client():
    import httpx

    return httpx.AsyncClient(timeout=600)


@pytest.mark.parametrize("tag", TAGS)
def test_a_paired_tool_turn_renders_the_call_before_the_tool_turn(tag):
    _require(tag)
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "calculator", "arguments": {"expression": "2+3"}},
    }
    messages = [
        Message.system("You are a calculator agent."),
        Message.user("What is 2 + 3?"),
        Message(
            role="assistant",
            content=(
                ToolCallBlock(
                    call["id"], call["function"]["name"], call["function"]["arguments"]
                ),
            ),
        ),
        Message.tool_result("c1", "fairlib-live-tool-result"),
        Message.user("Continue."),
    ]
    adapter = OllamaAdapter(
        model_name=tag,
        host=HOST,
        capture_rendered_prompt=True,
        options={"num_predict": 1, "temperature": 0},
    )
    bus = AgentEventBus()
    requests: List[ModelRequestEvent] = []
    bus.subscribe(ModelRequestEvent, requests.append)
    adapter.bind_event_bus(bus)
    asyncio.run(adapter.ainvoke(messages))
    assert adapter.get_model_capabilities().tool_results is True
    (request,) = requests
    rendered = request.rendered
    assert isinstance(rendered, str)
    assert rendered.index("calculator") < rendered.index("2+3")
    assert rendered.index("2+3") < rendered.index("fairlib-live-tool-result")
    assert request.roles == ("system", "user", "assistant", "tool", "user")
