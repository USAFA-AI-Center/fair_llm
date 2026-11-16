# <REVIEWED_APPROVED>
# demos/models/demo_custom_chat_model.py
"""
Write a model adapter for Ollama's HTTP API, prove it with the conformance suite, and run an agent on it.

Overview:
    OllamaHTTPAdapter implements AbstractModelAdapter in one class over
    Ollama's /api/chat endpoint with httpx. prepare turns a request into the
    JSON body, generate makes the one HTTP call and yields what comes back,
    and the other members declare what the model can do. ChatModel(adapter)
    owns everything else: the refusals, the events, the accounting and the
    deadline, so the adapter's HTTP call has no timeout of its own. The demo
    runs check_conformance over the adapter on the live model, then gives
    the same adapter to a SimpleAgent and asks it one question.

Teaches:
    - AbstractModelAdapter: what an implementation writes
    - ChatModel(adapter, timeout=...): the one class that drives any adapter,
        and the model an agent takes
    - Usage and DoneReason: Ollama's terminal frame mapped to fairlib's usage
        record and stop reason
    - ModelAdapterCase: make wires a fresh adapter for each ModelScenario,
        cannot_happen states what this provider has no such thing as, and
        expected_control_texts holds the declaration to what the author knows
    - check_conformance: every row says what it saw, with its reason when it
        does not apply

You will see:
    The model's control-token texts as Ollama's /api/show names them, the
    conformance report (one line per row), then the question, the calculator
    call the agent made and its answer.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: Ollama on localhost:11434
    - Model: llama3.1:8b; another model through FAIR_LLM_DEMO_MODEL needs its
        own EXPECTED_CONTROL_TEXTS

Run:
    python demos/models/demo_custom_chat_model.py
"""

import asyncio
import json
import os
from typing import Any, AsyncIterator, Dict, Sequence, Tuple

import httpx

from fairlib import (
    AbstractModelAdapter,
    ChatModel,
    DegradedResponse,
    DoneReason,
    Message,
    ModelAdapterCase,
    ModelCapabilities,
    ModelDescription,
    ModelEvent,
    ModelFinished,
    ModelRequest,
    ModelScenario,
    PreparedRequest,
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    TextDelta,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    Usage,
    check_conformance,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "llama3.1:8b")
QUESTION = "What is 1234 multiplied by 5678?"

OLLAMA_PORT = 11434
# Nothing listens here, so a call fails to connect.
CLOSED_PORT = 1
REQUEST_TIMEOUT_SECONDS = 120.0

# The eight provider-neutral generation options. This model carries every
# one: Ollama takes each under the same name, except max_tokens, which it
# calls num_predict.
GENERATION_OPTIONS = frozenset(
    {
        "frequency_penalty",
        "max_tokens",
        "presence_penalty",
        "seed",
        "stop",
        "temperature",
        "top_k",
        "top_p",
    }
)

# Ollama's done_reason values that have a fairlib DoneReason of their own;
# any other value is DoneReason.OTHER, with Ollama's text kept beside it.
DONE_REASONS = {"stop": DoneReason.STOP, "length": DoneReason.LENGTH}

# The token types of a GGUF vocabulary that /api/show reports.
CONTROL_TOKEN = 3
ADDED_TOKEN = 4

# The turn tokens of llama 3.1, as its author knows them. The suite holds the
# texts /api/show gave against these.
EXPECTED_CONTROL_TEXTS = frozenset(
    {"<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"}
)


def read_frame(line: str) -> Dict[str, Any]:
    """One line of an /api/chat reply, or a typed refusal of one with no message."""
    try:
        frame = json.loads(line)
    except ValueError:
        frame = None
    if not isinstance(frame, dict) or not isinstance(frame.get("message"), dict):
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "Ollama sent an /api/chat line with no message",
            provider="ollama",
        )
    return frame


def usage_from(frame: Dict[str, Any]) -> Usage:
    """Ollama's terminal frame (done is true) as fairlib's Usage."""
    raw = frame.get("done_reason")
    duration = frame.get("total_duration")
    return Usage(
        prompt_tokens=frame.get("prompt_eval_count"),
        completion_tokens=frame.get("eval_count"),
        total_duration_ms=duration / 1e6 if duration is not None else None,
        model=frame.get("model"),
        done_reason=DONE_REASONS.get(raw, DoneReason.OTHER),
        raw_done_reason=raw,
    )


class OllamaHTTPAdapter(AbstractModelAdapter):
    """A model served by Ollama, reached over its HTTP API."""

    def __init__(
        self,
        model_name: str,
        control_texts: frozenset[str],
        port: int = OLLAMA_PORT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model_name = model_name
        self.control_texts = control_texts
        self.port = port
        self.transport = transport

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        options = dict(request.options)
        if "max_tokens" in options:
            options["num_predict"] = options.pop("max_tokens")
        body = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.text} for m in request.messages],
            "options": options,
            "stream": stream,
        }
        return PreparedRequest(body, tuple(m.role for m in request.messages))

    async def generate(self, payload: Any) -> AsyncIterator[ModelEvent]:
        # A whole reply reads as a stream does: it is one line, and its last.
        url = f"http://localhost:{self.port}/api/chat"
        try:
            # No client timeout: ChatModel holds the deadline.
            async with httpx.AsyncClient(
                timeout=None, transport=self.transport
            ) as client:
                async with client.stream("POST", url, json=payload) as reply:
                    reply.raise_for_status()
                    async for line in reply.aiter_lines():
                        if not line:
                            continue
                        frame = read_frame(line)
                        text = frame["message"].get("content")
                        if text:
                            yield TextDelta(text)
                        if frame.get("done"):
                            yield ModelFinished(
                                Message.assistant(""), usage_from(frame)
                            )
        except httpx.HTTPError as exc:
            raise DegradedResponse.classify(exc, provider="ollama") from exc

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            max_context_window=None,
            generation_options=GENERATION_OPTIONS,
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
            input_media=frozenset(),
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="ollama",
            adapter_kwargs={"port": self.port},
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return [("localhost", self.port)]

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    def control_token_texts(self) -> frozenset[str]:
        return self.control_texts


class FirstRequestHangs(httpx.AsyncHTTPTransport):
    """Takes the first request and never answers it; a later one reaches the server."""

    def __init__(self) -> None:
        super().__init__()
        self.hung = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not self.hung:
            self.hung = True
            await asyncio.Event().wait()
        return await super().handle_async_request(request)


async def read_control_tokens(model_name: str) -> frozenset[str]:
    """The served model's control-token texts, as Ollama's verbose /api/show names them.

    Ollama renders the chat template on the server, so a control token spelled
    in message text would reach the model as that token. The texts are its
    control tokens, and the added tokens its template frames turns with.
    """
    url = f"http://localhost:{OLLAMA_PORT}/api/show"
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        reply = await client.post(url, json={"model": model_name, "verbose": True})
    reply.raise_for_status()
    show = reply.json()
    tokens = show["model_info"]["tokenizer.ggml.tokens"]
    kinds = show["model_info"]["tokenizer.ggml.token_type"]
    template = show.get("template", "")
    return frozenset(
        text
        for text, kind in zip(tokens, kinds)
        if kind == CONTROL_TOKEN or (kind == ADDED_TOKEN and text in template)
    )


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print each tool call the agent made and what it read back."""
    print(f"  [{event.tool_name}] input: {event.tool_input}")
    print(f"  [{event.tool_name}] observation: {event.observation}")


async def main() -> None:
    # A declaration does no I/O and ChatModel reads it before prepare, so the
    # texts are read once, here, and every adapter is built holding them.
    control_texts = await read_control_tokens(MODEL_NAME)
    print(f"{MODEL_NAME} declares {len(control_texts)} control-token texts:")
    for text in sorted(control_texts)[:8]:
        print(f"  {text}")
    print("  ...")

    def make(scenario: ModelScenario) -> OllamaHTTPAdapter:
        """A fresh adapter on the live model, with a failure or a hang wired in."""
        if scenario is ModelScenario.TRANSIENT_FAILURE:
            return OllamaHTTPAdapter(MODEL_NAME, control_texts, port=CLOSED_PORT)
        if scenario is ModelScenario.HANGS:
            return OllamaHTTPAdapter(
                MODEL_NAME, control_texts, transport=FirstRequestHangs()
            )
        return OllamaHTTPAdapter(MODEL_NAME, control_texts)

    case = ModelAdapterCase(
        make=make,
        # Ollama has no key and no bill, and it cuts a prompt past the model's
        # context window down to fit instead of refusing it.
        cannot_happen=frozenset(
            {
                ModelScenario.AUTH_FAILURE,
                ModelScenario.BILLED_REFUSAL,
                ModelScenario.BILLED_STREAM_FAILURE,
                ModelScenario.CONTEXT_OVERFLOW,
            }
        ),
        expected_control_texts=EXPECTED_CONTROL_TEXTS,
        # Long enough for a live model to load and answer.
        timeout_seconds=300.0,
    )
    print("\nRunning the conformance suite against the live model...")
    print((await check_conformance(case)).render())

    adapter = OllamaHTTPAdapter(MODEL_NAME, control_texts)
    model = ChatModel(
        adapter,
        options={"max_tokens": 256, "temperature": 0.0},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    agent = SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, registry),
        tool_executor=ToolExecutor(registry),
        max_steps=4,
    )
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    print(f"\nQuestion: {QUESTION}")
    answer = await agent.arun(QUESTION)
    print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
