# <NOT_REVIEWED>
"""
Write a minimal AbstractChatModel over Ollama's HTTP API, and prove it with the conformance suite.

Overview:
    OllamaHTTPChatModel implements AbstractChatModel in one class over
    Ollama's /api/chat endpoint with httpx: the four call entries (invoke,
    ainvoke, stream, astream), get_model_capabilities, describe_config and
    control_token_texts. Each entry calls the protected helpers the ABC
    provides for its implementations, in the order the ABC's contract
    requires, so the refusals, the events and the accounting are the ABC's
    own. The demo runs check_chat_model_conformance over the model and
    prints the report, then gives the same model to a SimpleAgent and asks
    it one question.

Teaches:
    - AbstractChatModel: what an implementation writes (the call entries,
        the capability record, the description, the control-token texts)
        and the helpers the ABC requires each entry to call
    - _checked_persisted_options, _enforce_model_capability,
        _checked_call_options, _invocation, _checked_messages,
        _refuse_images_without_vision, _neutral_messages,
        _merged_option_layers, _emit_request: the protected helpers, in
        the order an entry calls them
    - Usage and DoneReason: Ollama's terminal frame mapped to fairlib's
        usage record and stop reason
    - ChatModelConformanceCase: deterministic=False for a live model, a
        recorded_request that reads the model's own payload, and a
        failure_mode that points the model at a closed port
    - check_chat_model_conformance: every check says what it saw, with its
        reason when it passed nothing
    - SimpleAgent(llm=...): the agent takes any AbstractChatModel

You will see:
    The model's control-token texts as Ollama's /api/show names them, the
    conformance report (one line per check, with the reason for any that
    did not pass), then the question, the calculator call the agent made and its
    answer.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: Ollama on localhost:11434
    - Model: llama3.1:8b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/models/demo_custom_chat_model.py
"""

import asyncio
import contextlib
import json
import os
import socket
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import httpx

from fairlib import (
    AbstractChatModel,
    ChatModelConformanceCase,
    DegradedResponse,
    DoneReason,
    Message,
    ModelCapabilities,
    ModelDescription,
    ReActPlanner,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    Usage,
    WorkingMemory,
    check_chat_model_conformance,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "llama3.1:8b")
OLLAMA_HOST = "http://localhost:11434"
QUESTION = "What is 1234 multiplied by 5678?"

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


def malformed(what: str) -> DegradedResponse:
    """The typed failure for a reply this model cannot read."""
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        f"Ollama answered {what}",
        provider="ollama",
    )


def parse_frame(text: str) -> Dict[str, Any]:
    """One JSON object Ollama sent: a whole reply, or one line of a stream."""
    try:
        frame = json.loads(text)
    except ValueError:
        raise malformed("with a body that is not JSON") from None
    if not isinstance(frame, dict):
        raise malformed("with a body that is not a JSON object")
    return frame


def read_control_tokens(host: str, model_name: str, timeout: float) -> frozenset[str]:
    """The served model's control-token texts, as Ollama's verbose /api/show names them.

    Ollama renders the chat template on the server, so a control token
    spelled in message text would reach the model as that token. The texts
    are its control tokens, and the added tokens its template frames turns
    with.
    """
    try:
        reply = httpx.post(
            f"{host}/api/show",
            json={"model": model_name, "verbose": True},
            timeout=timeout,
        )
        reply.raise_for_status()
    except httpx.HTTPError as exc:
        raise DegradedResponse.classify(exc, provider="ollama") from exc
    show = parse_frame(reply.text)
    info = show.get("model_info") or {}
    tokens = info.get("tokenizer.ggml.tokens")
    kinds = info.get("tokenizer.ggml.token_type")
    if not isinstance(tokens, list) or not isinstance(kinds, list):
        raise malformed("/api/show without the model's tokenizer arrays")
    template = show.get("template", "")
    texts = set()
    for text, kind in zip(tokens, kinds):
        if kind == CONTROL_TOKEN or (kind == ADDED_TOKEN and text in template):
            texts.add(text)
    return frozenset(texts)


def usage_from(frame: Dict[str, Any]) -> Usage:
    """Ollama's terminal frame (done is true) as fairlib's Usage."""
    raw = frame.get("done_reason")
    duration = frame.get("total_duration")
    return Usage(
        prompt_tokens=frame.get("prompt_eval_count"),
        completion_tokens=frame.get("eval_count"),
        total_duration_ms=duration / 1e6 if duration is not None else None,
        model=frame.get("model"),
        done_reason=DONE_REASONS.get(raw, DoneReason.OTHER) if raw else None,
        raw_done_reason=raw,
    )


def content_of(frame: Dict[str, Any]) -> str:
    """The text of one /api/chat frame, or a typed refusal of a frame without one."""
    message = frame.get("message")
    if "error" in frame or not isinstance(message, dict):
        raise malformed("an /api/chat frame without a message")
    return str(message.get("content", ""))


class OllamaHTTPChatModel(AbstractChatModel):
    """A chat model served by Ollama, reached over its HTTP API."""

    def __init__(
        self,
        model_name: str,
        timeout: float = 120.0,
        options: Optional[Dict[str, Any]] = None,
        host: str = OLLAMA_HOST,
    ) -> None:
        self.model_name = model_name
        self.timeout = timeout
        self.host = host
        # Construction options apply to every call, so the ABC checks them
        # once here: a call-only option, a credential or an option this model
        # does not carry is refused.
        self.options = self._checked_persisted_options(options or {})
        self.control_texts = read_control_tokens(host, model_name, timeout)
        # The body of the latest request, set where it is sent, so a refused
        # request leaves it as it was. The conformance case reads it.
        self.last_payload: Optional[Dict[str, Any]] = None

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=GENERATION_OPTIONS,
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="ollama",
            adapter_kwargs={"host": self.host, "options": dict(self.options)},
        )

    def control_token_texts(self) -> frozenset[str]:
        return self.control_texts

    def _request(
        self, messages: List[Message], options: Dict[str, Any], stream: bool
    ) -> Dict[str, Any]:
        """The /api/chat body for one call, built and announced but not sent.

        Every entry runs these steps before its transport call, so a refused
        request reaches no transport and publishes no event.
        """
        # The role rules: a leading run of system messages, no tool turns on
        # a model that declares no tool_results, tool_calls only on an
        # assistant message.
        self._checked_messages(messages)
        # This model declares no vision, so an image is refused, never dropped.
        self._refuse_images_without_vision(messages)
        # Control-token text in a message becomes plain text.
        sent = self._neutral_messages(messages)
        # Construction options under the call's, the stop lists combined.
        merged = self._merged_option_layers(self.options, options)
        if "max_tokens" in merged:
            merged["num_predict"] = merged.pop("max_tokens")
        if isinstance(merged.get("stop"), str):
            merged["stop"] = [merged["stop"]]
        body = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in sent],
            "options": merged,
            "stream": stream,
        }
        # One ModelRequestEvent per request, with the call's original
        # messages, so its digest joins the call's ModelInvocationEvent.
        self._emit_request(messages, tuple(m.role for m in sent))
        return body

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        options = self._checked_call_options(kwargs)
        with self._invocation(messages) as call:
            body = self._request(messages, options, stream=False)
            self.last_payload = body
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    reply = client.post(f"{self.host}/api/chat", json=body)
                    reply.raise_for_status()
            except httpx.HTTPError as exc:
                raise DegradedResponse.classify(exc, provider="ollama") from exc
            frame = parse_frame(reply.text)
            answer = Message(
                role="assistant", content=content_of(frame), usage=usage_from(frame)
            )
            return call.completed(answer)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        options = self._checked_call_options(kwargs)
        async with self._invocation(messages) as call:
            body = self._request(messages, options, stream=False)
            self.last_payload = body
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    reply = await client.post(f"{self.host}/api/chat", json=body)
                    reply.raise_for_status()
            except httpx.HTTPError as exc:
                raise DegradedResponse.classify(exc, provider="ollama") from exc
            frame = parse_frame(reply.text)
            answer = Message(
                role="assistant", content=content_of(frame), usage=usage_from(frame)
            )
            return call.completed(answer)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        # A stream takes the same steps without _invocation: its events are
        # the stream's own.
        self._enforce_model_capability()
        options = self._checked_call_options(kwargs)
        body = self._request(messages, options, stream=True)
        self.last_payload = body
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream("POST", f"{self.host}/api/chat", json=body) as reply:
                    reply.raise_for_status()
                    for line in reply.iter_lines():
                        if not line:
                            continue
                        frame = parse_frame(line)
                        if frame.get("done"):
                            # The terminal frame: the last chunk carries the usage.
                            yield Message(
                                role="assistant",
                                content=content_of(frame),
                                usage=usage_from(frame),
                            )
                        else:
                            yield Message(role="assistant", content=content_of(frame))
        except httpx.HTTPError as exc:
            raise DegradedResponse.classify(exc, provider="ollama") from exc

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        self._enforce_model_capability()
        options = self._checked_call_options(kwargs)
        body = self._request(messages, options, stream=True)
        self.last_payload = body
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST", f"{self.host}/api/chat", json=body
                ) as reply:
                    reply.raise_for_status()
                    async for line in reply.aiter_lines():
                        if not line:
                            continue
                        frame = parse_frame(line)
                        if frame.get("done"):
                            yield Message(
                                role="assistant",
                                content=content_of(frame),
                                usage=usage_from(frame),
                            )
                        else:
                            yield Message(role="assistant", content=content_of(frame))
        except httpx.HTTPError as exc:
            raise DegradedResponse.classify(exc, provider="ollama") from exc


@contextlib.contextmanager
def closed_port(model: OllamaHTTPChatModel) -> Iterator[None]:
    """Point the model at a port nothing listens on, so every call fails to connect."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    reachable = model.host
    model.host = f"http://127.0.0.1:{port}"
    try:
        yield
    finally:
        model.host = reachable


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print each tool call the agent made and what it read back."""
    print(f"  [{event.tool_name}] input: {event.tool_input}")
    print(f"  [{event.tool_name}] observation: {event.observation}")


def main() -> None:
    model = OllamaHTTPChatModel(model_name=MODEL_NAME, options={"max_tokens": 256})
    print(
        f"{MODEL_NAME} declares {len(model.control_token_texts())} control-token texts:"
    )
    for text in sorted(model.control_token_texts())[:8]:
        print(f"  {text}")
    print("  ...")

    # The case is how the suite observes this model. A live model does not
    # answer identically twice, so content comparisons are not observed. The
    # recorded request is the model's own last_payload, and the failure mode
    # points it at a closed port; both are the case's, built for this
    # transport.
    case = ChatModelConformanceCase(
        model=model,
        recorded_request=lambda: model.last_payload,
        failure_mode=lambda: closed_port(model),
        deterministic=False,
        timeout_seconds=0,
    )
    print("\nRunning the conformance suite against the live model...")
    report = check_chat_model_conformance(case)
    print(report.render())

    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    agent = SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, registry),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=4,
    )
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    print(f"\nQuestion: {QUESTION}")
    answer = asyncio.run(agent.arun(QUESTION))
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
