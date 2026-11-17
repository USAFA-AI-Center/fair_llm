# tests/modules/mal/http_stub.py
"""A real HTTP server on 127.0.0.1 that answers the way five provider APIs answer.

running_stub() starts it on a free port, with keep-alive on, so a real SDK client
pointed at it pools a real connection as it would against the provider. It goes no
further than the loopback address. Stub records every POST's path and JSON body and
counts the connections it accepted and those still open, can refuse or drop every
call, and otherwise answers by path: a chat
completion, a Messages API message, a generateContent response, an Ollama chat reply,
whole or as a stream, or a load manager's whole chat reply, and the Ollama /api/show
and load manager /supported_models reads an adapter makes before a call. It reads each
body to its end; a body that is not JSON is a 400, which is how a shape the SDK cannot
send shows up here.
"""

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Generator, List, Optional, Tuple

# How long a server thread waits on a silent socket before it gives the socket up.
_SOCKET_SECONDS = 30.0
# How long stopping the server waits for its serving thread.
_STOP_SECONDS = 10.0

REPLY_TEXT = "stub reply"

_USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def _openai_whole() -> Dict[str, Any]:
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": 1,
        "model": "stub",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": REPLY_TEXT},
            }
        ],
        "usage": _USAGE,
    }


def _openai_stream() -> List[bytes]:
    base = {
        "id": "chatcmpl-stub",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "stub",
    }
    pieces = [
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": REPLY_TEXT},
                    "finish_reason": None,
                }
            ],
        },
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": _USAGE},
    ]
    events = [f"data: {json.dumps(piece)}\n\n".encode() for piece in pieces]
    return [*events, b"data: [DONE]\n\n"]


def _anthropic_message() -> Dict[str, Any]:
    return {
        "id": "msg_stub",
        "type": "message",
        "role": "assistant",
        "model": "stub",
        "content": [{"type": "text", "text": REPLY_TEXT}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }


def _anthropic_stream() -> List[bytes]:
    pieces: List[Tuple[str, Dict[str, Any]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    **_anthropic_message(),
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 3, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": REPLY_TEXT},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return [
        f"event: {name}\ndata: {json.dumps(body)}\n\n".encode() for name, body in pieces
    ]


def _gemini_whole() -> Dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": REPLY_TEXT}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 2,
            "totalTokenCount": 5,
        },
    }


def _gemini_stream() -> List[bytes]:
    return [f"data: {json.dumps(_gemini_whole())}\n\n".encode()]


def _ollama_whole() -> Dict[str, Any]:
    return {
        "model": "stub",
        "message": {"role": "assistant", "content": REPLY_TEXT},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 3,
        "eval_count": 2,
    }


def _ollama_stream() -> List[bytes]:
    return [
        json.dumps({"message": {"content": REPLY_TEXT}}).encode() + b"\n",
        json.dumps({**_ollama_whole(), "message": {"content": ""}}).encode() + b"\n",
    ]


def _ollama_show() -> Dict[str, Any]:
    return {
        "capabilities": ["completion"],
        "template": "<|turn|>{{ .Prompt }}",
        "model_info": {
            "tokenizer.ggml.tokens": ["hi", "<|turn|>"],
            "tokenizer.ggml.token_type": [1, 3],
        },
    }


class Stub(ThreadingHTTPServer):
    """The server, and what it has seen."""

    daemon_threads = True
    block_on_close = False
    # A burst of concurrent connects stays in the listen queue instead of failing.
    request_queue_size = 256

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.requests: List[Dict[str, Any]] = []
        self.connections = 0
        self.open_connections = 0
        # Set, every request waits here until the barrier's count of them is in flight.
        self.hold: Optional[threading.Barrier] = None
        # Set, every call is answered with this status and no reply.
        self.refuse_with: Optional[int] = None
        # Set, every call's connection closes with nothing answered.
        self.drop_calls = False

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def bodies(self) -> List[Dict[str, Any]]:
        """Every call's JSON body, in arrival order; a read of /api/show is no call."""
        with self.lock:
            return [
                request["body"]
                for request in self.requests
                if request["path"] != "/api/show"
            ]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = _SOCKET_SECONDS
    server: Stub  # pyright: ignore[reportIncompatibleVariableOverride]

    def setup(self) -> None:
        super().setup()
        with self.server.lock:
            self.server.connections += 1
            self.server.open_connections += 1

    def finish(self) -> None:
        super().finish()
        with self.server.lock:
            self.server.open_connections -= 1

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Stay silent; a test reads the record instead."""

    def do_GET(self) -> None:  # noqa: N802 - the name http.server looks up
        if self.path == "/supported_models":
            self._whole({"supported_models": ["stub"]})
        else:
            self._whole({"error": {"message": "no such path"}}, status=404)

    def do_POST(self) -> None:  # noqa: N802 - the name http.server looks up
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError:
            self._whole({"error": {"message": "the body is not JSON"}}, status=400)
            return
        with self.server.lock:
            self.server.requests.append({"path": self.path, "body": body})
        if self.server.hold is not None:
            self.server.hold.wait()
        if self.path != "/api/show":
            if self.server.drop_calls:
                self.close_connection = True
                return
            if self.server.refuse_with is not None:
                failure = {"error": {"type": "refused", "message": "refused"}}
                self._whole(failure, status=self.server.refuse_with)
                return
        if self.path.endswith("/chat/completions"):
            if body.get("stream"):
                self._events(_openai_stream())
            else:
                self._whole(_openai_whole())
        elif self.path.endswith("/messages"):
            if body.get("stream"):
                self._events(_anthropic_stream())
            else:
                self._whole(_anthropic_message())
        elif ":streamGenerateContent" in self.path:
            self._events(_gemini_stream())
        elif ":generateContent" in self.path:
            self._whole(_gemini_whole())
        elif self.path == "/api/show":
            self._whole(_ollama_show())
        elif self.path == "/api/chat":
            if body.get("stream"):
                self._events(_ollama_stream())
            else:
                self._whole(_ollama_whole())
        elif self.path == "/chat":
            self._whole(_openai_whole())
        else:
            self._whole({"error": {"message": "no such path"}}, status=404)

    def _whole(self, reply: Dict[str, Any], status: int = 200) -> None:
        encoded = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)
        self.wfile.flush()

    def _events(self, events: List[bytes]) -> None:
        """The events in chunked encoding, so the connection stays open afterwards."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for event in events:
            self.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


@contextlib.contextmanager
def running_stub() -> Generator[Stub, None, None]:
    """A stub serving on its own thread for the length of the block."""
    stub = Stub()
    thread = threading.Thread(target=stub.serve_forever, daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        stub.shutdown()
        stub.server_close()
        thread.join(_STOP_SECONDS)
