# <NOT_REVIEWED>
"""A real HTTP server on 127.0.0.1 that answers the way three provider APIs answer.

running_stub() starts it on a free port, with keep-alive on, so a real SDK client
pointed at it pools a real connection as it would against the provider. It goes no
further than the loopback address. Stub records every request's path and JSON body
and counts the connections it accepted and those still open, and answers by path:
a chat completion, a Messages API message, or a generateContent response, whole or
as a stream of server sent events. It reads each body to its end; a body that is
not JSON is a 400, which is how a shape the SDK cannot send shows up here.
"""

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Optional, Tuple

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

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def bodies(self) -> List[Dict[str, Any]]:
        """Every JSON body received, in arrival order."""
        with self.lock:
            return [request["body"] for request in self.requests]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = _SOCKET_SECONDS
    server: Stub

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
def running_stub() -> Iterator[Stub]:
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
