# <NOT_REVIEWED>
# scripts/lb_reference_manager.py
"""A reference load manager for the load balancer's live load test.

It speaks the wire LoadBalancerAdapter talks to (GET /supported_models,
GET /health, POST /chat) on 127.0.0.1 and forwards each chat request, as it
came, to the OpenAI-compatible /v1/chat/completions of one of its Ollama
backends: the one with the fewest requests in flight, the lowest index on a
tie. Like the lab's vLLM load manager it does not fail over: a forward that
fails is answered 500 with the lab manager's error body, {"error": text}.
GET /stats counts the requests it admitted, refused and dropped, and the
peak count of admitted requests in flight, in all and per backend. It is a
measurement fixture outside fairlib's package: a live run measures fairlib
plus this manager, not the lab service.

Each knob holds for the life of the process; the rig starts one manager per
cell:
    --slow-backend I --slow-seconds S  backend I answers S seconds late.
    --down-backend I  backend I is forwarded to a closed loopback port, so
        every request it is chosen for is answered 500.
    --admit N  beyond N admitted requests in flight, a request is answered
        503 {"error": "Node is busy, please try again"} with Retry-After: 1.
    --chat-down  /supported_models and /health are served; every /chat
        connection is closed without a reply.

Usage:
    python scripts/lb_reference_manager.py --port 18123 --model llama3.1:8b \\
        --backend http://127.0.0.1:11460 --backend http://127.0.0.1:11461
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import socket
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import aiohttp
from aiohttp import web

from fairlib.core.limits import exception_text, exception_type_name

logger = logging.getLogger("lb_reference_manager")

BUSY_ERROR = "Node is busy, please try again"
"""The lab manager's body text for a request it does not admit."""

# A forward waits as long as the lab manager's does.
_FORWARD_SECONDS = 900.0


@dataclass(frozen=True)
class ManagerConfig:
    """The backends, the model, and the knobs one manager process runs with."""

    backends: Sequence[str]
    model: str
    slow_backend: Optional[int] = None
    slow_seconds: float = 2.0
    down_backend: Optional[int] = None
    admit: int = 0
    chat_down: bool = False


@dataclass
class _Backend:
    name: str
    url: str
    forward_url: str
    in_flight: int = 0
    peak_in_flight: int = 0
    requests: int = 0
    failed: int = 0


@dataclass
class _Counts:
    admitted: int = 0
    refused: int = 0
    dropped: int = 0
    in_flight: int = 0
    peak_in_flight: int = 0
    backends: List[_Backend] = field(default_factory=list)


def _closed_port() -> int:
    """A loopback port nothing listens on: bound once, then released."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class ReferenceManager:
    """The manager's handlers and counters; all of them run on one event loop."""

    def __init__(self, config: ManagerConfig) -> None:
        self.config = config
        self.counts = _Counts()
        for index, url in enumerate(config.backends):
            forward = url
            if config.down_backend == index:
                forward = f"http://127.0.0.1:{_closed_port()}"
            self.counts.backends.append(
                _Backend(name=f"backend-{index}", url=url, forward_url=forward)
            )
        self._session: Optional[aiohttp.ClientSession] = None

    async def start(self, app: web.Application) -> None:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=_FORWARD_SECONDS),
            connector=aiohttp.TCPConnector(limit=0),
        )

    async def stop(self, app: web.Application) -> None:
        if self._session is not None:
            await self._session.close()

    async def supported_models(self, request: web.Request) -> web.Response:
        return web.json_response({"supported_models": [self.config.model]})

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                backend.name: {
                    "status": "online",
                    "model": self.config.model,
                    "url": backend.url,
                    "in_flight": backend.in_flight,
                }
                for backend in self.counts.backends
            }
        )

    async def stats(self, request: web.Request) -> web.Response:
        counts = self.counts
        return web.json_response(
            {
                "admitted": counts.admitted,
                "refused": counts.refused,
                "dropped": counts.dropped,
                "in_flight": counts.in_flight,
                "peak_in_flight": counts.peak_in_flight,
                "per_backend": {
                    backend.name: {
                        "url": backend.url,
                        "requests": backend.requests,
                        "failed": backend.failed,
                        "in_flight": backend.in_flight,
                        "peak_in_flight": backend.peak_in_flight,
                    }
                    for backend in counts.backends
                },
            }
        )

    async def chat(self, request: web.Request) -> web.StreamResponse:
        counts = self.counts
        if self.config.chat_down:
            counts.dropped += 1
            # The body is read before the close: a socket closed with unread
            # bytes in its receive buffer is reset by the kernel, and the
            # client would see a reset instead of a connection closed without
            # a reply.
            await request.read()
            if request.transport is not None:
                request.transport.abort()
            # The connection is gone, so aiohttp writes nothing of this reply.
            return web.Response(status=500)
        body: Any = await request.json()
        # The admission check and the count it reads change with no await
        # between them, so concurrent requests are admitted one at a time.
        if self.config.admit and counts.in_flight >= self.config.admit:
            counts.refused += 1
            return web.json_response(
                {"error": BUSY_ERROR}, status=503, headers={"Retry-After": "1"}
            )
        backend = min(counts.backends, key=lambda b: b.in_flight)
        counts.admitted += 1
        counts.in_flight += 1
        counts.peak_in_flight = max(counts.peak_in_flight, counts.in_flight)
        backend.requests += 1
        backend.in_flight += 1
        backend.peak_in_flight = max(backend.peak_in_flight, backend.in_flight)
        try:
            if self.config.slow_backend is not None and backend is self._slow():
                await asyncio.sleep(self.config.slow_seconds)
            return await self._forward(backend, body)
        finally:
            backend.in_flight -= 1
            counts.in_flight -= 1

    def _slow(self) -> Optional[_Backend]:
        index = self.config.slow_backend
        if index is None or not 0 <= index < len(self.counts.backends):
            return None
        return self.counts.backends[index]

    async def _forward(self, backend: _Backend, body: Any) -> web.Response:
        assert self._session is not None
        try:
            async with self._session.post(
                f"{backend.forward_url}/v1/chat/completions", json=body
            ) as response:
                data = await response.json(content_type=None)
                if response.status != 200:
                    backend.failed += 1
                return web.json_response(data, status=response.status)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            # The lab manager answers any forward failure 500 with the text.
            backend.failed += 1
            logger.warning(
                "%s forward failed: %s: %s",
                backend.name,
                exception_type_name(exc),
                exception_text(exc),
            )
            return web.json_response({"error": exception_text(exc)}, status=500)


def build_app(config: ManagerConfig) -> web.Application:
    """The manager's aiohttp application for config."""
    manager = ReferenceManager(config)
    app = web.Application()
    app.on_startup.append(manager.start)
    app.on_cleanup.append(manager.stop)
    app.router.add_get("/supported_models", manager.supported_models)
    app.router.add_get("/health", manager.health)
    app.router.add_get("/stats", manager.stats)
    app.router.add_post("/chat", manager.chat)
    return app


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lb_reference_manager",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=18123)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", action="append", required=True)
    parser.add_argument("--slow-backend", type=int)
    parser.add_argument("--slow-seconds", type=float, default=2.0)
    parser.add_argument("--down-backend", type=int)
    parser.add_argument("--admit", type=int, default=0)
    parser.add_argument("--chat-down", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Serve the manager on 127.0.0.1 until interrupted or terminated."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    count = len(args.backend)
    for flag, index in (
        ("--slow-backend", args.slow_backend),
        ("--down-backend", args.down_backend),
    ):
        if index is not None and not 0 <= index < count:
            logger.error("%s names backend %d of %d", flag, index, count)
            return 2
    if args.admit < 0:
        logger.error("--admit must be at least 0")
        return 2
    config = ManagerConfig(
        backends=tuple(args.backend),
        model=args.model,
        slow_backend=args.slow_backend,
        slow_seconds=args.slow_seconds,
        down_backend=args.down_backend,
        admit=args.admit,
        chat_down=args.chat_down,
    )
    knobs: Dict[str, Any] = {
        "slow_backend": config.slow_backend,
        "down_backend": config.down_backend,
        "admit": config.admit,
        "chat_down": config.chat_down,
    }
    logger.info(
        "serving on 127.0.0.1:%d, backends %s, %s", args.port, config.backends, knobs
    )
    web.run_app(
        build_app(config),
        host="127.0.0.1",
        port=args.port,
        print=None,
        access_log=None,
        backlog=4096,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
