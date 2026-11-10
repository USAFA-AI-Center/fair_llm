# <NOT_REVIEWED>
# tests/scripted_channel.py
"""An input channel a test scripts with a function of the request, and the answers it gives."""

import asyncio
from typing import Any, Callable, List

from fairlib.core.interfaces.input_channel import InputChannel
from fairlib.core.session_records import InputRequest, InputResponse


class ScriptedChannel(InputChannel):
    """Answers each request with answer(request), awaited when it is a coroutine, and notes each request."""

    def __init__(self, answer: Callable[[InputRequest], Any]) -> None:
        self._answer = answer
        self.requests: List[InputRequest] = []

    async def request(self, request: InputRequest) -> Any:
        self.requests.append(request)
        value = self._answer(request)
        if asyncio.iscoroutine(value):
            value = await value
        return value


def yes(request: InputRequest) -> InputResponse:
    """A person's Yes to request."""
    return InputResponse(request.request_id, allowed=True)


def no(request: InputRequest) -> InputResponse:
    """A person's No to request."""
    return InputResponse(request.request_id, allowed=False)
