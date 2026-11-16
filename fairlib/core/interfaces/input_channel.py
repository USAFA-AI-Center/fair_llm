# <REVIEWED_APPROVED>
# fairlib/core/interfaces/input_channel.py
"""The InputChannel contract: how a policy's question about a tool call reaches a person."""

from abc import ABC, abstractmethod
from typing import Union

from fairlib.core.session_records import InputRequest, InputResponse, Unavailable


class InputChannel(ABC):
    """Carries an authorizer's Ask to a person and brings back the answer.

    Implement request, and pass the channel as SecurityManager(input_channel=);
    a manager derived from it shares it. The executor sends one InputRequest
    per Ask, never a tool's own InputRequired, which pauses its call however
    a channel could answer. A channel holds its connection to a person, such
    as a console, a UI or a socket. Several requests can be awaited at once,
    from parallel calls and delegations, so a channel that can ask one thing
    at a time queues them itself. A raise or a return of anything but an
    InputResponse or Unavailable fails the run closed, as an authorizer's
    does, and never reads as an answer. A cancellation propagates.
    """

    @abstractmethod
    async def request(self, request: InputRequest) -> Union[InputResponse, Unavailable]:
        """Ask the person request.prompt about the call request names, once.

        Return an InputResponse naming request.request_id: allowed=False is a
        Deny, and all Yes runs the call with request.tool_input or with the
        arguments the person rewrote, which go to the authorizers again.
        Return Unavailable when nobody can answer now: the call pauses, or
        inside a delegation is refused.
        """
