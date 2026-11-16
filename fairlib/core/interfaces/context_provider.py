# <REVIEWED_APPROVED>
# fairlib/core/interfaces/context_provider.py
"""The contract of a context provider: messages an agent adds to one model request."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Optional, Sequence

from fairlib.core.message import Message

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.session_log import TranscriptView


class ContextProvider(abc.ABC):
    """Supplies messages the model reads with one request, which nothing stores.

    An agent asks each of its providers once for every model request it
    sends, each validator rewrite included, and a resumed run asks again, so
    an implementer answers from what it can read at the time of the call.
    The agent stamps each message Provenance.CONTEXT, so none is read as the
    request, and places them just before the turn's request, joined into its
    user turn. It screens their text as it screens a tool's result, counts
    them as untrusted toward the step's taint, and publishes them on
    ContextContributedEvent under id. It keeps none of them: the session log
    never holds one, so no compactor sees one and a resume reads none back.
    """

    @property
    @abc.abstractmethod
    def id(self) -> str:
        """A non-empty str naming this provider on its events and its errors.

        Keep it the same across runs, and do no I/O to answer it.
        """

    @abc.abstractmethod
    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        """Return the messages to add to the request about to be sent.

        view is the session as the request reads it; read it only. request is
        the turn's request as the conversation supplied it, the latest user
        message in view with no provenance, or None when view holds none.
        Return user-role messages holding only text and media blocks; an
        empty sequence adds nothing, and the agent refuses anything else with
        ConfigurationError. Raise to fail the run: the agent passes a
        FairlibError on as raised and anything else as ContextProviderError.
        """

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Route this provider's own events to events; None detaches them.

        It replaces any bus bound before and does no I/O. A model call it makes
        in a run reaches that run's bus without it, so it never binds a bus to a
        model. A provider that emits nothing keeps this default, which does
        nothing.
        """
