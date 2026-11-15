# <REVIEWED_APPROVED>
# fairlib/core/interfaces/authorizer.py
"""The Authorizer contract: the one answer to whether a tool call may run, and with what arguments."""

from abc import ABC, abstractmethod

from fairlib.core.authorization import AuthorizationRequest, Decision


class Authorizer(ABC):
    """Decides whether one tool call may run, and with what arguments.

    Declare name, a non-empty str that each AuthorizationEvent carries as who
    decided. Implement authorize. A decision is held per call id for the run,
    for a call of the same tool with the same input, so an authorizer never
    relies on being asked again about a call it decided: a retry of the same
    call reuses it. Never change the request in place; return
    Allow(arguments) to rewrite the input. A custom loop that wants a
    decision held across its own retry mints ids on its Actions. The chain
    runs one call at a time per run, in call order, but not across parallel
    delegations, which are runs of their own: a policy shared across
    parallel delegations that awaits between a read and a write holds a lock
    of its own. A person's rewrite of an Ask's arguments is decided anew.
    """

    name: str

    @abstractmethod
    async def authorize(self, request: AuthorizationRequest) -> Decision:
        """Return Allow, Deny or Ask for the call request describes.

        Anything else, and a raise, ends the run; neither reads as Allow. A
        cancellation propagates.
        """
