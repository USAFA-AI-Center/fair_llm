# <REVIEWED_APPROVED>
# fairlib/core/authorization.py
"""The values of an authorization: the request an Authorizer reads and the Decision it returns.

Allow lets a call run, with arguments of its own when it rewrites the input.
Deny refuses it, and ends the run as well when ends_run is True. Ask says a
person must approve it. ToolExecutor builds one AuthorizationRequest per call
and walks its chain with it; Authorizer in fairlib.core.interfaces.authorizer is
the contract an adopter implements.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import type_name
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.types import SideEffect, Taint

if TYPE_CHECKING:
    from fairlib.core.interfaces.authorizer import Authorizer

__all__ = ["Allow", "Ask", "AuthorizationRequest", "Decision", "Deny"]


@dataclass(frozen=True)
class Allow:
    """Let the call run.

    Attributes:
        arguments: None to run the call with the input the request holds, or
            a dict to run it with instead. A dict that differs from
            AuthorizationRequest.tool_input in wire form is a rewrite: it is
            validated against the tool's input schema again, refused as a
            Deny when it does not validate, passed to the next authorizer,
            and named to the model in the call's observation.
    """

    arguments: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.arguments is not None and not isinstance(self.arguments, dict):
            raise ConfigurationError(
                f"Allow.arguments is a dict or None, not a {type_name(self.arguments)}."
            )


@dataclass(frozen=True)
class Deny:
    """Refuse the call; the pass stops at the first Deny.

    Attributes:
        reason: Why, in a sentence. With ends_run False the model reads it in
            the call's observation, so it says nothing the model must not see.
        ends_run: False settles a failed call the model reads and never
            retries. True ends the run with AuthorizationDeniedError, which the
            model never reads, and ends a run that delegated to this one.
    """

    reason: str
    ends_run: bool = False

    def __post_init__(self) -> None:
        if type(self.reason) is not str:
            raise ConfigurationError(
                f"Deny.reason is a str, not a {type_name(self.reason)}."
            )
        if type(self.ends_run) is not bool:
            raise ConfigurationError(
                f"Deny.ends_run is a bool, not a {type_name(self.ends_run)}."
            )


@dataclass(frozen=True)
class Ask:
    """Say a person must approve the call before it runs.

    The pass goes on past an Ask, and any Deny wins over it. When nobody
    denied, the person is asked through the security manager's input channel,
    once per Ask: any No is a Deny, all Yes runs the call. With no channel,
    or no answer, a top-level call pauses and a delegated one is denied.

    Attributes:
        prompt: What the person is asked, in a sentence.
    """

    prompt: str

    def __post_init__(self) -> None:
        if type(self.prompt) is not str:
            raise ConfigurationError(
                f"Ask.prompt is a str, not a {type_name(self.prompt)}."
            )


Decision = Union[Allow, Deny, Ask]
"""What an Authorizer returns for one call: an Allow, a Deny or an Ask."""


@dataclass(frozen=True)
class AuthorizationRequest:
    """What an authorizer is told about one tool call.

    Attributes:
        tool_name: The registered name of the tool the call names.
        tool_input: The validated input as JSON data in wire form, each key
            its wire key, so a dict holding its keys and a new limit is a
            rewrite the schema reads. Each authorizer is handed a copy of its
            own, so a change made in place reaches nothing; after a rewrite,
            the next authorizer reads the rewritten input.
        call_id: The id of the call: the Action's, or the one ToolExecutor
            minted for a dispatch whose Action holds none, which no other
            dispatch shares. A decision is held for the run per call id, for
            a call of the same tool with the same input.
        run_id: The id of the run the call is dispatched in.
        step: The agent loop step of the batch, or None for a direct drive.
        taint: How far the text the run's context holds can be trusted.
        side_effect: The tool's declared SideEffect.
        required_capability: The capability the tool declares, or None.
        reaches_network: Whether the tool declares it reaches the network.
        network_egress: The tool's network_egress declaration as it holds it,
            in a copy each authorizer is handed of its own, as tool_input is;
            the VERIFIED_NO_AGENT_SIDE_EGRESS marker is handed as itself.
        confinement: The isolation level the dispatch will reach: the tool's
            exec_isolation when it declares one, else the level its dispatch
            runs a child at (its isolation, bounded_tools= or
            limits.compute.tools), or None for a call in the agent's process.
    """

    tool_name: str
    tool_input: Any
    call_id: str
    run_id: str
    step: Optional[int]
    taint: Taint
    side_effect: SideEffect
    required_capability: Optional[str]
    reaches_network: bool
    network_egress: object
    confinement: Optional[IsolationLevel]


@dataclass(frozen=True)
class _Ambient:
    """What a dispatch hands any run inside it: the per-run chains above it and the taint."""

    authorizers: Tuple["Authorizer", ...]
    taint: Taint


# Set by ToolExecutor around each dispatch, so a run a tool opens (a worker's)
# meets the chains of the runs above it and cannot read below their taint. It
# crosses gather, a spawned task and to_thread, and not run_in_executor, a queue
# or a bounded child.
_AMBIENT: ContextVar[Optional[_Ambient]] = ContextVar(
    "fairlib_authorization_ambient", default=None
)
