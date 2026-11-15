# <REVIEWED_APPROVED>
# fairlib/core/lifecycle_hooks.py
"""The values of a lifecycle hook: the context it reads, the answer it returns, and the record that holds the hooks.

A pre-model hook reads a PreModelHookContext and returns a HookVeto or None. A
post-tool hook reads a PostToolHookContext and returns an ObservationRewrite or
None. LifecycleHooks holds one hook per point and is passed to SimpleAgent;
PreModelHook and PostToolHook in fairlib.core.interfaces.lifecycle_hooks are the
contracts an adopter implements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import type_name
from fairlib.core.message import Message
from fairlib.core.types import ToolOutput

if TYPE_CHECKING:
    from fairlib.core.interfaces.lifecycle_hooks import PostToolHook, PreModelHook

__all__ = [
    "HookVeto",
    "LifecycleHooks",
    "ObservationRewrite",
    "PostToolHookContext",
    "PreModelHookContext",
]


def _refuse_unless_text(field: str, value: object, *, blank: bool = False) -> None:
    """Refuse a value that is not a str, or a blank one unless blank is True."""
    if isinstance(value, str) and (blank or value.strip()):
        return
    wanted = "a str" if blank else "a non-empty str"
    got = f"a {type_name(value)}" if not isinstance(value, str) else "a blank str"
    raise ConfigurationError(f"{field} is {wanted}, not {got}.")


@dataclass(frozen=True)
class PreModelHookContext:
    """What a pre-model hook reads, once per step before the planner is called.

    Attributes:
        step: The step of the run, from 0.
        history: The messages the step plans from.
        current_request: The user's request on the step that answers it, and
            None on every continuation step: each step after the first, and
            the first step of a resume that continues a recorded turn.
    """

    step: int
    history: Tuple[Message, ...]
    current_request: Optional[str]


@dataclass(frozen=True)
class PostToolHookContext:
    """What a post-tool hook reads, once for each settled call of a step.

    Attributes:
        dispatched: False when the call did not run: an Authorizer denied it,
            or its input was refused before dispatch. succeeded is then False
            and the observation is fairlib's text saying so.
        output: When succeeded is True, a copy of the ToolOutput the tool
            returned, whole even when the observation was cut to the
            executor's cap; None for a call that failed or did not run.
    """

    step: int
    tool_name: str
    tool_input: object
    observation: str
    succeeded: bool
    call_id: Optional[str] = None
    dispatched: bool = True
    output: Optional[ToolOutput] = None


@dataclass(frozen=True)
class HookVeto:
    """A pre-model hook's refusal of a step, which ends the run.

    Attributes:
        reason: A non-empty str, the run's answer, cut to the feedback cap.
    """

    reason: str

    def __post_init__(self) -> None:
        _refuse_unless_text("HookVeto.reason", self.reason)


@dataclass(frozen=True)
class ObservationRewrite:
    """A post-tool hook's replacement for a call's observation.

    Attributes:
        observation: A non-empty str the verifier, the session log and the
            model read in place of the call's observation. It is not screened.
        reason: Why, for the LifecycleHookEvent; the model does not read it.
    """

    observation: str
    reason: str = ""

    def __post_init__(self) -> None:
        _refuse_unless_text("ObservationRewrite.observation", self.observation)
        _refuse_unless_text("ObservationRewrite.reason", self.reason, blank=True)


@dataclass(frozen=True, kw_only=True)
class LifecycleHooks:
    """The hooks an agent runs: one per point, or None to run none there.

    Passed as SimpleAgent(lifecycle_hooks=) or arun(lifecycle_hooks=), where a
    run's record replaces the agent's for that run.

    Raises:
        ConfigurationError: When a hook given is not callable.
    """

    pre_model: Optional[PreModelHook] = None
    post_tool: Optional[PostToolHook] = None

    def __post_init__(self) -> None:
        for name, hook in (
            ("pre_model", self.pre_model),
            ("post_tool", self.post_tool),
        ):
            if hook is not None and not callable(hook):
                raise ConfigurationError(
                    f"LifecycleHooks.{name} must be callable or None; got {type_name(hook)}."
                )
