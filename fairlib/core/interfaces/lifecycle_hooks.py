# <NOT_REVIEWED>
# fairlib/core/interfaces/lifecycle_hooks.py
"""The lifecycle hook contracts: a check before each model call, and a rewrite after each tool call."""

from __future__ import annotations

from typing import Awaitable, Callable, Optional

from fairlib.core.lifecycle_hooks import (
    HookVeto,
    ObservationRewrite,
    PostToolHookContext,
    PreModelHookContext,
)

PreModelHook = Callable[[PreModelHookContext], Awaitable[Optional[HookVeto]]]
"""An async callable the agent awaits once per step, before it calls the planner.

It is passed as LifecycleHooks(pre_model=) and reads the step's history. It
returns None to let the step go on, or a HookVeto to end the run there, its
reason written as the run's answer. One that cannot run raises a FairlibError.
"""

PostToolHook = Callable[[PostToolHookContext], Awaitable[Optional[ObservationRewrite]]]
"""An async callable the agent awaits once for each settled call of a step, in call order.

It is passed as LifecycleHooks(post_tool=). A settled call is one that
succeeded, failed or did not run, and dispatched is False when it did not run:
an Authorizer denied it, or its input was refused before dispatch. The calls
of the step have taken effect. It returns None to leave the observation as it
is, or an ObservationRewrite whose text the ActionVerifier, the session log and
the model read in its place. The input screen has run by then, so a rewrite
holds only text the hook trusts. One that cannot run raises a FairlibError.
"""
