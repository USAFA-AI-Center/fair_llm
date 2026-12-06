# fairlib/core/interfaces/input_screen.py
"""The input screen contract: what text a security manager lets through."""

from __future__ import annotations

from typing import Awaitable, Callable

from fairlib.core.events import Verdict

InputScreen = Callable[[str], Awaitable[Verdict]]
"""An async callable that screens one text, passed as SecurityManager(input_screen=).

It reads the text and returns a Verdict: Verdict.approve() to let it through,
or Verdict.reject(reason) to refuse it, with a str reason saying what it found.
The reason is for the log and for events, never for the model, so it names
the kind of finding and never repeats the text.

One screen judges text at four sites, and it must expect the text each
hands it: a tool call's input, as the input's JSON text, before the call
runs; a user turn, as the text of the turn a Perception made of the
caller's input, before the run starts; an observation, as the text the
model would read for one tool result that reached its tool, before the
planner frames it; and a context provider's message, as its text, before
it joins a model request.

The screen may do I/O, such as asking a classifier, and awaits it. One that
cannot judge raises a FairlibError, and a raise never reads as an approval.
"""
