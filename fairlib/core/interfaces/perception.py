# <NOT_REVIEWED>
# fairlib/core/interfaces/perception.py
"""The perception contract: how an agent turns what it is given into its user turn."""

from __future__ import annotations

from typing import Awaitable, Callable

from fairlib.core.message import Message

Perception = Callable[[object], Awaitable[Message]]
"""An async callable that turns an agent's input into its user turn.

It is passed as SimpleAgent(perception=), receives what arun was given, of
any type, and returns a Message with role "user", non-empty text and no
provenance. That Message is the user turn: the agent screens it, commits it
and every step reads it, and the trace keeps its text. Redaction belongs to
Perception: what it returns is all the log, the model and the trace keep of
the input, since it runs before anything is stored. It is not called when a
resume continues a recorded turn.

One that cannot take an input refuses it with InvalidAgentInputError, and one
that cannot run raises a FairlibError.
"""
