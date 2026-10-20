# <NOT_REVIEWED>
"""Conversation history rendering utilities."""

from __future__ import annotations

from typing import List

from fairlib.core.message import FRAMEWORK_MARKER_KEYS, Message, has_marker


class History:
    """Renders a list of Message objects into the text form the ReAct planner prompt expects."""

    def __init__(self, history: List[Message]):
        """
        Args:
            history: The conversation and reasoning steps so far.
        """
        self.history = history

    def render(self) -> str:
        """Render the messages as one string, or "No history yet." when empty.

        User messages get a "User Request:" prefix, except a user-role turn
        the framework wrote (one carrying a framework marker, such as an
        observation or a correction), which is rendered as its content alone.
        Assistant messages are included verbatim because they already carry
        thought and action formatting. Tool and system messages get no
        prefix; the planner writes the Observation label when it commits the
        turn to memory.

        Returns:
            The rendered history, one message per paragraph.
        """
        if not self.history:
            return "No history yet."

        rendered_parts = []
        for msg in self.history:
            if not hasattr(msg, "role") or not hasattr(msg, "content"):
                continue

            prefix = ""
            content = str(msg.content)

            if msg.role == "user" and any(
                has_marker(msg, key) for key in FRAMEWORK_MARKER_KEYS
            ):
                if content.strip():
                    rendered_parts.append(content)
                continue
            if msg.role == "user":
                prefix = "User Request:"
            elif msg.role == "assistant":
                rendered_parts.append(content)
                continue

            if content.strip():
                rendered_parts.append(f"{prefix} {content}")

        return "\n\n".join(rendered_parts)


__all__ = ["History"]
