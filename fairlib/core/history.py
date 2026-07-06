"""Conversation history rendering utilities."""

from __future__ import annotations

from typing import List

from fairlib.core.message import Message


class History:
    """
    Renders the conversation history for inclusion in a prompt.

    This class plays a critical role in the ReAct loop by translating the
    agent's internal memory (a list of Message objects) into the specific
    textual format that the planner's Language Model is expecting to see.
    It deliberately formats certain message roles to match the patterns
    established in the planner's few-shot examples.
    """

    def __init__(self, history: List[Message]):
        """
        Initializes the History item.

        Args:
            history: A list of Message objects representing the conversation
                     and reasoning steps so far.
        """
        self.history = history

    def render(self) -> str:
        """
        Renders the list of messages into a single string.

        This method intelligently formats messages to align with the ReAct
        prompting style:
        - Messages with role="user" are prefixed with "User Request:".
        - Messages with role="assistant" are included as raw content because
          they already contain thought/observation formatting.
        - Messages with role="tool" are no longer specially prefixed because
          the "Observation:" prefix is written by the planner's
          format_observation_for_memory when the agent commits the turn.

        Returns:
            A formatted string representing the conversation history, with each
            message on a new line, or a default string if the history is empty.
        """
        if not self.history:
            return "No history yet."

        rendered_parts = []
        for msg in self.history:
            if not hasattr(msg, "role") or not hasattr(msg, "content"):
                continue

            prefix = ""
            content = str(msg.content)

            if msg.role == "user":
                prefix = "User Request:"
            elif msg.role == "assistant":
                rendered_parts.append(content)
                continue

            if content.strip():
                rendered_parts.append(f"{prefix} {content}")

        return "\n\n".join(rendered_parts)


__all__ = ["History"]
