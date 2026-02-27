# fairlib.modules.planning/direct_planner.py
"""
DirectToolPlanner: A zero-LLM-call planner for single-tool agents.

For agents that have exactly one tool, the ReAct planning loop wastes LLM calls:
one to "decide" to use the only tool, and another to format the output as a
final answer. This planner deterministically routes input -> tool -> output
with no LLM overhead.

Compatible with SimpleAgent.arun() — it implements the same AbstractPlanner
interface, returning (Thought, Action) or FinalAnswer as expected.
"""
import logging
from typing import List, Tuple, Union

from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought

logger = logging.getLogger(__name__)


class DirectToolPlanner(AbstractPlanner):
    """
    A planner that deterministically routes to a single tool with zero LLM calls.

    First call (user_input non-empty): returns (Thought, Action) pointing to
    the configured tool with the user_input passed through.

    Second call (user_input empty): extracts the last Observation from history
    and returns it as a FinalAnswer.
    """

    def __init__(self, tool_name: str):
        self.tool_name = tool_name

    def plan(
        self, messages: List[Message], user_input: str = "", **kwargs
    ) -> Union[Tuple[Thought, Action], FinalAnswer]:
        return self._route(messages, user_input)

    async def aplan(
        self, messages: List[Message], user_input: str = "", **kwargs
    ) -> Union[Tuple[Thought, Action], FinalAnswer]:
        return self._route(messages, user_input)

    def _route(
        self, messages: List[Message], user_input: str
    ) -> Union[Tuple[Thought, Action], FinalAnswer]:
        if user_input:
            logger.info(
                "DirectToolPlanner: routing input to tool '%s'", self.tool_name
            )
            return (
                Thought(text=f"Routing directly to {self.tool_name}."),
                Action(tool_name=self.tool_name, tool_input=user_input),
            )

        # Extract the last observation from history
        observation_text = self._extract_last_observation(messages)
        logger.info("DirectToolPlanner: returning observation as FinalAnswer")
        return FinalAnswer(text=observation_text)

    @staticmethod
    def _extract_last_observation(messages: List[Message]) -> str:
        """Walk history backwards to find the most recent Observation."""
        for msg in reversed(messages):
            if msg.role == "system" and msg.content.startswith("Observation: "):
                return msg.content[len("Observation: "):]
        # Fallback: return the last message content if no observation found
        if messages:
            return messages[-1].content
        return ""
