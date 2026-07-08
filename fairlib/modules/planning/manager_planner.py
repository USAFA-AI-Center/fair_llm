# fairlib.modules.planning/manager_planner.py
"""The manager's delegation planner.

ManagerPlanner is the brain of a hierarchical team's manager agent: each turn
it either delegates one sub-task to a named worker or emits the final answer.
It lives here with the other text planners (it IS one - same shell, same
typed parse contract); HierarchicalAgentRunner, the orchestrator that drives
it, stays in fairlib.modules.agent.multi_agent_runner.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here,
next to the parser that depends on them.
"""

import json
import logging
import re
from typing import Dict, List, Optional, Tuple, Union

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.core.prompts import FormatInstruction, PromptBuilder, ToolInstruction
from fairlib.modules.planning.base_react_planner import (
    BaseReActPlanner,
)
from fairlib.core.json_utils import safe_json_loads

logger = logging.getLogger(__name__)


class ManagerPlanner(BaseReActPlanner):
    """
    A specialized planner for a manager agent that delegates tasks.
    This version uses robust JSON parsing and is truly asynchronous.

    The class shell lives on BaseReActPlanner; this class supplies the
    delegation prompt, the worker catalog (instead of a tool registry),
    and the strict single-action parser. The planner automatically merges
    mandatory format instructions with any user-provided prompt_builder,
    ensuring the parser always works correctly.
    """

    def __init__(self, llm: AbstractChatModel,
                 workers: Dict[str, BaseAgent],
                 prompt_builder: Optional[PromptBuilder] = None):
        self.workers = workers
        super().__init__(llm, tool_registry=None, prompt_builder=prompt_builder)


    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_json_response depends on.

        Parser-coupled, so they live here in code rather than in the prompt
        file: editing them without editing the parser breaks every turn.
        The final_answer sentinel is advertised INLINE here (see
        _final_answer_instruction, which declines the catalog line) - this
        text is what keeps the manager loop able to terminate.
        """
        return [
            FormatInstruction(
                "# --- RESPONSE FORMAT (MANDATORY) ---\n"
                "Your response MUST contain EXACTLY ONE 'Thought' and ONE 'Action' block.\n"
                "The Action MUST be a single JSON object with 'tool_name' and 'tool_input'.\n\n"
                "Thought: [Your reasoning about what to do next]\n"
                "Action: {\"tool_name\": \"...\", \"tool_input\": ...}\n\n"
                "To delegate a task to a worker:\n"
                "Action: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"WorkerName\", \"task\": \"The task description\"}}\n\n"
                "To provide a final answer:\n"
                "Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"Your complete answer here\"}\n\n"
                "'delegate' and 'final_answer' are the ONLY two valid tool_name values. "
                "You have no tools of your own and must never invent one; to get any "
                "work done, delegate it to one of your workers by name.\n\n"
                "==> CRITICAL: Your response MUST end immediately after your Action JSON. "
                "Do NOT continue with more Thoughts or Actions. Do NOT simulate tool observations. "
                "Output exactly ONE Thought and ONE Action, then STOP."
            ),
            FormatInstruction(
                "# --- YOUR DECISION PROCESS ---\n"
                "On every turn, you must follow these steps:\n"
                "1. Look at the original 'User Request' to understand the overall goal.\n"
                "2. Look at the MOST RECENT message in the history. It will be a 'Tool Observation' from a worker if you have delegated a task.\n"
                "3. **Decide:** Based on the observation and the overall goal, what is the very next logical step?\n"
                "   - If you need more information to meet the goal, delegate the next sub-task to the correct worker.\n"
                "   - If the observation gives you all the information needed to complete the goal, use the 'final_answer' tool to provide the complete, synthesized answer.\n"
                "4. Output your Thought and Action, then STOP. Wait for the next turn."
            ),
        ]

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        # The manager prompt advertises final_answer inline, not as a
        # catalog entry.
        return None

    def _attach_catalog(self, builder: PromptBuilder) -> None:
        # The base attaches the (absent) registry and the (declined)
        # final_answer line; the manager's own catalog is its worker roster.
        super()._attach_catalog(builder)
        builder.add_worker_dict(self.workers)

    def _catalog_snapshot(self) -> Tuple[Tuple[str, object], ...]:
        # The catalog entries are the worker agents themselves, so replacing
        # a worker under the same name invalidates the prompt cache (the
        # base compares entries by identity and holds them alive); mutating
        # a worker's role_description in place is not detected - call
        # invalidate_prompt_cache().
        return tuple(sorted(self.workers.items(), key=lambda pair: pair[0]))

    def _parse_response(
        self, response_text: str
    ) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        return self._parse_json_response(response_text)

    def format_turn_for_memory(
        self, step: Union[Tuple[Thought, Action], FinalAnswer]
    ) -> Message:
        """Serialize a manager plan step for storage in the manager's memory.

        Narrower than the AbstractPlanner signature by the round-trip
        invariant documented on the interface: this method never receives
        a step shape this planner cannot produce, and ManagerPlanner never
        produces a ToolCallBatch (emits_tool_call_batches stays False).

        For a (Thought, Action) tuple the runner historically stores only the
        thought text (the action drives delegation rather than history), so
        this method preserves that shape byte-for-byte. For a FinalAnswer
        the method emits the answer text directly; the default
        HierarchicalAgentRunner does not persist FinalAnswer turns, but
        subclasses or alternative runners may call this uniformly.
        """
        if isinstance(step, FinalAnswer):
            return Message(role="assistant", content=step.text)
        thought, _action = step
        return Message(role="assistant", content=thought.text)

    def _parse_json_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Parse the manager's response under the strict delegation contract.

        Expects a JSON object with 'tool_name' and 'tool_input' keys. A
        leading 'Thought:' prefix before the JSON object is allowed. Any
        deviation raises PlannerParseError so the runner can re-prompt
        the manager rather than letting unstructured text reach the user.

        Raises:
            PlannerParseError: when the response does not contain a
                parsable JSON action block with the required keys. The
                response text rides on the error's raw_output attribute
                (capped at PLANNER_RAW_OUTPUT_MAX by the error type).
        """
        try:
            # Manager prompts may include a Thought: prose prefix before
            # the JSON object. Extract first-'{' to last-'}' with find/rfind
            # rather than a greedy DOTALL regex: on degenerate brace-heavy
            # model output the unanchored regex backtracks quadratically and
            # pins the event loop; this scan is linear.
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start == -1 or end < start:
                raise PlannerParseError(
                    "No JSON object found in the response.",
                    raw_output=response_text,
                )

            action_json_str = response_text[start : end + 1]
            thought_text = response_text[:start].strip()
            thought_text = re.sub(r'\*?\s*Thought\s*\*?:\s*', '', thought_text, flags=re.IGNORECASE).strip()

            action_data = safe_json_loads(action_json_str)
            tool_name = action_data.get("tool_name")
            tool_input = action_data.get("tool_input")

            if not tool_name or tool_input is None:
                raise PlannerParseError(
                    "Parsed action JSON is missing 'tool_name' or 'tool_input'.",
                    raw_output=response_text,
                )

            thought = Thought(text=thought_text if thought_text else "No thought provided.")

            if self._is_final_answer_name(str(tool_name)):
                return FinalAnswer(text=str(tool_input))

            return thought, Action(tool_name=tool_name, tool_input=tool_input)

        except (json.JSONDecodeError, KeyError, ValueError, AttributeError) as e:
            logger.warning("ManagerPlanner: response did not contain a parsable JSON action block.")
            raise PlannerParseError(
                "ManagerPlanner: LLM response did not contain a parsable "
                "JSON action block with the required keys. The planner "
                "contract requires a JSON object with 'tool_name' and "
                "'tool_input' (a 'Thought:' prefix before the JSON is "
                "allowed).",
                raw_output=response_text,
            ) from e
