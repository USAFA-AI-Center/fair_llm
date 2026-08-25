# action/tools/builtin_tools/final_answer.py

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)

"""
The final-answer tool.

The live final-answer path is a planner sentinel: the ReAct planners and the
manager runner intercept a tool_name of "final_answer" directly, so this tool
is not normally dispatched through the executor. It exists so a consumer that
wants final_answer as a registerable tool has one that meets the typed
contract.
"""


class FinalAnswerTool(AbstractTool):
    """Return the final answer to the user and stop reasoning."""

    name = "final_answer"
    description = "Use this to return your final answer to the user and stop reasoning."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)
