# action/tools/builtin_tools/final_answer.py

from fairlib.core.interfaces.tools import AbstractTool, SideEffect, StringInput, TextResult, ToolOutput

"""
The final-answer tool.

Note that the live final-answer path in the framework is a planner sentinel:
the ReAct planners and the manager runner intercept a tool_name of
"final_answer" directly and treat its input as the terminal answer, so this
tool is not normally dispatched through the executor. It is kept as a
contract-conforming tool so a consumer that wants final_answer as a real,
registerable tool has one, and so every tool in the package meets the typed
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
