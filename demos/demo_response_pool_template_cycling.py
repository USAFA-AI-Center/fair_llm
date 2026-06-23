"""Demo: deterministic response-pool cycling inside an agent tool loop.

Run with:
    PYTHONPATH=. python demos/demo_response_pool_template_cycling.py
"""

import asyncio

from demo_agentic_support import ScriptedChatModel, build_agent, react_json
from fairlib import ResponsePool
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, StringInput, TextResult, ToolOutput


class TutorRedirectTool(AbstractTool):
    """Tool that uses ResponsePool to vary tutor redirect wording."""

    name = "tutor_redirect"
    description = "Returns a deterministic, non-repetitive tutor redirect message for a hint."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, pool: ResponsePool) -> None:
        self.pool = pool

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=self.pool.render(hint=tool_input.input))


async def main() -> None:
    pool = ResponsePool(
        [
            "Let's try a smaller step: {hint}",
            "Another way to approach it: {hint}",
            "Redirecting to the core idea: {hint}",
        ]
    )
    llm = ScriptedChatModel(
        [
            react_json("tutor_redirect", "factor first", "The student needs a gentle redirect."),
            react_json("final_answer", "Let's try a smaller step: factor first", "The redirect tool produced the response."),
            react_json("tutor_redirect", "draw the graph", "Cycle to the next template for another hint."),
            react_json("final_answer", "Another way to approach it: draw the graph", "The redirect tool produced the response."),
            react_json("tutor_redirect", "check units", "Cycle to the third template for the next hint."),
            react_json("final_answer", "Redirecting to the core idea: check units", "The redirect tool produced the response."),
        ]
    )
    agent = build_agent(llm, [TutorRedirectTool(pool)])

    for prompt in [
        "Student is stuck on factoring.",
        "Student is stuck on graphing.",
        "Student forgot units.",
    ]:
        print("User:", prompt)
        print("Agent:", await agent.arun(prompt))

    saved = {"index": pool.state().index}
    restored = ResponsePool(["A: {hint}", "B: {hint}", "C: {hint}"])
    restored.load_state(saved)
    print("Restored cursor preview:", restored.peek().format(hint="same cursor"))


if __name__ == "__main__":
    asyncio.run(main())
