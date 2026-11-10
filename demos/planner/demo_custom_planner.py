# <NOT_REVIEWED>
# demos/planner/demo_custom_planner.py
"""
Write your own planner by implementing AbstractPlanner, and run an agent on it.

Overview:
    LinePlanner asks the model for a one-line reply: CALL, a tool name and
    the tool input as a JSON object, or ANSWER and the answer. It builds its
    tool catalog with PromptBuilder from the registry, so no tool text is
    written by hand, and joins adjacent user turns with coalesce_user_turns
    before each call. The session log keeps each step and tool result as a
    value, and the planner renders them each time the history is read: a
    step in its own reply format, a tool result as fairlib's observation
    block, built with observation_text. The run's generation options arrive
    in aplan as the generation_options keyword, and the planner forwards
    them to the model.
    Each step carries the reply's usage and raw_text. One reply holds one
    call, and a tool name holding a space, which the CALL line cannot
    write, is refused when the planner prepares its prompt. The planner
    keeps the ABC's refusing defaults for prompt capture and apply, so it
    has no prompt configuration to export.
    The planner conformance suite checks LinePlanner against the
    AbstractPlanner contract over a scripted model, then a SimpleAgent runs
    one question on it with a real model.

Teaches:
    - AbstractPlanner: declare model_needs, implement aplan,
        render_step and render_observation (called on every read of the
        history), and override the llm and tool_registry properties
    - model_needs = ModelNeeds(): what the planner needs of its model; a
        planner that reads and writes text needs nothing more
    - aplan(messages, request, *, step, generation_options): messages are
        everything the model reads; request is the user's request, already
        the last user turn of messages, on the step that answers it, and None
        on a continuation, so the planner never sends it again
    - generation_options: the run's options for this call, forwarded to the
        model as keyword arguments
    - max_actions_per_turn: the most tool calls one reply holds, which the
        agent takes as its per-turn ceiling
    - ConfigurationError: a tool name the reply format cannot write is
        refused, naming the tool, before any model call (the suite's
        every_admitted_tool_name_is_handled_or_refused row)
    - PromptBuilder.add_tool_registry and render_tool_catalog: the tool
        catalog generated from each tool's input schema; example_call returns
        the call in the planner's own syntax and the catalog labels it
        "Example call:"
    - coalesce_user_turns: an observation and the turn after it reach the
        model as one user turn (the suite's the_model_request_is_well_formed
        row checks that no model call holds two user turns in a row)
    - ToolCallBatch, Action, Thought and FinalAnswer: the steps a planner
        returns, each carrying the reply's usage and raw_text
    - observation_text: the observation block a tool result reaches the
        model in, which render_observation returns as a user turn
    - PlannerParseError: a reply the planner cannot read; its message is the
        correction the model reads, after the agent's one-line frame (the
        suite's a_parse_failure_is_the_correction row)
    - PlannerCase(make=LinePlanner) and check_conformance: the planner
        conformance suite builds the planner as LinePlanner(llm, registry)
        over a scripted model, scripts the replies the planner itself
        renders, and reports each row of the contract with what it saw
    - SimpleAgent(llm, planner): the agent checks that the planner
        shares its llm and its executor's registry

You will see:
    The conformance report, one line per row: each passed, and the filter
    row not applicable, since LinePlanner streams no answer. Then the
    system prompt the planner builds with its generated catalog, then
    each step of the run: the step number, the request and the generation
    options the planner received (the request on step 0, None after it) and
    the model's one-line reply. Then the agent's final answer.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_custom_planner.py
"""

import asyncio
import json
import os
from typing import Any, List, Mapping, Optional, Sequence, Union

from fairlib import (
    AbstractPlanner,
    Action,
    ChatModel,
    ConfigurationError,
    FinalAnswer,
    HuggingFaceAdapter,
    Message,
    ModelNeeds,
    PlannerCase,
    PlannerParseError,
    PromptBuilder,
    SimpleAgent,
    SimpleCalculatorTool,
    Thought,
    ToolCallBatch,
    ToolExecutor,
    ToolRegistry,
    check_conformance,
    coalesce_user_turns,
    observation_text,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "What is 4821 * 37?"


class LinePlanner(AbstractPlanner):
    """A planner whose model replies with one line: CALL <tool> <input>, or ANSWER <text>."""

    # The planner reads and writes text, so it needs nothing of its model
    # beyond a chat reply.
    model_needs = ModelNeeds()

    def __init__(
        self, llm: ChatModel, tool_registry: ToolRegistry, *, show_steps: bool = False
    ) -> None:
        self._llm = llm
        self._tool_registry = tool_registry
        # show_steps prints what each aplan call receives and the model's reply.
        self._show_steps = show_steps

    @property
    def llm(self) -> ChatModel:
        return self._llm

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    @property
    def max_actions_per_turn(self) -> int:
        # The reply is one line, so it holds one call.
        return 1

    def system_prompt(self) -> str:
        """The instructions the model reads: the generated catalog, then the reply format."""
        for name in self._tool_registry.get_all_tools():
            # The CALL line ends the tool name at its first space.
            if " " in name:
                raise ConfigurationError(
                    f"LinePlanner cannot write the tool name {name!r}: "
                    "a CALL line ends the name at its first space."
                )
        builder = PromptBuilder()
        # Each catalog entry shows its example in this planner's call syntax;
        # the catalog writes the "Example call:" label before it.
        builder.add_tool_registry(
            self._tool_registry,
            example_call=lambda name, tool_input: f"CALL {name} {tool_input}",
        )
        return (
            "Answer the user's question. You can call these tools:\n"
            f"{builder.render_tool_catalog()}\n\n"
            "Reply with exactly one line, in one of two forms:\n"
            "CALL <tool name> <tool input as one JSON object>\n"
            "ANSWER <your answer for the user>"
        )

    def build_request(self, messages: Sequence[Message]) -> List[Message]:
        """The system prompt, then the messages: on a first step they end with the request."""
        request = [Message.system(self.system_prompt()), *messages]
        return coalesce_user_turns(request)

    def parse(self, reply: Message) -> Union[ToolCallBatch, FinalAnswer]:
        """Read one reply into a step that carries the reply's usage and text."""
        text = reply.text.strip()
        if text.startswith("ANSWER"):
            return FinalAnswer(
                text=text[len("ANSWER") :].strip(),
                usage=reply.usage,
                raw_text=reply.text,
            )
        if text.startswith("CALL"):
            first_line = text.splitlines()[0]
            name, _, payload = first_line[len("CALL") :].strip().partition(" ")
            try:
                tool_input = json.loads(payload)
            except json.JSONDecodeError:
                raise PlannerParseError(
                    f"The input after CALL {name} is not one JSON object.",
                    raw_output=reply.text,
                    usage=reply.usage,
                ) from None
            return ToolCallBatch(
                # This reply format carries no reasoning, so the thought is empty.
                thought=Thought(text=""),
                actions=(Action(tool_name=name, tool_input=tool_input),),
                usage=reply.usage,
                raw_text=reply.text,
            )
        raise PlannerParseError(
            "Start the reply with CALL or ANSWER.",
            raw_output=reply.text,
            usage=reply.usage,
        )

    async def aplan(
        self,
        messages: Sequence[Message],
        request: Optional[Message],
        *,
        step: int,
        generation_options: Mapping[str, Any],
    ) -> Union[ToolCallBatch, FinalAnswer]:
        if self._show_steps:
            asked = None if request is None else request.text
            print(f"  [planner] step {step}, request {asked!r}")
            print(f"  [planner] generation_options {generation_options}")
        # On the step that answers the request, messages already end with it;
        # on a continuation request is None. Either way the planner sends
        # messages as given and never adds the request.
        reply = await self._llm.ainvoke(
            self.build_request(messages), **generation_options
        )
        if self._show_steps:
            print(f"  [planner] the model replied: {reply.text}")
        return self.parse(reply)

    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        """Render a step in the reply format, so the history shows the model its own format."""
        if isinstance(step, FinalAnswer):
            content = f"ANSWER {step.text}"
        else:
            content = "\n".join(
                f"CALL {action.tool_name} {json.dumps(action.tool_input)}"
                for action in step.actions
            )
        return Message.assistant(content, usage=step.usage)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        """Render a tool result as a user turn holding fairlib's observation block."""
        return Message.user(observation_text(tool_name, observation))


async def main() -> None:
    print("Running the planner conformance suite on LinePlanner...")
    # The suite builds each planner it checks as LinePlanner(llm, registry).
    report = await check_conformance(PlannerCase(make=LinePlanner))
    print(report.render())

    print(f"\nLoading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    planner = LinePlanner(llm, registry, show_steps=True)

    print("\n--- The system prompt LinePlanner builds ---")
    print(planner.system_prompt())

    agent = SimpleAgent(
        llm,
        planner,
        tool_executor=ToolExecutor(registry),
        max_steps=4,
    )
    print(f"\nQuestion: {QUESTION}")
    # The run's options reach the planner's aplan as generation_options.
    answer = await agent.arun(QUESTION, generation_options={"max_tokens": 96})
    print(f"\nAgent: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
