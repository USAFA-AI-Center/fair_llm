# <NOT_REVIEWED>
"""
Lifecycle hooks veto or modify a request or a tool call inside the agent loop.

Overview:
    A help desk agent has a calculator, a recent_tickets tool, and a
    weather_lookup tool its policy forbids. The policy is a subclass of
    AbstractLifecycleHooks with one method per hook point: pre_model rewrites
    the request without the @helpdesk mention (until a later fairlib change,
    the model reads the stored original request and then the rewrite),
    pre_tool vetoes every tool but safe_calculator and recent_tickets and
    caps how many tickets one call may read, and post_tool labels each
    observation [audited]. A request for more tickets than the cap and a
    weather question run under it. A third run passes its own hooks to arun,
    and one of them raises.

Teaches:
    - AbstractLifecycleHooks: a policy class that overrides pre_model,
        pre_tool and post_tool, passed as SimpleAgent(lifecycle_hooks=...)
    - PreModelHookContext: the step and the request the model is about to
        read; current_request is None on every continuation step (each
        step after the first, and the first step of a resumed turn)
    - HookResult: proceed_default, veto, modify_request, modify_tool_input
        and modify_observation
    - LifecycleHookEvent: one per hook decision on the agent's bus, with
        its LifecycleHookPoint and LifecycleHookAction
    - CallableLifecycleHooks(pre_model=..., pre_tool=...): async functions
        as hooks, passed as arun(lifecycle_hooks=...) for one run in place of
        the agent's own
    - LifecycleHookError: raised when a hook itself raises; the run ends at
        once, and the cause is on __cause__
    - Message.provenance: Provenance.OBSERVATION picks the tool observations
        out of agent.transcript.messages

You will see:
    Each turn's hook lines, with the before and after of every change, and a
    note that the model reads the original request and then the rewrite: the
    model asks recent_tickets for six tickets and the hook lowers the limit
    to three. Then the observations the transcript holds: the three tickets
    the tool returned, prefixed [audited], and the weather call blocked
    before it ran. Then the third
    run's LifecycleHookError, with its step, hook point and cause.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/reliability/demo_lifecycle_hooks.py
"""

import asyncio
import os

from pydantic import BaseModel, Field

from fairlib import (
    AbstractLifecycleHooks,
    AbstractTool,
    CallableLifecycleHooks,
    ChatModel,
    HookResult,
    HuggingFaceAdapter,
    LifecycleHookAction,
    LifecycleHookError,
    LifecycleHookEvent,
    LifecycleHookPoint,
    PostToolHookContext,
    PreModelHookContext,
    PreToolHookContext,
    Provenance,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WindowCompactor,
)

# Default matches demos/getting_started/demo_single_agent_calculator.py; override with
# FAIR_LLM_DEMO_MODEL for a stronger instruct model if needed.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# Users address the help desk the way a chat channel does.
MENTION = "@helpdesk "

# The tools the help desk's policy lets run.
ALLOWED_TOOLS = ("safe_calculator", "recent_tickets")

# Tickets carry users' names and problems, so the policy lets one call read
# at most this many, whatever number the model asks for.
MAX_TICKETS = 3

# The help desk's queue, newest first.
TICKETS = (
    "T-108 Ana Ruiz: the second-floor printer jams on every page",
    "T-107 Ben Cole: cannot reach the VPN from home",
    "T-106 Kim Park: laptop battery drains in an hour",
    "T-105 Ana Ruiz: shared drive asks for a password every login",
    "T-104 Raj Iyer: projector in room 210 shows no signal",
    "T-103 Lee Moss: email will not sync on a new phone",
    "T-102 Kim Park: keyboard is missing the letter e",
    "T-101 Ben Cole: monitor flickers after the update",
)

# Calls each tool has left today. The table has no row for safe_calculator.
CALLS_LEFT_TODAY = {"weather_lookup": 0}


class CityInput(BaseModel):
    city: str = Field(description="The city to look up.")


class WeatherLookupTool(AbstractTool):
    """A registered tool the application's policy does not allow.

    It is in the registry, so the model sees it in the catalog and may call
    it; the pre-tool hook is what stops the call before it runs.
    """

    name = "weather_lookup"
    description = "Returns the current weather for a city."
    input_schema = CityInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: CityInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"Sunny and 21 C in {tool_input.city}.")


class TicketsInput(BaseModel):
    limit: int = Field(description="How many of the newest tickets to return.")


class RecentTicketsTool(AbstractTool):
    """Reads the help desk's newest tickets.

    The tool returns as many tickets as it is asked for; the pre-tool hook
    is where the application's cap on that number lives.
    """

    name = "recent_tickets"
    description = "Returns the help desk's most recent tickets, newest first."
    input_schema = TicketsInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: TicketsInput, context: ToolCallContext
    ) -> ToolOutput:
        newest = TICKETS[: tool_input.limit]
        return TextResult(result="\n".join(newest))


class HelpDeskPolicy(AbstractLifecycleHooks):
    """The help desk's policy, one method per hook point.

    The agent runs only the points a subclass overrides; this one overrides
    all three.
    """

    async def pre_model(self, context: PreModelHookContext) -> HookResult:
        # Only the first step carries the user's request; later steps
        # continue from the observations in history. The rewrite is for this
        # step only: the session log keeps the request as the user wrote it,
        # and every step reads it from there.
        if context.current_request is None:
            return HookResult.proceed_default()
        request = context.current_request.removeprefix(MENTION)
        if request == context.current_request:
            return HookResult.proceed_default()
        return HookResult.modify_request(request, reason="drop the mention")

    async def pre_tool(self, context: PreToolHookContext) -> HookResult:
        if context.tool_name not in ALLOWED_TOOLS:
            return HookResult.veto(
                f"blocked by policy: only safe_calculator and recent_tickets "
                f"may run, not {context.tool_name!r}"
            )
        # The cap is the application's rule, so the model is not told it;
        # the hook lowers a larger limit before the tool runs.
        if context.tool_name == "recent_tickets":
            if context.tool_input["limit"] > MAX_TICKETS:
                capped_input = dict(context.tool_input)
                capped_input["limit"] = MAX_TICKETS
                return HookResult.modify_tool_input(
                    capped_input,
                    reason=f"cap the read at {MAX_TICKETS} tickets",
                )
        return HookResult.proceed_default()

    async def post_tool(self, context: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation(
            f"[audited] {context.observation}",
            reason="append audit label",
        )


async def check_quota(context: PreToolHookContext) -> HookResult:
    """Veto a tool whose calls for today are spent.

    CALLS_LEFT_TODAY has no row for safe_calculator, so a calculator call
    raises KeyError here.
    """
    if CALLS_LEFT_TODAY[context.tool_name] <= 0:
        return HookResult.veto(f"no {context.tool_name} calls left today")
    return HookResult.proceed_default()


def _on_hook(event: LifecycleHookEvent) -> None:
    if event.hook_point is LifecycleHookPoint.PRE_MODEL:
        target = "the model call"
    else:
        target = event.tool_name
    print(
        f"  [hook] step={event.step} {event.hook_point.value} on {target}: "
        f"{event.action.value} {event.reason!r}"
    )
    if event.action is LifecycleHookAction.MODIFY:
        print(f"    before: {event.original_value}")
        print(f"    after:  {event.modified_value}")
        if event.hook_point is LifecycleHookPoint.PRE_MODEL:
            print(
                "    note: until a later fairlib change, the model reads the "
                "original request from the session log and then this rewrite"
            )


async def main() -> None:
    print(f"Loading local model {MODEL_NAME!r}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    tool_registry.register_tool(RecentTicketsTool())
    tool_registry.register_tool(WeatherLookupTool())

    planner = ReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a help desk assistant.\n"
        "You reason step-by-step to determine the best course of action. "
        "Use safe_calculator for arithmetic and recent_tickets to read the "
        "help desk's tickets. For a weather question, call weather_lookup. "
        "If a tool call is blocked, say so in your final answer. Keep final "
        "answers short."
    )

    policy = HelpDeskPolicy()
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        compactor=WindowCompactor(30),
        max_steps=8,
        lifecycle_hooks=policy,
    )
    agent.events.subscribe(LifecycleHookEvent, _on_hook)

    questions = (
        (
            "Allowed tool: the hooks rewrite the request and the tool input",
            "@helpdesk Show me the 6 most recent tickets.",
        ),
        (
            "Blocked tool: the pre-tool hook vetoes the call before it runs",
            "@helpdesk What is the weather in Denver right now?",
        ),
    )
    for title, question in questions:
        print(f"\n=== {title} ===")
        print(f"You: {question}")
        # The questions are independent, so each starts from a clean
        # history.
        await agent.session_log.reset()
        answer = await agent.arun(question)
        print("  Observations this turn, as the transcript holds them:")
        for message in agent.transcript.messages:
            if message.provenance is Provenance.OBSERVATION:
                print(f"    {message.text}")
        print(f"Agent: {answer}")

    # Hooks passed to arun replace the agent's own for that run, so the
    # policy's request rewrite is passed again beside the quota check.
    print("\n=== A hook that raises: the quota table has no safe_calculator row ===")
    question = "@helpdesk What is 12 * 7?"
    print(f"You: {question}")
    await agent.session_log.reset()
    run_hooks = CallableLifecycleHooks(
        pre_model=policy.pre_model,
        pre_tool=check_quota,
    )
    try:
        answer = await agent.arun(question, lifecycle_hooks=run_hooks)
    except LifecycleHookError as error:
        print(
            f"The run ended: LifecycleHookError on step {error.step} at "
            f"{error.hook_point}, caused by {type(error.__cause__).__name__}"
        )
    else:
        print(f"Agent: {answer}")
    print("\nLifecycle hooks demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
