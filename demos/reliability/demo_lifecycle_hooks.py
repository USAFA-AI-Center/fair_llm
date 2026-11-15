# <REVIEWED_APPROVED>
# demos/reliability/demo_lifecycle_hooks.py
"""
Lifecycle hooks veto a step before the model is called and rewrite an observation after a tool call.

Overview:
    A help desk agent has a calculator, a recent_tickets tool, and a
    weather_lookup tool its policy forbids. Each part of the policy sits on
    the seam that owns its decision. A Perception drops the @helpdesk mention
    from each request before it is stored. An Authorizer on the security
    manager denies every tool but simple_calculator and recent_tickets, and caps
    how many tickets one call may read. The lifecycle hooks do the rest: the
    pre-model hook answers a password request itself, so the model is never
    called, and the post-tool hook labels each observation [audited]. A last
    run passes its own authorizer to arun: a daily quota that denies the
    calculator once its call for the day is spent.

Teaches:
    - LifecycleHooks(pre_model=..., post_tool=...): two async functions,
        passed as SimpleAgent(lifecycle_hooks=...)
    - PreModelHookContext and HookVeto: a pre-model hook reads the step's
        request and history, and a HookVeto ends the run with its reason as
        the answer
    - PostToolHookContext and ObservationRewrite: a post-tool hook reads each
        settled call, and an ObservationRewrite is the observation the model
        reads in its place
    - LifecycleHookEvent: one per hook decision on the agent's bus, with its
        LifecycleHookPoint and LifecycleHookAction
    - Authorizer with Allow(arguments=...) and Deny: whether a call runs and
        with what input, on SecurityManager(authorizers=...) or for one run as
        arun(authorizers=...)
    - Perception: the user turn the log, the model and the trace keep
    - Message.provenance: Provenance.OBSERVATION picks the tool observations
        out of agent.transcript.messages
    - AuthorizationEvent: each verdict, with the model's input and the input
        it holds
    - LoopGuardTrippedEvent: a repeated call, if the model repeats one

You will see:
    Each run's user turn without the mention, its hook lines with the before
    and after of every rewrite, and the observations the transcript holds.
    The model asks recent_tickets for six tickets; the authorizer runs the
    call with a limit of three, and the observation, prefixed [audited],
    names that rewrite. The weather call is denied before it runs. The
    password request is answered by the pre-model hook with no model call.
    In the last run the first calculator call runs and the next is denied by
    the quota. Every authorizer line shows the input the model asked for, and
    each allow line the input the verdict holds. If the model repeats a call,
    a loop guard line marks it.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/reliability/demo_lifecycle_hooks.py
"""

import asyncio
import os
from typing import Dict, Optional

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    Allow,
    AuthorizationEvent,
    AuthorizationRequest,
    Authorizer,
    ChatModel,
    Decision,
    Deny,
    HookVeto,
    HuggingFaceAdapter,
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
    LifecycleHooks,
    LocalWorkspace,
    LoopGuardTrippedEvent,
    Message,
    ObservationRewrite,
    PostToolHookContext,
    PreModelHookContext,
    Provenance,
    ReActPlanner,
    RoleDefinition,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    SimpleCalculatorTool,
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
ALLOWED_TOOLS = ("simple_calculator", "recent_tickets")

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


class CityInput(BaseModel):
    city: str = Field(description="The city to look up.")


class WeatherLookupTool(AbstractTool):
    """A registered tool the application's policy does not allow.

    It is in the registry, so the model sees it in the catalog and may call
    it; the authorizer is what stops the call before it runs.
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

    The tool returns as many tickets as it is asked for; the authorizer is
    where the application's cap on that number lives.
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


class HelpDeskPolicy(Authorizer):
    """Lets only the allowed tools run, and caps how many tickets one call reads."""

    name = "help-desk-policy"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if request.tool_name not in ALLOWED_TOOLS:
            allowed = " and ".join(ALLOWED_TOOLS)
            return Deny(f"Only {allowed} may run, not {request.tool_name}.")
        if request.tool_name == "recent_tickets":
            if request.tool_input["limit"] > MAX_TICKETS:
                return Allow(arguments={**request.tool_input, "limit": MAX_TICKETS})
        return Allow()


class DailyQuota(Authorizer):
    """Lets each tool run a set number of times, and denies it after that."""

    name = "daily-quota"

    def __init__(self, calls_per_tool: int) -> None:
        self.calls_per_tool = calls_per_tool
        self.calls_made: Dict[str, int] = {}

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        made = self.calls_made.get(request.tool_name, 0)
        if made >= self.calls_per_tool:
            return Deny(f"The {request.tool_name} quota for today is spent.")
        self.calls_made[request.tool_name] = made + 1
        return Allow()


async def drop_mention(raw: object) -> Message:
    """A Perception: the user turn is the request without the @helpdesk mention."""
    return Message.user(str(raw).removeprefix(MENTION))


async def route_passwords(context: PreModelHookContext) -> Optional[HookVeto]:
    """A pre-model hook: a password request goes to the security desk, not the model."""
    request = context.current_request or ""
    if "password" in request.lower():
        return HookVeto("Password resets are handled by the security desk at x4100.")
    return None


async def audit_label(context: PostToolHookContext) -> Optional[ObservationRewrite]:
    """A post-tool hook: every observation the model reads carries an audit label."""
    return ObservationRewrite(f"[audited] {context.observation}", reason="audit label")


def on_hook(event: LifecycleHookEvent) -> None:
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


def on_authorization(event: AuthorizationEvent) -> None:
    # A Deny holds no input, so only an allow or an ask line shows one.
    held = "" if event.kind == "deny" else f", the verdict holds {event.arguments}"
    print(
        f"  [authorizer] {event.kind} {event.tool_name}: the model asked "
        f"{event.tool_input}{held}"
    )


def on_loop_guard(event: LoopGuardTrippedEvent) -> None:
    print(f"  [loop guard] step={event.step}: a call made {event.count} times")


def build_agent(llm: ChatModel) -> SimpleAgent:
    """The help desk agent: its tools, its authorizer, its perception and its hooks."""
    tool_registry = ToolRegistry()
    tool_registry.register_tool(SimpleCalculatorTool())
    tool_registry.register_tool(RecentTicketsTool())
    tool_registry.register_tool(WeatherLookupTool())

    planner = ReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a help desk assistant.\n"
        "You reason step-by-step to determine the best course of action. "
        "Use simple_calculator for arithmetic and recent_tickets to read the "
        "help desk's tickets. For a weather question, call weather_lookup. "
        "Keep final answers short."
    )

    security = SecurityManager(LocalWorkspace(), authorizers=[HelpDeskPolicy()])
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry, security_manager=security),
        compactor=WindowCompactor(30),
        max_steps=8,
        perception=drop_mention,
        lifecycle_hooks=LifecycleHooks(
            pre_model=route_passwords, post_tool=audit_label
        ),
    )


async def main() -> None:
    print(f"Loading local model {MODEL_NAME!r}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    agent = build_agent(llm)
    agent.events.subscribe(LifecycleHookEvent, on_hook)
    agent.events.subscribe(AuthorizationEvent, on_authorization)
    agent.events.subscribe(LoopGuardTrippedEvent, on_loop_guard)

    runs = (
        (
            "Allowed tool: the authorizer caps the input, the hook labels the result",
            "@helpdesk Show me the 6 most recent tickets.",
            [],
        ),
        (
            "Denied tool: the authorizer refuses the call before it runs",
            "@helpdesk What is the weather in Denver right now?",
            [],
        ),
        (
            "Vetoed step: the pre-model hook answers, and the model is not called",
            "@helpdesk Please reset my password.",
            [],
        ),
        (
            "A run's own authorizer: one calculator call a day",
            "@helpdesk What is 12 * 7, and what is 12 * 8?",
            [DailyQuota(calls_per_tool=1)],
        ),
    )
    for title, question, run_authorizers in runs:
        print(f"\n=== {title} ===")
        print(f"You: {question}")
        # The questions are independent, so each starts from a clean
        # history.
        await agent.session_log.reset()
        answer = await agent.arun(question, authorizers=run_authorizers)
        messages = agent.transcript.messages
        print(f"  User turn as stored: {messages[0].text}")
        print("  Observations this turn, as the transcript holds them:")
        for message in messages:
            if message.provenance is Provenance.OBSERVATION:
                print(f"    {message.text}")
        print(f"Agent: {answer}")
    print("\nLifecycle hooks demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
