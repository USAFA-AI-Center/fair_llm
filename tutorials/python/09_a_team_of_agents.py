# tutorials/09_a_team_of_agents.py
"""Tutorial 09 - A Team of Agents.

Everything so far has been one agent. Some missions decompose better:
a few specialists, each with a narrow toolset and a focused persona,
beat one generalist juggling twenty tools. fairlib's composition trick
is that a worker agent is just a tool - wrap any agent in
WorkerAgentTool and a manager agent delegates to it with the exact
planner machinery, events, and scheduling you already know from
tutorial 08. No new orchestration layer to learn, because there is
none.

The scenario is a multi-domain ops cell: a manager coordinates a
records specialist (file search tools over an intel-memo archive) and
a quantitative analyst (a calculator), splitting a mission neither
specialist could finish alone and synthesizing their answers into one
report.

Requirements: a local HuggingFace model (torch plus transformers; a
GPU is recommended). The first run downloads the weights. Set
FAIR_LLM_DEMO_MODEL to override the default model.

Run as a script:              python tutorials/09_a_team_of_agents.py
Or step through the notebook: tutorials/09_a_team_of_agents.ipynb
"""

# %% [markdown]
# Tutorial 09 - A Team of Agents.
#
# Your mission has two halves that want different skills. Finding facts
# in an archive rewards careful searching and verbatim reporting;
# computing statistics rewards discipline about arithmetic. You could
# hand one agent the file tools, the calculator, and a long prompt
# explaining when to use which, or you could build two small specialists
# that are each easy to trust, and a manager that splits the work
# between them.
#
# fairlib's answer to multi-agent orchestration is deliberately boring:
# a worker agent is just a tool. That one idea is this whole tutorial.
#
# By the end you will know when a team beats a generalist and when it
# does not; that specialists are just tutorial-03 agents with a persona,
# a RoleDefinition, and a narrow toolset; how WorkerAgentTool wraps any
# agent as a typed tool with a subtask input contract; how
# build_worker_manager wires a manager as a plain SimpleAgent over
# worker tools in one call; and how to watch delegations live on the
# shared event bus.
#
# This rung leans directly on tutorial 08: delegation rides the same
# multi-action batch dispatch, so READ_ONLY workers fan out concurrently
# and everything is observable.

# %%
import asyncio
import os
import sys

try:
    # A script lives at tutorials/python/NN.py, so its parent's parent is
    # the tutorials directory.
    TUTORIALS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    # A notebook has no __file__; resolve tutorials/ from the working
    # directory, whether that is the notebooks folder, tutorials/ itself,
    # or the repo root.
    _cwd = os.getcwd()
    if os.path.basename(_cwd) == "notebooks":
        TUTORIALS_DIR = os.path.dirname(_cwd)
    elif os.path.isdir(os.path.join(_cwd, "tutorials")):
        TUTORIALS_DIR = os.path.join(_cwd, "tutorials")
    else:
        TUTORIALS_DIR = _cwd
# Add the repo root above tutorials/ so 'import fairlib' works from a
# checkout. TUTORIALS_DIR also anchors the shared _scratch folder the
# same way whether this runs as a script or a notebook.
sys.path.insert(0, os.path.dirname(TUTORIALS_DIR))

# %%
from fairlib import (
    AgentEventBus,
    Example,
    GrepTool,
    HuggingFaceAdapter,
    ListDirTool,
    PromptBuilder,
    ReadFileTool,
    RoleDefinition,
    SafeCalculatorTool,
    SideEffect,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
)
from fairlib.core.events import AgentStepEvent, ToolCallPostEvent, ToolCallPreEvent

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# %% [markdown]
# Step 1: why teams, and when not.
#
# A specialist works from a short, focused prompt: one role, a handful
# of tools, no distractions. That narrowness is the reliability win. The
# model choosing among 3 tools with a persona that matches them makes
# fewer bad calls than the same model choosing among 20, and each worker
# plans in its own clean context instead of one context carrying every
# subproblem's clutter. The manager, in turn, only reasons about who
# should do what - it never sees the file paths or the arithmetic.
#
# Be honest about the cost, though: every delegation is a full agent
# run, with its own model calls, its own steps, its own failure modes.
# If one agent with three tools can do the mission, build that - a
# single agent is simpler, cheaper, and easier to debug. Reach for a
# team when subproblems genuinely want different toolsets, different
# personas, or isolated contexts. Your capstone is a mission, not a
# showcase.
#
# One model load serves the whole cell - the manager and both workers
# share the same underlying llm instance.

# %%
print(f"Loading {MODEL_NAME} (first run downloads the weights)...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=512)

# %% [markdown]
# Step 2: build the specialists, which you already know how to do.
#
# Each worker is literally the tutorial-03 pattern: a SimpleReActPlanner,
# its own small ToolRegistry, a ToolExecutor, and a WorkingMemory,
# wrapped in a SimpleAgent. Two additions make it a good team member.
# The first is a persona: a PromptBuilder whose RoleDefinition states
# the worker's role and standards, passed to its planner - tutorial 02's
# machinery, pointed at a specialist. The second is stateless=True: a
# worker clears its memory before every run, so each delegation is
# planned fresh instead of against the accumulated history of earlier
# delegations.
#
# First, the records specialist needs something to search. We write a
# small intel-memo archive to a scratch corpus. The corpus is staged,
# but the agents that will search, read, and reason over it are real
# models.

# %%
OPS_DIR = os.path.join(TUTORIALS_DIR, "_scratch", "09_ops_cell")
os.makedirs(OPS_DIR, exist_ok=True)

_MEMOS = {
    "memo_early_week.txt": (
        "INTEL MEMO - checkpoint KILO, early week summary\n"
        "Monday night: 12 vehicles crossed the checkpoint between 2100 and 0500.\n"
        "Tuesday night: 9 vehicles crossed the checkpoint; routine agricultural "
        "traffic.\n"
    ),
    "memo_midweek.txt": (
        "INTEL MEMO - checkpoint KILO, midweek summary\n"
        "Wednesday night: 11 vehicles crossed the checkpoint; no anomalies.\n"
        "Thursday night: 48 vehicles crossed the checkpoint in convoy groups, "
        "headlights off, uniform spacing.\n"
    ),
    "memo_end_of_week.txt": (
        "INTEL MEMO - checkpoint KILO, end of week\n"
        "Friday night: 10 vehicles crossed the checkpoint; routine traffic "
        "resumed.\n"
    ),
}
for filename, text in _MEMOS.items():
    with open(os.path.join(OPS_DIR, filename), "w", encoding="utf-8") as memo:
        memo.write(text)
print(f"Wrote {len(_MEMOS)} memos to {OPS_DIR}")

# %%
def build_specialist(role_text: str, tools: list, example: Example) -> SimpleAgent:
    """The tutorial-03 wiring around the shared model, plus a persona
    and one worked turn keeping the tool-call syntax exact."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    prompts = PromptBuilder()
    prompts.role_definition = RoleDefinition(role_text)
    prompts.examples.append(example)
    planner = SimpleReActPlanner(llm, registry, prompts)
    return SimpleAgent(
        llm, planner, ToolExecutor(registry), WorkingMemory(), stateless=True
    )


records = build_specialist(
    "You are the records specialist of an operations cell. The intel memo "
    "archive is your file root. Use grep to locate relevant lines across the "
    "archive and read_file to open a memo. Keep grep patterns to one simple "
    "keyword. If a search returns no matches, never conclude the information "
    "is absent: the archive is small, so list the memos and read them "
    "directly before answering. Report facts exactly as recorded - never "
    "estimate or invent numbers. Give your final answer as ONE single "
    "line; when reporting several facts, separate them with semicolons "
    "on that line.",
    [ReadFileTool(OPS_DIR), ListDirTool(OPS_DIR), GrepTool(OPS_DIR)],
    Example(
        "User: Which memos mention the checkpoint?\n"
        "Thought: Search the archive; a multi-field tool takes a JSON "
        "object with the schema's fields.\n"
        "Action:\n"
        "tool_name: grep\n"
        'tool_input: {"pattern": "checkpoint"}\n'
        "(after the observation arrives)\n"
        "Thought: The matches name the memos; answer in plain text.\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: The checkpoint is mentioned in memo_north.txt."
    ),
)

analyst = build_specialist(
    "You are a careful quantitative analyst. Use the calculator for every "
    "computation - never do arithmetic in your head - and state the numeric "
    "results plainly in your final answer. If a request does not include "
    "the actual numbers to compute on, do not invent any: answer that you "
    "need the numbers.",
    [SafeCalculatorTool()],
    Example(
        "User: What is 12 * 31?\n"
        "Thought: Arithmetic goes to the calculator. The input is the "
        "bare expression only.\n"
        "Action:\n"
        "tool_name: safe_calculator\n"
        "tool_input: 12 * 31"
    ),
)

# %% [markdown]
# Step 3: a worker is a tool.
#
# Here is the composition trick. WorkerAgentTool adapts any agent into
# an ordinary typed tool: its input schema is WorkerSubtaskInput, whose
# one required field, subtask, carries the complete, self-contained task
# for the worker; its output is the worker's final answer; and its
# description is what the manager's model reads in the rendered tool
# catalog to decide who gets which job.
#
# That means the manager plans delegations exactly like tool calls -
# same planner machinery, same typed validation, same events, same batch
# scheduling. There is nothing new to learn, and that is the point:
# fairlib has one dispatch path, and delegation rides it.
#
# The side_effect declaration from tutorial 08 applies unchanged. The
# conservative default for a worker is EXTERNAL, since it reaches
# outward through its own model calls, which makes every delegation a
# sequential barrier. Declaring a worker READ_ONLY is your assertion
# that it mutates nothing - both of ours only read files or compute -
# and it is what lets independent delegations in one turn fan out
# concurrently. Two guardrails come free: delegations to the same worker
# instance serialize on a per-worker lock, since an agent's memory is
# not reentrant, and a delegation chain that reaches the same worker
# tool again, a manager wired as its own worker, fails with a typed
# ToolInvocationError instead of recursing forever.

# %%
worker_tools = [
    WorkerAgentTool(
        records,
        name="records",
        description=(
            "Delegate an archive-lookup subtask, phrased as a complete "
            "question, to the records specialist, who can search and read "
            "the cell's intel memos."
        ),
        side_effect=SideEffect.READ_ONLY,
    ),
    WorkerAgentTool(
        analyst,
        name="analyst",
        description=(
            "Delegate a math subtask, phrased as a complete question with "
            "all needed numbers included, to the quantitative analyst, who "
            "computes with a safe calculator."
        ),
        side_effect=SideEffect.READ_ONLY,
    ),
]

for tool in worker_tools:
    fields = ", ".join(tool.input_schema.model_fields)
    print(f"{tool.name}: side_effect={tool.side_effect.value}, input fields: {fields}")

# %% [markdown]
# Step 4: assemble the cell.
#
# build_worker_manager is pure wiring, and by now you can name every
# part it wires: a MultiActionReActPlanner from tutorial 08 over a fresh
# registry holding the worker tools, a ToolExecutor, a WorkingMemory,
# and one shared event bus, returned as a plain SimpleAgent. The manager
# is not a special orchestrator class; it is the same agent loop you
# have run since tutorial 03, whose tools happen to contain agents. It
# is itself a BaseAgent, so a bigger mission could wrap it in a
# WorkerAgentTool - composition all the way up.
#
# Because delegations are tool calls, tutorial 06's events are our
# window: ToolCallPreEvent fires as each delegation starts and
# ToolCallPostEvent as it returns, on the shared bus, with AgentStepEvent
# marking the manager's own turns.

# %%
bus = AgentEventBus()


def subtask_of(tool_input: object) -> str:
    """Render the delegation's subtask however the planner phrased it."""
    if isinstance(tool_input, dict) and "subtask" in tool_input:
        return str(tool_input["subtask"])
    return str(tool_input)


def on_step(event: AgentStepEvent) -> None:
    print(f"\n[manager] step {event.step + 1} of {event.max_steps}")


def on_delegate(event: ToolCallPreEvent) -> None:
    print(f"  [delegate] {event.tool_name}: {subtask_of(event.tool_input)[:140]}")


def on_return(event: ToolCallPostEvent) -> None:
    print(
        f"  [returned] {event.tool_name} (ok={event.succeeded}): "
        f"{event.observation[:140]}"
    )


bus.subscribe(AgentStepEvent, on_step)
bus.subscribe(ToolCallPreEvent, on_delegate)
bus.subscribe(ToolCallPostEvent, on_return)

manager_prompts = PromptBuilder()
manager_prompts.role_definition = RoleDefinition(
    "You are the duty officer of a multi-domain operations cell. Break the "
    "mission into subtasks and delegate each one to the right specialist as "
    "a complete, self-contained question. Never delegate a computation "
    "before you hold its inputs: when a subtask needs an earlier subtask's "
    "result, wait for that observation and write the actual values into the "
    "next delegation. Batch several delegations in one turn only when they "
    "are fully independent. Synthesize the answers into one final report."
)

# The worked-example discipline from tutorials 03 and 04, applied to
# the manager's JSON turn format - and to DEPENDENCY ORDER: the analyst
# is delegated only after the records observation supplies real
# numbers, and final_answer always stands alone in its own turn.
manager_prompts.examples.append(
    Example(
        'Turn 1: {"thought": "The counts must come from records before '
        'any math; delegate that alone and wait.", "actions": '
        '[{"tool_name": "records", "tool_input": "List the nightly '
        'supply-run counts recorded in the memos."}]}\n'
        "Turn 2, after the observation reports counts 12, 9, and 11: "
        '{"thought": "Now the analyst gets the real numbers.", '
        '"actions": [{"tool_name": "analyst", "tool_input": "Compute '
        'the average of 12, 9, and 11."}]}\n'
        "Turn 3, after the observation reports 10.67: "
        '{"thought": "I have everything; report.", "actions": '
        '[{"tool_name": "final_answer", "tool_input": "Nightly supply '
        'runs averaged 10.7."}]}'
    )
)

manager = build_worker_manager(
    llm, worker_tools, prompt_builder=manager_prompts, events=bus
)

# %% [markdown]
# Step 5: the mission, live.
#
# One mission forces both specialists: the nightly counts live in the
# memo archive, which is the records specialist's job, and the average
# and the flagging threshold are arithmetic, which is the analyst's.
# Note this mission is staged - the analyst cannot compute until records
# reports the counts - so expect the manager to delegate in sequence
# across its turns. That is the dispatcher doing its job, not a
# limitation: when a manager sees genuinely independent subtasks, it can
# delegate several in one turn and the READ_ONLY declarations let them
# run concurrently, exactly as tutorial 08's telemetry checks did.
#
# As ever with a live model, runs vary: a manager may phrase subtasks
# oddly, retry a delegation, or take an extra turn. Watch the delegation
# prints to see how it actually decomposed the mission.

# %%
async def run_mission() -> None:
    mission = (
        "From the intel memos, find how many vehicles crossed the checkpoint "
        "on each night this week (Monday through Friday). Then have the "
        "analyst compute the nightly average of those counts. Finally, in "
        "your own report, state each night's count, the average, and call "
        "out any night whose count is more than twice the average."
    )
    print(f"Mission: {mission}")
    answer = await manager.arun(mission)
    print("\n=== DUTY OFFICER'S REPORT ===")
    print(answer)

asyncio.run(run_mission())

# %% [markdown]
# Debrief: what this means for your capstone.
#
# One mental model holds all the way up. Delegation is tool calling: a
# worker is a typed tool with a subtask contract, and the manager is a
# plain SimpleAgent, so every mechanism you learned for tools - schemas,
# events, scheduling, typed failures - applies to teams unchanged,
# because there is no second dispatch path to learn. READ_ONLY workers
# fan out: independent delegations in one turn run concurrently, by the
# same side-effect scheduling as any other batch. And the sharp edges
# are handled: same-worker delegations serialize on a per-worker lock, a
# delegation cycle raises a typed ToolInvocationError, and a failed
# worker becomes a failure observation the manager can adapt to, never a
# crashed mission.
#
# Capstone connection. For Multi-domain-AI-PoC, this is the natural home
# for fairlib's multi-agent orchestration: one manager per
# domain-spanning mission, one specialist per domain. For
# 01-neural-shields, a detection specialist with telemetry tools plus a
# response specialist with containment tools mirrors this tutorial's
# split exactly. More broadly, any capstone where subproblems want
# different toolsets is a worker boundary waiting to be drawn, and the
# committee-of-agents demos in the demos directory show the same pattern
# grading essays and code with a panel of judge workers.
#
# Next: tutorial 10, 10_trust_nothing.py. Your agents now read files and
# act on the world, which makes them targets. It covers prompt
# injection, security managers, and screening every action before it
# runs.
