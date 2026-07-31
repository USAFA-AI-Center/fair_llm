# tutorials/03_your_first_agent.py
"""Tutorial 03 - Your First Agent.

Tutorials 01 and 02 ended at the same wall: a language model only
produces text. This tutorial breaks through it. You will assemble
fairlib's SimpleAgent from its five components, watch the ReAct loop
reason, act, and observe in the agent's own words, and settle tutorial
01's arithmetic disaster by giving the model what it actually needed:
not more confidence, a calculator.

Requirements: a local HuggingFace model (torch plus transformers; a
GPU is recommended). Set FAIR_LLM_DEMO_MODEL to override the default.

Run as a script:              python tutorials/03_your_first_agent.py
Or step through the notebook: tutorials/03_your_first_agent.ipynb
"""

# %% [markdown]
# # Tutorial 03 - Your First Agent
#
# **The situation:** in tutorial 01 the model claimed `48193 * 90271`
# was a number it invented. You could fix that by hand: prompt the
# model to *ask* for a calculation, parse its reply, run the math in
# Python, paste the result back, ask again... and you would have
# reinvented, badly, the loop this framework exists to run well.
#
# That loop has a name - **ReAct**: the model **Re**asons about what to
# do, **Act**s by requesting a tool, observes the result, and repeats
# until it can answer. Your job is not to write that loop. Your job is
# to assemble the components and let fairlib run it.
#
# **You will learn:**
#
# - the five-part anatomy of an agent: model, planner, tools, executor, memory
# - `SimpleAgent` and `await agent.arun(...)`
# - reading the agent's mind: Thought -> Action -> Observation in memory
# - conversation continuity across `arun` calls
# - the guardrails you get for free: `max_steps`, typed input errors

# %%
import asyncio
import os
import sys

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
sys.path.insert(0, os.path.dirname(HERE))

from fairlib import (
    Example,
    HuggingFaceAdapter,
    InvalidAgentInputError,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

print(f"Loading {MODEL_NAME}...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=512)

# %% [markdown]
# ## 1. The anatomy of an agent
#
# Five components, each swappable, each with one responsibility:
#
# | Part | Class here | Job |
# |---|---|---|
# | Brain | `HuggingFaceAdapter` | produces text (tutorial 01) |
# | Mind | `SimpleReActPlanner` | turns history into the next decision |
# | Toolbelt | `ToolRegistry` | holds the tools the agent may use |
# | Hands | `ToolExecutor` | actually runs the tool the mind chose |
# | Memory | `WorkingMemory` | carries the conversation and observations |
#
# The planner deserves a sentence: it wraps the model with the ReAct
# format rules and a **tool catalog generated from each tool's typed
# schema** (the same schema-to-prompt bridge you built by hand in
# tutorial 02 - the framework does it for every registered tool), and
# it parses the model's reply into a typed decision: either a tool call
# or a final answer.

# %%
tools = ToolRegistry()
tools.register_tool(SafeCalculatorTool())

planner = SimpleReActPlanner(llm, tools)
planner.prompt_builder.role_definition = RoleDefinition(
    "You are a precise operations assistant. Use your tools for any "
    "arithmetic instead of computing in your head, and follow the "
    "strict formatting rules that follow."
)

# Tutorial 02's Example machinery, reapplied: one worked turn showing
# the exact tool-call syntax. Small local models follow a format far
# more reliably after seeing it done once - note tool_input carries the
# BARE expression, not a field name.
planner.prompt_builder.examples.append(
    Example(
        "User: What is 12 * 31?\n"
        "Thought: Arithmetic goes to the calculator. The input is the "
        "bare expression only.\n"
        "Action:\n"
        "tool_name: safe_calculator\n"
        "tool_input: 12 * 31"
    )
)

agent = SimpleAgent(
    llm=llm,
    planner=planner,
    tool_executor=ToolExecutor(tools),
    memory=WorkingMemory(),
    max_steps=6,
)

# %% [markdown]
# The planner's system prompt is assembled, not hand-written - role
# from you, format rules from the planner, tool catalog from the
# schemas. Here is what the model will actually see (trimmed):

# %%
print(planner.render_system_prompt()[:1200], "...")

# %% [markdown]
# ## 2. The redemption run
#
# Same multiplication the raw model flubbed in tutorial 01. This time
# the model does not have to know the answer - it has to know to *ask
# the calculator*. That is a much easier problem, and exactly the kind
# a small local model handles reliably.

# %%
a, b = 48193, 90271

async def redemption() -> None:
    answer = await agent.arun(f"What is {a} * {b}?")
    print("AGENT SAYS: ", answer)
    print("PYTHON SAYS:", a * b)

asyncio.run(redemption())

# %% [markdown]
# ## 3. Read the agent's mind
#
# The whole exchange is in memory - including the parts you did not
# see: the planner's committed turns record what the model *thought*,
# which tool it *called*, and what it *observed* back. This is the
# ReAct loop, in the agent's own words.

# %%
for msg in agent.memory.get_history():
    text = msg.content if isinstance(msg.content, str) else str(msg.content)
    print(f"--- {msg.role} " + "-" * (60 - len(msg.role)))
    print(text[:400])

# %% [markdown]
# ## 4. Memory makes it a conversation
#
# `arun` again on the same agent and the new request lands on top of
# the existing history - "that result" means something because the
# memory carried it. (In tutorial 01 you replayed history by hand;
# this is that, automated.)

# %%
async def follow_up() -> None:
    answer = await agent.arun("Divide that result by 7 and round to two decimals.")
    print("AGENT SAYS: ", answer)
    print("PYTHON SAYS:", round(a * b / 7, 2))

asyncio.run(follow_up())

# %% [markdown]
# ## 5. The guardrails you already have
#
# Two you should know about on day one:
#
# - `max_steps` (we set 6): a model that cannot decide gets that many
#   loop iterations, then the run ends with a typed `MaxStepsExceeded`
#   instead of spinning your GPU forever.
# - Input validation: empty input is rejected with a typed error, not
#   passed to the model as a confusing blank turn.

# %%
async def blank_input() -> None:
    try:
        await agent.arun("   ")
    except InvalidAgentInputError as exc:
        print(f"typed rejection, as designed: {type(exc).__name__}: {exc}")

asyncio.run(blank_input())

# %% [markdown]
# ## 6. Debrief
#
# - An agent is **five swappable parts around one loop**. You configured
#   components; fairlib ran the loop, the prompt assembly, the parsing,
#   the tool dispatch, and the bookkeeping.
# - The model's job shrank from *know the answer* to *choose the right
#   tool* - that shrinkage is the single biggest reliability win in
#   agentic design.
# - Every tutorial from here upgrades one part of this anatomy: better
#   tools (04), better memory (05), visibility into the loop (06),
#   armor around it (07, 10), and more hands and minds (08, 09).
#
# **Capstone connection.** Open `_template/main.py` in the
# `2026-fall-capstone-templates` repo: its `build_agent()` is this
# tutorial's wiring, line for line. Every capstone - Neural Shields'
# threat responder, the avatar tutor, the telescope duty officer -
# starts as exactly this five-part assembly with different parts
# plugged in.
#
# **Next:** [Tutorial 04 - Tools Are Power](04_tools_are_power.py):
# write your own typed tools - your capstone's primary way of teaching
# the agent to touch *your* problem.
