# tutorials/04_tools_are_power.py
"""Tutorial 04 - Tools Are Power.

In tutorial 03 you handed your first agent a calculator that fairlib
shipped for you. This tutorial makes you the toolsmith. Writing your
own tools is the single most important extension skill for your
capstone: whatever your mission needs an agent to do - read telemetry,
scan source code, query a catalog, fire an effector - you deliver it
as a tool, and the framework does the rest.

You will write a custom tool with a typed input schema, watch the
framework generate the model-facing documentation from that schema,
run a live agent against it, look tools up programmatically, grant a
second agent a least-privilege group of the standard file tools, and
see what happens when a tool call fails validation.

Requirements: a local HuggingFace model (torch plus transformers; a
GPU is recommended). The first run downloads the weights. Set
FAIR_LLM_DEMO_MODEL to override the default model.

Run as a script:              python tutorials/04_tools_are_power.py
Or step through the notebook: tutorials/04_tools_are_power.ipynb
"""

# %% [markdown]
# # Tutorial 04 - Tools Are Power
#
# **The situation:** you are building an *Airfield Ops Assistant* - an
# agent that answers a duty officer's questions about a small airfield.
# Some questions need math the model cannot be trusted to do (tutorial
# 01, limit 2). Some need facts that live in files the model has never
# seen. Both are solved the same way: give the agent a **tool**.
#
# A tool is the framework's effector - the unit that lets an agent act
# on the world instead of guessing about it. Your capstone will live or
# die by the tools you write, so this tutorial covers the full craft:
#
# - the anatomy of a custom `AbstractTool` (typed input, typed output,
#   declared side effect)
# - the tool catalog the model reads is **generated from your schema**,
#   never hand-written
# - typed registry lookups (`get`, `get_by_name`) for your own app code
# - the standard file tools and the **least-privilege group** pattern
# - typed failure: what a bad tool call looks like when the contract
#   catches it
#
# The one-sentence version: **declare the contract once, in Pydantic,
# and the framework enforces it everywhere.**

# %%
import os
import sys

# Make fairlib importable when running from a repo checkout. If you
# pip-installed fairlib, this is harmless.
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
sys.path.insert(0, os.path.dirname(HERE))

import asyncio
import math

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    Example,
    GrepTool,
    HuggingFaceAdapter,
    ListDirTool,
    ReadFileTool,
    RoleDefinition,
    SideEffect,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolInputValidationError,
    ToolNotFoundError,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.interfaces.tools import TextResult, ToolOutput

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# %% [markdown]
# ## 1. Load the model
#
# One model, loaded once, powers every agent in this tutorial. As
# always, nothing below binds to the provider - swap the adapter and
# everything else stands.

# %%
print(f"Loading {MODEL_NAME} (first run downloads the weights)...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=512)

# %% [markdown]
# ## 2. Anatomy of a tool
#
# A pilot asking "what's my crosswind?" needs trigonometry, and a
# language model predicts text - it does not compute (tutorial 01,
# limit 2). So we build the computation as a tool. Every fairlib tool
# declares four things:
#
# 1. **`input_schema`** - a Pydantic model. This is the contract: field
#    names, types, and constraints. The framework validates every call
#    the model makes against it *before* your code runs.
# 2. **`output_schema`** - the typed result. `TextResult` is the shared
#    schema for tools whose result is plain text.
# 3. **`side_effect`** - a declaration of what the tool does to the
#    world. `READ_ONLY` tools are safe to run in parallel and cache;
#    `MUTATING` and `EXTERNAL` tools are dispatched sequentially.
# 4. **`async def acall(...)`** - the logic. It receives an *already
#    validated* instance of your input schema and returns an instance
#    of your output schema. No string parsing, no string returns.
#
# Note what the tool body is: pure, deterministic math. Given the same
# input it returns the same answer every time - exactly the property
# the model lacks and the reason the tool exists.


# %%
class WindComponentInput(BaseModel):
    """Runway heading and wind, for a headwind/crosswind breakdown."""

    runway_heading_deg: int = Field(
        ge=0, le=360, description="Runway magnetic heading in degrees, e.g. 350 for runway 35."
    )
    wind_dir_deg: int = Field(
        ge=0, le=360, description="Direction the wind is blowing FROM, in degrees."
    )
    wind_speed_kt: float = Field(ge=0, description="Wind speed in knots.")


class RunwayWindComponentTool(AbstractTool):
    """Resolve a reported wind into components along and across a runway."""

    name = "runway_wind_components"
    description = (
        "Compute the headwind and crosswind components for a runway heading "
        "and a reported wind. Use this for any wind-component question; do "
        "not estimate the trigonometry yourself."
    )
    input_schema = WindComponentInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: WindComponentInput) -> ToolOutput:
        angle = math.radians(tool_input.wind_dir_deg - tool_input.runway_heading_deg)
        headwind = tool_input.wind_speed_kt * math.cos(angle)
        crosswind = tool_input.wind_speed_kt * math.sin(angle)
        along = "headwind" if headwind >= 0 else "tailwind"
        across = "from the right" if crosswind >= 0 else "from the left"
        return TextResult(
            result=(
                f"Runway heading {tool_input.runway_heading_deg:03d}: "
                f"{abs(headwind):.1f} kt {along}, "
                f"{abs(crosswind):.1f} kt crosswind {across}."
            )
        )


# %% [markdown]
# Before any agent touches it, call the tool directly - it is just an
# async method with a typed argument. Runway 35 (heading 350), wind 020
# at 18 knots: the 30-degree offset should give about 15.6 knots of
# headwind and 9.0 knots of crosswind.


# %%
async def try_tool_directly():
    wind_tool = RunwayWindComponentTool()
    output = await wind_tool.acall(
        WindComponentInput(runway_heading_deg=350, wind_dir_deg=20, wind_speed_kt=18)
    )
    print(output.render())


asyncio.run(try_tool_directly())

# %% [markdown]
# ## 3. The catalog is generated, not written
#
# How does the model learn that this tool exists and what fields it
# takes? You never write that prompt text. The planner renders a **tool
# catalog** directly from each registered tool's schema - every field
# name, type, requiredness, and `Field(description=...)` you declared
# above.
#
# This matters more than it looks: a hand-written tool description and
# the real schema *will* drift apart as your capstone evolves, and a
# drifted description means the model calls tools that no longer exist
# or passes fields that were renamed. Generated from one source, they
# **cannot** disagree.
#
# `render_system_prompt()` shows the complete system prompt the planner
# will send: the role you set, the mandatory response-format rules the
# parser depends on, and the schema-derived catalog. Find your field
# descriptions in it - you wrote them once, in the Pydantic model.

# %%
registry = ToolRegistry()
registry.register_tool(RunwayWindComponentTool())

planner = SimpleReActPlanner(llm, registry)
planner.prompt_builder.role_definition = RoleDefinition(
    "You are an airfield operations assistant. Answer the duty officer's "
    "questions precisely, use your tools for any computation or lookup, "
    "and keep final answers to a sentence or two."
)

# Tutorial 03's lesson, now with a MULTI-FIELD tool: the worked example
# shows the model that tool_input for a schema'd tool is a JSON object
# with the schema's field names - and that final_answer input is plain
# text, never JSON. Small local models copy what they are shown.
planner.prompt_builder.examples.append(
    Example(
        "User: Wind check for runway 08, wind 120 at 10 knots.\n"
        "Thought: A wind-component question goes to the tool. Its input "
        "is a JSON object using the schema's field names.\n"
        "Action:\n"
        "tool_name: runway_wind_components\n"
        'tool_input: {"runway_heading_deg": 80, "wind_dir_deg": 120, '
        '"wind_speed_kt": 10.0}\n'
        "(after the observation arrives)\n"
        "Thought: I have the components; time to answer in plain words.\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: Runway 08 has a 7.7 knot headwind and a 6.4 knot "
        "crosswind from the left."
    )
)

print(planner.render_system_prompt())

# %% [markdown]
# ## 4. The agent uses your tool
#
# Same wiring as tutorial 03: planner, executor, memory, agent. The
# only new part is that the tool in the registry is yours. Watch the
# agent route the wind question through `runway_wind_components`
# instead of guessing at the trigonometry.

# %%
agent = SimpleAgent(
    llm=llm,
    planner=planner,
    tool_executor=ToolExecutor(registry),
    memory=WorkingMemory(),
    max_steps=6,
)


async def ask_wind_question():
    answer = await agent.arun(
        "We are landing on runway 35, heading 350. Tower reports wind 020 "
        "at 18 knots. What are the headwind and crosswind components?"
    )
    print("\nAGENT:", answer)


asyncio.run(ask_wind_question())

# %% [markdown]
# ## 5. Typed lookups for your own code
#
# The model dispatches tools by name, but *your* application code
# around the agent often needs a tool handle too - to pre-warm a cache,
# to call it directly in a test, to wire it somewhere else. The
# registry gives you typed lookups so that access is checkable:
#
# - `registry.get(SomeToolClass)` - resolve by class; the result is
#   typed as that class, so a rename or a missing registration surfaces
#   immediately instead of as a runtime miss deep in a run.
# - `registry.get_by_name("...")` - the same name-keyed lookup the
#   planner uses.
# - Both raise a typed `ToolNotFoundError` when nothing matches - a
#   failure you can catch by type, never a silent `None`.

# %%
by_type = registry.get(RunwayWindComponentTool)
print(f"get(RunwayWindComponentTool) -> {by_type.name} ({type(by_type).__name__})")

by_name = registry.get_by_name("runway_wind_components")
print(f"get_by_name(...) -> the same instance: {by_name is by_type}")

try:
    registry.get_by_name("fuel_planner")
except ToolNotFoundError as exc:
    print(f"Typed miss -> {type(exc).__name__}: {exc}")

# %% [markdown]
# ## 6. Standard file tools and least privilege
#
# Not every tool is one you write. fairlib ships a standard file-tool
# library - `ReadFileTool`, `ListDirTool`, `GrepTool`, `GlobTool` - and
# each instance is **rooted**: it is confined at construction to one
# directory and rejects any path that escapes it, symlinks included.
# The agent gets exactly the slice of the filesystem you granted and
# nothing else.
#
# First, some airfield records for the tools to be rooted at. In your
# capstone this directory is your telemetry drop, your scan target,
# your document store - here it is three small ops files.

# %%
AIRFIELD_DIR = os.path.join(HERE, "_scratch", "04_airfield")
os.makedirs(AIRFIELD_DIR, exist_ok=True)

airfield_files = {
    "runway_status.txt": (
        "RWY 17/35: OPEN. Surface dry, braking action good.\n"
        "RWY 08/26: CLOSED. Pavement repair in progress, estimated "
        "reopening Friday.\n"
    ),
    "notams.txt": (
        "NOTAM A0412: RWY 08/26 closed for pavement repair effective "
        "immediately.\n"
        "NOTAM A0415: Bird activity reported north of the field at dusk.\n"
        "NOTAM A0417: Fuel pit 2 out of service; use pit 1.\n"
    ),
    "fuel_log.txt": (
        "0800 Truck 1 dispensed 450 gal JP-8.\n"
        "1130 Truck 2 dispensed 300 gal JP-8.\n"
        "1400 Fuel pit 2 flagged out of service.\n"
    ),
}
for filename, content in airfield_files.items():
    with open(os.path.join(AIRFIELD_DIR, filename), "w") as handle:
        handle.write(content)
print(f"Wrote {len(airfield_files)} airfield records to {AIRFIELD_DIR}")

# %% [markdown]
# Now the pattern your capstone should copy: **tool groups**. A group
# is a named set of tools inside one registry, and `get_group` returns
# a registry *view* holding only that group - which you hand straight
# to an agent as its entire toolset.
#
# This is least privilege as one line of wiring. The records-clerk
# agent below gets the read-only file tools and nothing else: no wind
# tool, and - because we registered no write tools at all - no way to
# modify the records it reads.

# %%
registry.register_group(
    "readonly_ops",
    [
        ReadFileTool(AIRFIELD_DIR),
        ListDirTool(AIRFIELD_DIR),
        GrepTool(AIRFIELD_DIR),
    ],
)

ops_registry = registry.get_group("readonly_ops")
print("Full registry:", sorted(registry.get_all_tools()))
print("Clerk's view: ", sorted(ops_registry.get_all_tools()))

clerk_planner = SimpleReActPlanner(llm, ops_registry)
clerk_planner.prompt_builder.role_definition = RoleDefinition(
    "You are an airfield records clerk. Answer questions strictly from "
    "the airfield record files: search them with grep, read the matching "
    "files, and cite what the records say. Never answer from memory."
)

# Same discipline for the clerk: one worked grep turn. Keep patterns
# simple and lowercase-friendly; grep's path field may be omitted to
# search the whole root.
clerk_planner.prompt_builder.examples.append(
    Example(
        "User: Which records mention fuel?\n"
        "Thought: Search every record for the keyword with a simple "
        "pattern; tool_input is a JSON object with the schema's fields.\n"
        "Action:\n"
        "tool_name: grep\n"
        'tool_input: {"pattern": "fuel"}\n'
        "(after the observation arrives)\n"
        "Thought: The matches name the files; I can answer in plain "
        "text, citing them.\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: Fuel is mentioned in fuel_log.txt and notams.txt."
    )
)

records_clerk = SimpleAgent(
    llm=llm,
    planner=clerk_planner,
    tool_executor=ToolExecutor(ops_registry),
    memory=WorkingMemory(),
    max_steps=6,
)


async def ask_records_question():
    answer = await records_clerk.arun(
        "Are any runways closed right now, and if so, why?"
    )
    print("\nRECORDS CLERK:", answer)


asyncio.run(ask_records_question())

# %% [markdown]
# ## 7. When a tool call fails: typed rejection
#
# What if the model calls your tool with garbage - a word where a
# number belongs, a heading of 999? The executor validates every call
# against your `input_schema` **before** the tool runs, and a mismatch
# is a typed `ToolInputValidationError`, not a stack trace from inside
# your math.
#
# The error carries a `schema_hint` - a rendered description of the
# expected fields. Inside the agent loop this hint is echoed back to
# the model as the observation, so the model sees exactly what shape
# was expected and self-corrects on its next step. You saw the
# contract; here is the contract enforcing itself.


# %%
async def show_typed_rejection():
    executor = ToolExecutor(registry)
    bad_call = {"runway_heading_deg": 350, "wind_dir_deg": 20, "wind_speed_kt": "gusty"}
    print(f"Calling runway_wind_components with {bad_call}")
    try:
        await executor.aexecute("runway_wind_components", bad_call)
    except ToolInputValidationError as exc:
        print(f"\nRejected before the tool ran -> {type(exc).__name__}")
        print(f"Tool: {exc.tool_name}")
        print("schema_hint (what the agent loop echoes back to the model):")
        print(exc.schema_hint)


asyncio.run(show_typed_rejection())

# %% [markdown]
# ## 8. Debrief: what this means for your capstone
#
# You are now a toolsmith. The craft in one list:
#
# 1. **One schema, three guarantees.** The Pydantic `input_schema` you
#    declare generates the model's documentation, validates every call
#    before dispatch, and turns bad calls into typed, self-correcting
#    failures. You never write prompt text for a tool and you never
#    parse a tool argument by hand.
# 2. **Declare the side effect.** `READ_ONLY` vs `MUTATING` vs
#    `EXTERNAL` is not paperwork - it is how the framework decides what
#    is safe to run in parallel and what must be a barrier.
# 3. **Grant, don't trust.** Rooted file tools and `register_group` /
#    `get_group` let you hand each agent exactly the capability set its
#    job needs. Build the habit now: every tool you register is attack
#    surface.
# 4. **Typed lookups everywhere.** `get(ToolClass)`, `get_by_name`,
#    `ToolNotFoundError` - your app code around the agent gets the same
#    contract discipline the agent does.
#
# **Capstone connection.** The *agent-based SAST* capstone uses the
# shipped file-tool library and its least-privilege groups almost
# verbatim: a scanner agent rooted at the repo under audit, read-only.
# *01 Neural Shields* is custom-tool territory - telemetry readers as
# `READ_ONLY` tools and containment actions as `MUTATING` ones, so the
# dispatcher treats them with the caution they deserve. The *07 ICS*
# and *08 offensive-security* capstones point typed tools at real
# targets, where the input-schema contract is the difference between a
# controlled action and an unvalidated string hitting live equipment.
#
# **Next:** [Tutorial 05 - Memory That Survives](05_memory_that_survives.py):
# what happens when the conversation outgrows the context window, and
# how an agent knows things that were never said in the conversation.
