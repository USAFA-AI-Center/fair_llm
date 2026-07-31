# tutorials/11_ship_your_capstone.py
"""Tutorial 11 - Ship Your Capstone.

The final rung of the series. You can build a capable, observable,
hardened agent; this tutorial makes it a deployable application. The
scenario is hand-off day: your teammate must run your agent tomorrow
on their machine, reproduce your setup exactly, and continue a session
you started.

You will learn where configuration lives and why it is centralized,
how to export an agent's full configuration to JSON and load it back,
how to checkpoint a conversation and rewind it, and how the same agent
config runs unchanged across model providers. It closes with a debrief
of the whole series: every rung, the fairlib surface it taught, and
the capstone seam it unlocked.

Requirements: a local HuggingFace model (torch plus transformers; a
GPU is recommended). The first run downloads the weights. Set
FAIR_LLM_DEMO_MODEL to override the default model.

Run as a script:              python tutorials/11_ship_your_capstone.py
Or step through the notebook: tutorials/11_ship_your_capstone.ipynb
"""

# %% [markdown]
# # Tutorial 11 - Ship Your Capstone
#
# **The situation:** hand-off day. Your capstone demo is tomorrow, your
# teammate is presenting, and they need to run *your* agent on *their*
# machine - same persona, same tools, same behavior - and pick up the
# session where you left it. "It works in my notebook" is not a
# deliverable. A capstone is an **application**: reproducible from
# artifacts, configured from one source of truth, and not welded to any
# single model provider.
#
# **You will learn:**
#
# - central config: `settings.yml` -> Pydantic schemas -> `from fairlib import settings`
# - `save_agent_config` / `load_agent` - the agent as a JSON artifact
# - what the config captures, and what it honestly cannot (callables)
# - `save_state` / `load_state` - checkpoint and rewind a conversation
# - provider portability: one agent config, any adapter
# - the series debrief: all eleven rungs, mapped to your capstone

# %%
import asyncio
import json
import os
import sys
from pathlib import Path

# Make fairlib importable when running from a repo checkout. If you
# pip-installed fairlib, this is harmless.
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
sys.path.insert(0, os.path.dirname(HERE))

from fairlib import (
    Example,
    HuggingFaceAdapter,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    settings,
)
from fairlib.modules.agent.factory import load_agent, save_agent_config

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# %% [markdown]
# ## 1. One source of truth for configuration
#
# Every policy knob you met in this series - how many tools may run in
# parallel (tutorial 08), whether model calls stream (tutorial 06),
# whether the circuit breaker is armed (tutorial 07) - lives in one
# chain: `fairlib/config/settings.yml` is parsed through Pydantic
# schemas into a single validated `AppSettings` object, importable
# anywhere as `from fairlib import settings`.
#
# The discipline this buys you: **policy lives in config, not scattered
# through code.** When your teammate needs to know how your agent is
# tuned, they read one file; when they need to change a limit, they edit
# one file and every component sees the same value. A magic number
# buried in your agent-construction code is invisible at hand-off; a
# schema-validated setting is documentation that cannot drift. Typos and
# out-of-range values fail at load time with a named field, not at
# 2 a.m. mid-demo.

# %%
print("tool_dispatch.max_parallel_tools:", settings.tool_dispatch.max_parallel_tools)
print("tool_dispatch.max_actions_per_turn:", settings.tool_dispatch.max_actions_per_turn)
print("streaming.enabled:", settings.streaming.enabled)
print("breaker.enabled:", settings.breaker.enabled)

# %% [markdown]
# ## 2. Build the agent worth handing off
#
# A compact agent in the shape your capstone will use: one tool, a
# persona set through `RoleDefinition`, the standard planner wiring.
# One model load, as always in this series.

# %%
print(f"Loading {MODEL_NAME} (first run downloads the weights)...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=256)

registry = ToolRegistry()
registry.register_tool(SafeCalculatorTool())

planner = SimpleReActPlanner(llm, registry)
planner.prompt_builder.role_definition = RoleDefinition(
    "You are Falcon Ops, a terse mission-support calculator for an "
    "airfield operations team. Use the safe_calculator tool for every "
    "computation - never compute mentally. Pass only a pure arithmetic "
    "expression in the expression field, for example '12 * 7'. Answer "
    "with the result in one short sentence."
)

# One worked turn keeps a small local model's tool-call syntax exact
# (tutorial 03's lesson). It is part of the agent's prompt content, so
# it rides along in the exported config later in this tutorial.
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
    tool_executor=ToolExecutor(registry),
    memory=WorkingMemory(max_size=30),
    max_steps=6,
)

# %% [markdown]
# ## 3. Export the agent to JSON
#
# `save_agent_config` extracts the agent's full declarative
# configuration - prompts, tool names, planner type, model info, step
# limit - and writes it to a JSON file. That file IS the hand-off
# artifact: version-control it, diff it in review, email it to your
# teammate. It is the same schema `fair_prompt_optimizer` reads and
# writes, so an optimized prompt config flows back in through the same
# door. (For prompts alone, `fairlib.core.prompts` offers the narrower
# `save_builder` / `load_builder` pair.)

# %%
HANDOFF = Path(HERE) / "_scratch" / "11_handoff"
HANDOFF.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = HANDOFF / "agent_config.json"

config = save_agent_config(agent, str(CONFIG_PATH))
print(f"saved {CONFIG_PATH}\n")
print(json.dumps(config, indent=2))

# %% [markdown]
# Read the JSON like a manifest. Captured: every prompt field (the
# persona travels), the tool list *by class name*, the planner type, the
# model's name and generation knobs, `max_steps`. Not captured, and this
# is honest by design:
#
# - **The model itself.** The config records what model was used; the
#   loader takes a live adapter as an argument. Weights are not config.
# - **Callables.** Lifecycle hooks, action verifiers, and validators
#   (tutorials 07 and 10) are Python functions - JSON cannot carry
#   them. After loading, re-wire them in code:
#   `SimpleAgent(..., lifecycle_hooks=...)` or per-call on `arun`. Your
#   hand-off is therefore config file plus a small build script, which
#   is exactly what your capstone repo's entry point should be.
# - **Conversation state.** Memory is runtime state, not configuration -
#   checkpoints handle it, two sections down.

# %% [markdown]
# ## 4. Load it back - your teammate's first run
#
# `load_agent(path, llm)` rebuilds the whole stack from the file:
# registry from the tool names, planner of the recorded type, prompts
# applied to a fresh builder, a fresh `WorkingMemory`. We pass the same
# `llm` instance we already loaded - no second model load - which is
# also exactly the swap seam your teammate uses to run your config on
# *their* hardware.
#
# The live run proves the reloaded agent kept both its capability and
# its persona.

# %%
handoff_agent = load_agent(str(CONFIG_PATH), llm)


async def first_run() -> None:
    answer = await handoff_agent.arun("What is 314 * 27?")
    print("HANDOFF AGENT:", answer)

asyncio.run(first_run())

# %% [markdown]
# ## 5. Checkpoint and resume
#
# Hand-off is not only wiring - it is *state*. `agent.save_state(path)`
# writes an `AgentCheckpoint`: a lightweight bookmark holding the
# current history *position* (not message copies), with optional
# metadata. `agent.load_state(path)` rewinds memory back to that
# bookmark by truncating everything after it.
#
# The proof sequence, three short turns:
#
# 1. Ask a question, then checkpoint.
# 2. Ask a second question - history grows past the bookmark.
# 3. Rewind, then ask the agent what came first. If the rewind worked,
#    the second exchange is gone from its memory.

# %%
CHECKPOINT_PATH = HANDOFF / "day1_checkpoint.json"


async def checkpoint_demo() -> None:
    first = await handoff_agent.arun("Calculate 19 * 23.")
    print("TURN 1:", first)

    checkpoint = handoff_agent.save_state(CHECKPOINT_PATH, metadata={"label": "after-turn-1"})
    print(f"\ncheckpoint saved at history position {checkpoint.history_length}")

    second = await handoff_agent.arun("Now calculate 1000 / 8.")
    print("\nTURN 2:", second)
    print("history length after turn 2:", len(handoff_agent.memory.history))

    handoff_agent.load_state(CHECKPOINT_PATH)
    print("\nrewound; history length now:", len(handoff_agent.memory.history))

    third = await handoff_agent.arun(
        "What was the most recent calculation I asked you for? Answer from our conversation."
    )
    print("\nTURN 3 (after rewind):", third)

asyncio.run(checkpoint_demo())

# %% [markdown]
# The turn-3 answer should point at the 19 * 23 exchange - the 1000 / 8
# turn happened, but the rewind truncated it out of memory, so from the
# agent's point of view it never did. (A small model may phrase this
# loosely; the history lengths printed either side of `load_state` are
# the ground truth.) Because a checkpoint is a tiny JSON bookmark, you
# can drop one before every risky operation - the same pattern as a
# database savepoint. Full crash recovery with message copies is a
# separate concern with its own session store; the bookmark is for
# cheap, frequent rewind points inside a live process.

# %% [markdown]
# ## 6. Provider portability
#
# Everything above ran on a local HuggingFace model, because that is
# free and private. Nothing above *depends* on it. The adapter seam from
# tutorial 01 means the hand-off config runs behind any provider - your
# teammate swaps one line:
#
# Cross-provider parity is a framework design bar, not an accident: the
# same agent is expected to behave equivalently across providers, so
# your capstone can develop locally and demo on hosted hardware. The
# `FAIR_LLM_DEMO_MODEL` override you have used all series is this
# principle in miniature - every tutorial stayed hardware-flexible by
# never naming a model in code.

# %%
# Each line below is a drop-in replacement for the HuggingFaceAdapter
# load in section 2 - the rest of this tutorial would run unchanged.
# They are commented out because they need a server or an API key.
#
# llm = OllamaAdapter(model_name="llama3", host="http://localhost:11434")
# llm = OpenAIAdapter(model_name="gpt-4o")            # OPENAI_API_KEY from env
# llm = AnthropicAdapter(model_name="claude-sonnet-4-5")  # ANTHROPIC_API_KEY from env
# llm = LoadBalancerAdapter("10.0.0.5", "qwen25-7b")  # fan out across a vLLM pool
#
# handoff_agent = load_agent(str(CONFIG_PATH), llm)   # same config, new provider
print("Provider swap is one line; the agent config does not change.")

# %% [markdown]
# ## 7. Debrief: hand-off day, and the whole ladder
#
# What shipping meant in this tutorial: policy in one config file, the
# agent as a version-controlled JSON artifact plus a small build script
# that re-wires the callables, conversation state bookmarked to disk,
# and the model provider reduced to an argument. That is the difference
# between a notebook that worked once and an application a teammate runs
# tomorrow.
#
# ### The series debrief
#
# Eleven rungs. What each one taught, and the capstone seam it unlocked:
#
# | Rung | fairlib surface | Capstone seam |
# |---|---|---|
# | 01 Meet the Model | `Message`, adapters, statelessness, hallucination | every project - the adapter seam |
# | 02 Prompts That Hold | `PromptBuilder`, `RoleDefinition`, structured output | bio-regenerative, 10-space-situational |
# | 03 Your First Agent | `SimpleAgent`, `SimpleReActPlanner`, the ReAct loop | every project - the `_template` skeleton |
# | 04 Tools Are Power | `AbstractTool`, typed registry, tool groups, file tools | 01-neural-shields, agent-based-sast, 07-ics, 08-offense |
# | 05 Memory That Survives | pinning, summarization, vector stores, RAG | 09-falcon-telescope, 10-space-situational |
# | 06 Watch It Think | event bus, typed events, traces, streaming | security-automation-detection, 02-avatar |
# | 07 When Models Misbehave | validators, retries, circuit breaker, timeouts | 07-ics, 08-offense |
# | 08 Many Hands | multi-action turns, side-effect-aware dispatch | 01-neural-shields |
# | 09 A Team of Agents | workers-as-tools, manager fan-out | multi-domain-ai-poc |
# | 10 Trust Nothing | security manager, lifecycle hooks, action verification | 03-enterprise-genai-security, and everything that executes |
# | 11 Ship Your Capstone | config, export/load, checkpoints, provider swap | every project - hand-off day |
#
# **Capstone connection.** Every project - this rung IS hand-off day.
# The `_example-new-provider` template shows how to bring an adapter
# fairlib does not ship, and the capstone-templates house rule applies
# to everything you saw here: **extend from the outside, never edit
# fairlib.** Your repo holds your tools, your hooks, your config files;
# the framework stays pristine underneath.
#
# **Next:** your semester. You now know what the framework can do - go
# spend your capstone on the *mission*: the threat model, the telescope,
# the language curriculum, the thing only your team can build. And when
# the framework fights you - an interface that will not stretch, a seam
# that is not there - that friction is not your failure. It is a
# **finding**. Write it in your project's FINDINGS.md; your instructors
# want it, and it is how fairlib gets better. The series will grow with
# the framework (sandboxed execution, evaluation harnesses, MCP tool
# servers are next); see [the series README](README.md) for the current
# ladder.
