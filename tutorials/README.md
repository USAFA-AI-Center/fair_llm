# The fairlib Tutorial Series

**For the cadet who was just handed a capstone title and a framework
they have never seen.**

You do not need to know how LLMs work. You do not need to have built an
agent before. You need to walk your capstone in fully informed of what
fairlib can do for you - so the hard thinking goes into *your mission*
(threat detection, language immersion, telescope ops, SAST...), not into
decoding the framework. That is the entire design goal of this series:
**ramp you from "what is a language model" to "I know exactly which
fairlib piece my capstone needs" - one runnable scenario at a time.**

## How to use this series

Every tutorial exists twice, and the two are generated from the same
source:

| Form | File | Best for |
|---|---|---|
| Script | `NN_name.py` | Running end-to-end, diffing, copying into your project |
| Notebook | `NN_name.ipynb` | Stepping through cell by cell, re-running one step, experimenting |

Both run a **real language model** - never a mock, never canned strings.
You will watch a live model succeed, fail, recover, and be corrected by
the framework, because that experience is the lesson. It also means
outputs vary from run to run. That is not a bug; a core theme of the
series is engineering *reliable systems* on top of a *stochastic
component*.

### Requirements

- Python 3.11+, the fair_llm repo (or `pip install fair-llm`), and the
  dependencies from `pyproject.toml` (`pip install -e ".[test]"` in a
  venv).
- A local HuggingFace chat model. The default is
  `Qwen/Qwen2.5-7B-Instruct` (a GPU with ~16 GB is comfortable; the
  first run downloads weights). Override with:

  ```bash
  export FAIR_LLM_DEMO_MODEL="Qwen/Qwen2.5-1.5B-Instruct"   # smaller/faster
  ```

  A smaller model makes every tutorial faster and *more* fallible -
  which makes the reliability tutorials more vivid, not less.

```bash
# script form
python tutorials/01_meet_the_model.py

# notebook form
jupyter lab tutorials/01_meet_the_model.ipynb
```

## The ladder

Each rung teaches a bounded set of framework concepts through a
scenario it carries out live, and each ends with a **Capstone
connection** telling you which capstone seams it just unlocked.

| # | Tutorial | You learn | Capstone seams |
|---|---|---|---|
| 01 | Meet the Model | `Message`, adapters, the system role, statelessness, hallucination - the two limits the whole framework exists to fix | every project (the adapter seam) |
| 02 | Prompts That Hold | `PromptBuilder`, `RoleDefinition`, `FormatInstruction`, `Example`; structured (JSON/Pydantic) output a program can consume | bio-regenerative (structured mission analysis), 10-space-situational |
| 03 | Your First Agent | the ReAct loop: `SimpleAgent`, `SimpleReActPlanner`, `ToolRegistry`, `ToolExecutor`, `WorkingMemory`; Thought -> Action -> Observation | every project (the `_template` skeleton is exactly this wiring) |
| 04 | Tools Are Power | your own `AbstractTool` with Pydantic I/O schemas, the typed registry, tool groups, the standard file tools, typed tool errors | 01-neural-shields, agent-based-sast, 07-ics, 08-offense |
| 05 | Memory That Survives | pinning, summarization events, long-term memory, embeddings, vector stores (FAISS/Chroma), RAG | 09-falcon-telescope (RAG), 10-space-situational (memory pressure) |
| 06 | Watch It Think | the event bus, typed events, structured trace export, token streaming + the final-answer stream filter | security-automation-detection (events), 02-avatar (streaming) |
| 07 | When Models Misbehave | `arun(validator=...)`, degraded responses, retries, circuit breaker, hard timeouts, loop guards | 07-ics, 08-offense (resilience under fire) |
| 08 | Many Hands | multi-action turns, batched dispatch, side-effect-aware scheduling, keyed observations | 01-neural-shields (side-effect dispatch) |
| 09 | A Team of Agents | workers-as-tools: `WorkerAgentTool`, `build_worker_manager`, manager/specialist fan-out | multi-domain-ai-poc (orchestration) |
| 10 | Trust Nothing | prompt injection (direct and indirect), `BasicSecurityManager`, lifecycle-hook screening, action verification | 03-enterprise-genai-security, and every project that executes anything |
| 11 | Ship Your Capstone | central config, agent export/load, checkpoint/resume, provider swap, load balancing | every project (hand-off day) |

Climb in order. Each rung assumes the ones below it and *only* the ones
below it.

## Where the series goes next

The series tracks the framework. Rungs planned once the remaining
pre-capstone work lands (see the workplan): sandboxed execution for
offensive-security workloads, evaluation harnesses (judging your own
agent), and MCP tool servers. The numbering above will not change.

## For contributors

Tutorial scripts are the source of truth, written in percent cell
format (`# %% [markdown]` / `# %%`). After editing a script, regenerate
its notebook twin:

```bash
python tutorials/_build_notebooks.py            # rebuild all
python tutorials/_build_notebooks.py --check    # CI-style freshness check
```

House rules, in addition to the repo's comment and docstring style:
plays out a believable scenario, drives a real model (the
`FAIR_LLM_DEMO_MODEL` override must always work), never asserts exact
model text (structure and behavior only), teaches a bounded concept
set, and ends with the capstone connection plus a pointer to the next
rung.
