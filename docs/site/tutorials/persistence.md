<!-- guide: ch12 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "A Demo Difficulty Ladder", "demo_save_load_single_agent.py", "demo_save_load_multi_agent.py"; ch09 "The Agent's Mind - Architecting Advanced Memory Systems", section "Scoped and Persistent Memory: Giving Each User Their Own Brain"; ch13 "The Horizon - Present Power and Future Potential", sections "What fairlib Leaves to Your Deployment", "A Sensible Roadmap Toward More Operational Use"; code from demos/persistence/demo_save_load_single_agent.py, demos/persistence/demo_save_load_multi_agent.py, demos/persistence/demo_session_crash_recovery.py -->

# Persistence

An agent you build in Python lives only as long as the process.
This tutorial reads three demos that make an agent outlast it.
The first saves one agent to a file, edits the file, and loads a changed agent from it.
The second saves a whole team to one file and loads it back.
The third recovers a session that a crash interrupted.
Persistence comes fourth in the [learning path](index.md), beside the model layer.
The guide puts both in its second tier: configuration and backend swapping.
The [Memory](../concepts/memory.md#persistent-sessions) page explains session stores, and [Persist sessions](../how-to/persist-sessions.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_save_load_single_agent.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_save_load_multi_agent.py` | `local`, `math` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_session_crash_recovery.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_orchestration_layer.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_work_queue.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
The `math` extra brings `sympy`, which `AdvancedCalculusTool` needs.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Save an agent and edit the file

This demo is about reproducibility.
A saved file is the agent: edit the file, and the agent loaded from it changes.
The demo builds a calculator agent with a one-sentence role and a multiply tool of its own.
It saves the agent to a YAML file, rewrites the role in the file, and loads the file as a new agent.

<!-- fmt: off -->

```python title="demos/persistence/demo_save_load_single_agent.py"
--8<-- "demos/persistence/demo_save_load_single_agent.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/persistence/demo_save_load_single_agent.py
```

### What to look for

- **The first answer.** `on_tool_call` prints the `multiply` call, then the demo prints the answer to "What is 25 times 4?".
- **The saved file.** `await save_agent_config(agent, str(path))` writes `demos/persistence/outputs/calculator_agent.yaml`. The path's suffix picks the format: a `.yaml` or `.yml` path writes YAML, and any other path writes JSON.
- **The sections a person edits.** The demo prints two sections of the file. `agent` holds the tools, the step limit and the planner. `prompts.content` holds the role, the format instructions and the examples. `prompts.rendered` is the full prompt as the model saw it, kept for reading and diffing. The `model` section records the model the agent ran on. Load uses neither: it builds the prompt from `prompts.content` and runs on the model you pass.
- **The edit.** The demo sets `role_definition` in the file to `WORDS_ROLE`, the way a person would in an editor, and prints the new role line.
- **The refusal.** `load_agent` builds only the shipped tools. The file names `MultiplyTool`, so `load_agent` raises `ConfigurationError`, and the message names the unknown tool.
- **The loaded agent.** `AgentFactory(llm, tool_classes={"MultiplyTool": MultiplyTool})` loads the file. The file records each tool by its class name, and `tool_classes` maps that name to the class. `factory.export(loaded)` reads the agent back as an `AgentConfigDocument`, and the demo prints its tools and its role. The loaded agent answers the same question in words, not digits.

## Save a whole team to one file

A manager delegates to two workers: a Calculator with `SimpleCalculatorTool` and a Calculus worker with `AdvancedCalculusTool`.
`build_worker_manager` joins them, each worker wrapped in a `WorkerAgentTool`.
The demo saves the team to one file and rebuilds it from that file.

<!-- fmt: off -->

```python title="demos/persistence/demo_save_load_multi_agent.py"
--8<-- "demos/persistence/demo_save_load_multi_agent.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/persistence/demo_save_load_multi_agent.py
```

### What to look for

- **One file.** `await save_multi_agent_config(manager, str(path))` writes the manager and every worker to `demos/persistence/outputs/math_team.yaml`.
- **A typed document.** `AgentFactory.read_document` parses the file. It gives an `AgentConfigDocument` for one agent's file and a `MultiAgentConfigDocument` for a team's, and the demo prints which one it got.
- **The outline.** Each worker sits under `manager.workers` by name. For each one the demo prints its description, its tools and its role, rather than the whole file.
- **Each delegation.** `await load_multi_agent(str(path), llm)` rebuilds the team on the model you pass. The demo subscribes `on_delegation` to `ToolCallPostEvent` on the loaded manager. It prints the worker, the task it was given and what came back. The manager should send the arithmetic question to the Calculator and the derivative question to the Calculus worker.
- **Which tools a file can name.** Load builds each tool from its class name with no arguments. By default a file may name `SimpleCalculatorTool` and `AdvancedCalculusTool`.

## Recover a session after a crash

By default an agent's session log lives in the process.
This demo opens the log over a `SqliteSessionStore`, so every record the agent appends is on disk first.
The demo cancels the run once the store holds its first step, the way a host dies.
A later part of the script plays a new process: it finds the session, marks it interrupted, and carries on from it.

<!-- fmt: off -->

```python title="demos/persistence/demo_session_crash_recovery.py"
--8<-- "demos/persistence/demo_session_crash_recovery.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/persistence/demo_session_crash_recovery.py
```

### What to look for

- **The log over a store.** `SessionLog.open(store, SESSION_ID)` opens the log, and `build_calculator_agent` passes it as `session_log=`. A log over a store writes the store first on every append, so a crash loses nothing appended.
- **The crash.** `main()` polls `store.read(SESSION_ID)` until it holds a `Commit` of kind `"step"`, then cancels the run. You will see the calculator call the first run made before it died.
- **The later process.** A new `SqliteSessionStore` opens the same file, and a `SessionRegistry` wraps it. `recover_interrupted` marks each session that a dead run left running and returns its id. `status` then reads `interrupted`.
- **Search.** `annotate` tags the session with `{"course": "math142"}`. `store.search("math142")` finds the session by that metadata.
- **The view a new agent reads.** A new agent over the same log prints `agent.transcript.messages`: the first question, the calculator call and its observation.
- **The follow-up.** "Add 9 + 1 to the previous result" needs the interrupted turn's result, so the answer should be 52. The status then reads `completed`.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_orchestration_layer.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/persistence/demo_orchestration_layer.py) | `WorkQueue(FileJobStore(root))` keeps jobs as files that worker processes on one host share. `queue.enqueue` queues a job and returns at once. `JobRunner(queue, worker_id=, sessions=).run(agent)` claims jobs, runs the agent on each goal and stores each answer as the job's result. `FileSessionStore` keeps each job's session under the job's id. `queue.list_jobs()` reads every job's status and result. One `CostBudget` totals the batch's spend, and `JobClaimedEvent` and `JobCompletedEvent` report the queue's work. |
| [`demo_work_queue.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/persistence/demo_work_queue.py) | Write a job store by implementing `AbstractJobStore`: `add`, `get`, `list_jobs` and `swap`. `JobStoreCase` and `check_conformance` prove it. `WorkQueue` owns the lease, the attempts and every job event. A worker whose lease ran out gets `LeaseLostError`. `JobRunner.run_one` parks a job that waits for a person, and `queue.resume` puts it back in line. |

## Try this next

1. Open `demos/persistence/outputs/calculator_agent.yaml` after the run. Change the role or `max_steps` by hand, and load the file again with the factory.
2. Give the single-agent demo a second tool of your own. Add its class to `tool_classes`, or the factory refuses the file.
3. In the crash demo, replace both `SqliteSessionStore(path)` calls with `FileSessionStore(directory)`. Both stores implement `AbstractSessionStore`, so the registry and the search work the same.
