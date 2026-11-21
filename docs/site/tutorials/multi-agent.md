<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", sections "Multi-Agent Collaboration: The "Committee of Agents"", "Technical Implementation:"; ch10 "The Network - Architecting Agent Communication", section "Implicit Communication: Orchestration-Driven Workflows"; ch11 "The Agent's Toolkit: Building and Integrating Tools", section "What the Executor Does Around Every Call"; ch13 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "Multi-Agent Coordination Demos", "demo_worker_fanout.py", "demo_multi_agent_load_balancer.py"; code from demos/multi_agent/demo_worker_fanout.py, demos/multi_agent/demo_multi_agent_load_balancer.py -->

# Multi-agent teams

One general agent eventually fails on a complex task that spans several domains.
fairlib builds a team instead: narrow agents, each with a small role and its own tools.
This tutorial reads two demos.
The first is the clearest introduction to multi-agent work: a manager delegates two subtasks to two workers at once.
The second runs four agents at once on one load-balanced model backend.
The first teaches delegation, and the second teaches scale.
In the [learning path](index.md) the team demos come after the single-agent pages, before memory and retrieval.
The [Tools](../concepts/tools.md#what-the-executor-does-around-every-call) page explains how the executor runs a batch, and [Build a team](../how-to/build-a-team.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_worker_fanout.py` | `local` | a GPU with about 16 GB | `Qwen/Qwen2.5-7B-Instruct` |
| `demo_multi_agent_load_balancer.py` | none | a `vllm_load_manager` on `localhost:8123` with at least one `vllm_load_node` serving the model | `mistralai/Mistral-7B-Instruct-v0.3` |
| `demo_multi_agent_isolation.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_custom_worker_agent.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_custom_communicator.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a local-model demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.
The load-balancer demo needs serving infrastructure outside the script.
It reads `FAIR_LLM_LB_HOST`, `FAIR_LLM_LB_PORT` and `FAIR_LLM_LB_MODEL` instead.
In a git clone, `scripts/lb_load_rig.sh up` starts a load manager over local Ollama servers.
To use it, set `FAIR_LLM_LB_PORT=18123` and `FAIR_LLM_LB_MODEL=llama3.1:8b`.

## A manager and two workers

Each worker is an ordinary `SimpleAgent` with its own tool.
A researcher has a country-facts tool, and an analyst has a calculator.
Each worker is wrapped in a `WorkerAgentTool`.
`build_worker_manager` builds the manager, a plain `SimpleAgent` over those worker tools.
The manager reads the workers from its rendered tool catalog and delegates subtasks as ordinary tool calls.

<!-- fmt: off -->

```python title="demos/multi_agent/demo_worker_fanout.py"
--8<-- "demos/multi_agent/demo_worker_fanout.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/multi_agent/demo_worker_fanout.py
```

### What to look for

- **Two ways to give a role.** `create_worker` passes `role_description=` to the researcher. The analyst is built without one, so its role first reads the default, `A helpful AI assistant.` The `role_description` setter then gives it a role. Each worker's role is also the description the manager reads for it.
- **The refused build.** The first `build_worker_manager` call gets a security manager that carries a capability bag, but no `capability_bag=`. It raises `ConfigurationError`, and the message says to pass `capability_bag=`. The team runs under one `CapabilityBag`. It grants the worker names, the workers' tools and the model.
- **The per-turn count.** `max_actions_per_turn=2` lets the manager ask for two delegations in one reply. A JSON reply then holds an `"actions"` array of up to two calls.
- **The scheduler's groups.** `on_schedule` prints each `ToolBatchScheduledEvent`. Both workers are declared `READ_ONLY`, so a turn with both delegations prints one `PARALLEL` group, and the executor runs them at once. The default side effect of `WorkerAgentTool` is `EXTERNAL`, which runs delegations one at a time.
- **Times.** `on_pre` and `on_post` time each delegation from `ToolCallPreEvent` and `ToolCallPostEvent`. The demo prints the wall-clock time against the combined worker time, and the peak number of delegations in flight.
- **The manager's transcript.** Each worker runs on a fresh session log, and only its final answer comes back. The manager's transcript holds one observation per delegation, in call order, each inside an `<observation tool="...">` frame.

## Many agents on one backend

Four calculator agents share one `ChatModel` over a `LoadBalancerAdapter`.
`asyncio` runs the agents in parallel.
On the inference side, a `vllm_load_manager` sends their requests to one or more nodes.
The demo separates agent concurrency from model-serving concurrency.

<!-- fmt: off -->

```python title="demos/multi_agent/demo_multi_agent_load_balancer.py"
--8<-- "demos/multi_agent/demo_multi_agent_load_balancer.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/multi_agent/demo_multi_agent_load_balancer.py
```

### What to look for

- **The cluster status.** `await adapter.get_health_status()` returns the manager's report of its nodes. The demo prints each node with its status and its model.
- **One model, many agents.** `create_calculator_agent` builds four agents on the same `llm`. Each one has its own registry, planner and session log.
- **The parallel run.** `asyncio.gather` awaits every agent's `arun` at once. The demo prints each agent's task and answer, then the total wall-clock time of the run.
- **The deadline.** `ChatModel(adapter, options={"temperature": 0.0}, timeout=900)` gives each model call a deadline of 900 seconds.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_multi_agent_isolation.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/multi_agent/demo_multi_agent_isolation.py) | `WorkerAgentTool(worker_bag=)` narrows the parent `CapabilityBag` for one worker. A worker bag that widens it raises `CapabilityAttenuationError` at the spawn. A refused call shows as `CapabilityDeniedEvent` on the worker's own bus. `InMemoryCommunicator` receives the worker's summary, not its transcript. The worker's own session log is set aside for each delegation and given back after. |
| [`demo_custom_worker_agent.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/multi_agent/demo_custom_worker_agent.py) | Subclass `AbstractAgent` and implement `arun`, its one abstract method. `normalize_user_input` turns what `arun` received into a user `Message` and its text. `WorkerAgentTool` wraps any `AbstractAgent`. `WorkerSubtaskInput`, `input_schema=` and `compose_task=` add a field of your own to the worker's input and fold it into the task. |
| [`demo_custom_communicator.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/multi_agent/demo_custom_communicator.py) | Write a communicator by implementing `AbstractCommunicator`: `aregister_agent`, `asend_message`, `areceive_message` and `abroadcast`. `CommunicatorCase` and `check_conformance` prove it. `build_worker_manager(communicator=, parent_agent_id=)` is the seam it is passed to. fairlib posts each worker's summary on it, addressed to the manager's id. |

## Try this next

1. In the fan-out demo, leave out `side_effect=SideEffect.READ_ONLY` on both worker tools. Each worker tool then takes the default `EXTERNAL`. The scheduler prints one sequential group per delegation, and the wall-clock time comes near the combined worker time.
2. Add a third worker with a tool of your own, and add its name and its tool's name to `team_bag`. The manager reads the new worker from its catalog.
3. In the load-balancer demo, add tasks to the list and raise `NUM_AGENTS` to match. Watch how the total time changes with the load.
