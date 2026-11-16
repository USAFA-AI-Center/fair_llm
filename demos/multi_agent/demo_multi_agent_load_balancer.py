# <NOT_REVIEWED>
# demos/multi_agent/demo_multi_agent_load_balancer.py
"""
Run several agents at once against one load-balanced model backend.

Overview:
    Four calculator agents share one ChatModel over a LoadBalancerAdapter and
    run in parallel, each on its own arithmetic task. The adapter sends their
    requests to a vllm_load_manager; the cluster status lists the nodes it
    sends them to.

Teaches:
    - ChatModel(LoadBalancerAdapter(...)): a chat model backed by a
        vllm_load_manager, shared by every agent
    - LoadBalancerAdapter.get_health_status: awaited, the manager's report of
        its nodes

You will see:
    The cluster status, then each agent's task and answer, and the total
    wall-clock time of the parallel run.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: a vllm_load_manager on localhost:8123 with at least one
        vllm_load_node serving the model; set FAIR_LLM_LB_HOST and
        FAIR_LLM_LB_PORT to use another; scripts/lb_load_rig.sh up stands
        one up locally on Ollama (port 18123, llama3.1:8b: set
        FAIR_LLM_LB_PORT=18123 and FAIR_LLM_LB_MODEL=llama3.1:8b)
    - Model: mistralai/Mistral-7B-Instruct-v0.3; set FAIR_LLM_LB_MODEL to
        override

Run:
    python demos/multi_agent/demo_multi_agent_load_balancer.py
"""

import asyncio
import os
import time

from fairlib import (
    ChatModel,
    LoadBalancerAdapter,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolExecutor,
    ToolRegistry,
)

MANAGER_IP = os.getenv("FAIR_LLM_LB_HOST", "localhost")
MANAGER_PORT = int(os.getenv("FAIR_LLM_LB_PORT", "8123"))
MODEL_NAME = os.getenv("FAIR_LLM_LB_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
NUM_AGENTS = 4


def create_calculator_agent(llm: ChatModel, agent_id: int) -> SimpleAgent:
    """Create a calculator agent with a unique ID."""
    tool_registry = ToolRegistry()
    tool_registry.register_tool(SimpleCalculatorTool())

    executor = ToolExecutor(tool_registry)

    planner = ReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        f"You are Calculator Agent #{agent_id}. Perform mathematical calculations. "
        "Use the simple_calculator tool to compute results."
    )

    return SimpleAgent(llm=llm, planner=planner, tool_executor=executor, max_steps=5)


async def main() -> None:
    print(f"Manager: http://{MANAGER_IP}:{MANAGER_PORT}")
    print(f"Model: {MODEL_NAME}")
    print(f"Agents: {NUM_AGENTS}")

    print("\nConnecting to vllm_load_manager...")
    adapter = LoadBalancerAdapter(MANAGER_IP, MODEL_NAME, port=MANAGER_PORT)
    llm = ChatModel(adapter, options={"temperature": 0.0}, timeout=900)

    print("\nCluster Status:")
    health = await adapter.get_health_status()
    for node, info in health.items():
        print(f"  {node}: {info.get('status')} | Model: {info.get('model')}")

    # Each agent gets a different math problem.
    tasks = [
        "What is 25 * 17?",
        "Calculate 144 / 12 + 50",
        "What is 99 + 101?",
        "Compute 15 * 15 - 25",
    ]
    agents = [create_calculator_agent(llm, i + 1) for i in range(NUM_AGENTS)]

    print("\nRunning all agents in parallel...")
    start_time = time.time()
    answers = await asyncio.gather(*(agent.arun(t) for agent, t in zip(agents, tasks)))
    total_time = time.time() - start_time

    for i, (task, answer) in enumerate(zip(tasks, answers), start=1):
        print(f"\nAgent {i}")
        print(f"  Task: {task}")
        print(f"  Answer: {answer}")
    print(f"\nTotal Time: {total_time:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
