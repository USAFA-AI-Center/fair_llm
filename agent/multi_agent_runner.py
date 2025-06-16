from agent.base_agent import BaseAgent
from communication.pubsub_messenger import PubSubMessenger
from action.tools.registry import ToolRegistry
from action.executor import ActionExecutor
from memory.vector_store import SimpleMemory


class MultiAgentRunner:
    def __init__(self, llm):
        self.messenger = PubSubMessenger()

        self.agents = {
            "planner": BaseAgent(
                agent_id="planner",
                llm=llm,
                tool_registry=ToolRegistry(),
                action_executor=ActionExecutor(),
                memory=SimpleMemory(),
                messenger=self.messenger
            ),
            "researcher": BaseAgent(
                agent_id="researcher",
                llm=llm,
                tool_registry=ToolRegistry(),
                action_executor=ActionExecutor(),
                memory=SimpleMemory(),
                messenger=self.messenger
            ),
            "communicator": BaseAgent(
                agent_id="communicator",
                llm=llm,
                tool_registry=ToolRegistry(),
                action_executor=ActionExecutor(),
                memory=SimpleMemory(),
                messenger=self.messenger
            ),
        }

    def run(self, user_input: str):
        print("[User -> Planner]", user_input)
        plan_response = self.agents["planner"].run(f"Plan how to accomplish this: {user_input}")
        print("[Planner -> Researcher]", plan_response)
        research_response = self.agents["researcher"].run(f"Research this: {plan_response}")
        print("[Researcher -> Communicator]", research_response)
        summary_response = self.agents["communicator"].run(f"Summarize and respond to user: {research_response}")
        print("[Communicator -> User]", summary_response)
        return summary_response

# =============================
# TODO: Future Multi-Agent Enhancements
# =============================

# 1. Agent Specialization via System Prompts
#    - Inject a unique system prompt for each agent (e.g., planner, researcher, communicator)
#    - Store and pass as `{"role": "system", "content": ...}` before user prompts

# 2. Role-Specific Tool Access
#    - Modify ToolRegistry to allow role-based tool filtering
#    - Example: Planner → calendar tools, Researcher → web/search, Communicator → summarizer/email

# 3. Persistent Memory Integration
#    - Replace SimpleMemory with a vector-based or persistent store (e.g., FAISS, JSONL, SQLite)
#    - Implement memory.get_context(agent_id) and memory.append(agent_id, message)

# 4. Dynamic Task Routing
#    - Implement logic to route subtasks based on intent or classification
#    - Use a dedicated RouterAgent or classification module to dispatch to agents intelligently

# 5. Asynchronous / Parallel Agent Execution
#    - Enable agents to process tasks concurrently (e.g., Planner + Researcher in parallel)
#    - Use asyncio, threading, or PubSub-based callbacks

# 6. Multi-Model Backend Support
#    - Assign different LLMs to different agents via Model Abstraction Layer
#    - Example: Planner uses GPT-3.5, Communicator uses a fine-tuned summarizer

# MORE FUTURE WORK, collaboration patterns:

# Hierarchical: A manager agent decomposes tasks and delegates them to specialized worker agents.
#   This is common in frameworks like AutoGen (supervisor patterns) and CrewAI (hierarchical process).
# Collaborative/Conversational: Agents operate as peers, exchanging information, debating solutions,
#   and iteratively refining outcomes. Examples include AutoGen's group chat or multi-agent debate functionalities.
# Sequential Workflow: Tasks are passed from one agent to another in a predefined sequence.
# Broadcast/Subscription: Agents can broadcast information or subscribe to specific event types from other agents.
#   The system should provide mechanisms to define these patterns, perhaps through a declarative workflow language,
#   graphical configuration, or by programmatically configuring agent roles, responsibilities, and communication links.
