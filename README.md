
# **FAIR-LLM: A Flexible, Agnostic, and Interoperable Reasoning Framework**

FAIR-LLM is a Python framework designed to accelerate the development of powerful, consistent, and modular agentic applications. It provides a structured, interface-driven architecture that allows developers to easily build and customize agents with sophisticated reasoning capabilities, long-term memory, and collaborative multi-agent systems. Crafted to help engineers build powerful AI systems — without vendor lock-in.

## **Key Features**

- **🤖 Advanced Agent Patterns**: Built-in support for sophisticated reasoning engines like ReAct (Reason+Act), allowing agents to think step-by-step and use tools to solve problems.
- **🤝 Multi-Agent Collaboration**: Orchestrate teams of specialized agents with a hierarchical manager-worker architecture to tackle complex, multi-faceted tasks.
- **🧠 Retrieval-Augmented Generation (RAG)**: Easily ground agents in your own documents and data. The framework includes components for building robust RAG pipelines, giving your agents long-term, accessible knowledge.
- **🔌 Model Agnostic**: A powerful Model Abstraction Layer (MAL) allows you to seamlessly switch between different LLM providers (OpenAI, Anthropic, local Ollama models) without changing your core application logic.
- **🧩 Modular & Extensible**: Every core component (LLM, Memory, Tools, Planner) is defined by an abstract interface, making the framework easy to extend and customize.
- **🛡️ Secure by Design**: Includes components for input validation and sandboxed tool execution to mitigate risks associated with agentic systems.
- **📊 Reliable Structured Output**: Comes with patterns and demos for forcing LLMs to return clean, validated JSON or other structured data, perfect for data extraction and tool integration.
- ⚙️ Local model adapters (e.g., HuggingFace Mixtral/Mistral)
- 👁 Perception and planning modules for full agent flow
- ✅ Clean interfaces for easy extension and testing

## **🚀 Getting Started: Your First Agent (5-Minute Quickstart)**

Follow these steps to get your first agent running.

### 1. Installation

Clone the repository and install the required dependencies. It is recommended to use a virtual environment.

```bash
git clone https://github.com/USAFA-AI-Center/fair-llm.git
cd fair-llm
pip install -r requirements.txt
```

*(Note: You will need to create a `requirements.txt` file with libraries like `openai`, `anthropic`, `pydantic`, `pyyaml`, `sentence-transformers`, `chromadb`, etc.)*

### 2. Configuration

The framework uses a centralized configuration file.

1. Navigate to the `config/` directory.
2. Rename `settings.yml.template` to `settings.yml` (or create it).
3. Open `settings.yml` and add your API keys (e.g., for OpenAI).

### 3. Run Your First Agent

The following code (from `demo_single_agent_calculator.py`) assembles and runs a simple agent that can use a calculator.

```python
# main.py
import asyncio
from fairlib import (
    settings,
    OpenAIAdapter,
    ToolRegistry,
    SafeCalculatorTool,
    ToolExecutor,
    WorkingMemory,
    ReActPlanner,
    SimpleAgent
)

async def main():
    print("Initializing a single agent...")

    llm = OpenAIAdapter(api_key=settings.api_keys.openai_api_key)
    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(tool_registry)
    memory = WorkingMemory()
    planner = ReActPlanner(llm, tool_registry)

    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=memory
    )
    print("✅ Agent created. Ask a math question or type 'exit'.")

    while True:
        user_input = input("\n👤 You: ")
        if user_input.lower() == "exit":
            break
        response = await agent.arun(user_input)
        print(f"🤖 Agent: {response}")

if __name__ == "__main__":
    asyncio.run(main())
```

## **📚 Learn with Demos**

- `demo_single_agent_calculator.py`: The best place to start. Learn the fundamentals of building and running a single agent.
- `demo_rag_from_documents.py`: A deep dive into Retrieval-Augmented Generation. Learn how to make an agent an expert on your documents.
- `demo_structured_output.py`: Learn how to reliably extract structured JSON data from unstructured text, complete with validation and self-correction.
- `demo_model_comparison.py`: See the Model Abstraction Layer in action by comparing responses from different LLMs side-by-side.
- `demo_multi_agent.py`: The most advanced demo. Learn how to orchestrate a team of specialized agents to solve a complex problem that's impossible for a single agent.

## **🏛️ Framework Architecture**

- `core/`: Abstract interfaces and foundational types (e.g., Message, Action).
- `modules/`: Concrete implementations (e.g., ReActPlanner, ChromaDBVectorStore).
- `modules/mal/`: Model Abstraction Layer adapters for different LLMs.
- `modules/agent/`: Agent definitions and orchestration logic.
- `modules/action/`: Tool-related modules.
- `modules/memory/`: Short-term and long-term memory implementations.
- `config/`: Configuration files and templates.
- `api.py`: Centralized import hub.

## **📁 Folder Structure**

```
fair_llm/
├── config/
│   └── settings.yml
├── core/
│   ├── interfaces/
│   │   ├── agent.py
│   │   ├── communicator.py
│   │   ├── executor.py
│   │   ├── llm.py
│   │   ├── memory.py
│   │   └── planner.py
│   └── message.py
├── modules/
│   ├── action/
│   │   └── tools/
│   │       └── builtin_tools/
│   ├── agent/
│   ├── communication/
│   ├── learning/
│   ├── mal/
│   ├── memory/
│   ├── perception/
│   ├── planning/
│   └── security/
├── demo_model_comparison.py
├── demo_multi_agent.py
├── demo_rag_from_documents.py
├── demo_single_agent_calculator.py
├── demo_structured_output.py
├── fairlib.py
└── README.md
```

## **🤝 Contributing**

Contributions are welcome! Please open an issue or submit a pull request with any enhancements or ideas.
