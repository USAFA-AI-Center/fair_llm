# **FAIR-LLM: A Flexible, Agnostic, and Interoperable Reasoning Framework**

FAIR-LLM is a Python framework designed to accelerate the development of powerful, consistent, and modular agentic applications. It provides a structured, interface-driven architecture that allows developers to easily build and customize agents with sophisticated reasoning capabilities, long-term memory, and collaborative multi-agent systems. Crafted to help engineers build powerful AI systems — without vendor lock-in.

## **Key Features**

* **🤖 Advanced Agent Patterns**: Built-in support for sophisticated reasoning engines like ReAct (Reason+Act), allowing agents to think step-by-step and use tools to solve problems.  
* **🤝 Multi-Agent Collaboration**: Orchestrate teams of specialized agents with a hierarchical manager-worker architecture to tackle complex, multi-faceted tasks.  
* **🧠 Retrieval-Augmented Generation (RAG)**: Easily ground agents in your own documents and data. The framework includes components for building robust RAG pipelines, giving your agents long-term, accessible knowledge.  
* **🔌 Model Agnostic**: A powerful Model Abstraction Layer (MAL) allows you to seamlessly switch between different LLM providers (OpenAI, Anthropic, local Ollama models) without changing your core application logic.  
* **🧩 Modular & Extensible**: Every core component (LLM, Memory, Tools, Planner) is defined by an abstract interface, making the framework easy to extend and customize.  
* **🛡️ Secure by Design**: Includes components for input validation and sandboxed tool execution to mitigate risks associated with agentic systems.  
* **📊 Reliable Structured Output**: Comes with patterns and demos for forcing LLMs to return clean, validated JSON or other structured data, perfect for data extraction and tool integration.  
* ⚙️ Local model adapters (e.g., HuggingFace Mixtral/Mistral)  
* 👁 Perception and planning modules for full agent flow  
* ✅ Clean interfaces for easy extension and testing

## 

## **🚀 Getting Started: Your First Agent (5-Minute Quickstart)**

Follow these steps to get your first agent running.

### **1\. Installation**

Clone the repository and install the required dependencies. It is recommended to use a virtual environment.

git clone \[https://github.com/USAFA-AI-Center/FAIR-LLM.git\](https://github.com/USAFA-AI-Center/FAIR-LLM.git)  
cd FAIR-LLM  
pip install \-r requirements.txt

*(Note: You will need to create a requirements.txt file with libraries like openai, anthropic, pydantic, pyyaml, sentence-transformers, chromadb, etc.)*

### **2\. Configuration**

The framework uses a centralized configuration file.

1. Navigate to the config/ directory.  
2. Rename settings.yml.template to settings.yml (or create it).  
3. Open settings.yml and add your API keys (e.g., for OpenAI).

### **3\. Run Your First Agent**

The following code (from demo_single_agent_calculator.py) assembles and runs a simple agent that can use a calculator.![image](https://github.com/user-attachments/assets/47578227-4f52-4765-b127-e2f13e46d243)


# main.py
import asyncio
from fair_llm.api import (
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
    """Assembles and runs a single agent."""
    print("Initializing a single agent...")

    # 1. Instantiate components from the framework
    llm = OpenAIAdapter(api_key=settings.api_keys.openai_api_key)
    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(tool_registry)
    memory = WorkingMemory()
    planner = ReActPlanner(llm, tool_registry)

    # 2. Assemble the agent
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=memory
    )
    print("✅ Agent created. Ask a math question or type 'exit'.")

    # 3. Start a conversation
    while True:
        user_input = input("\n👤 You: ")
        if user_input.lower() == "exit":
            break
        response = await agent.arun(user_input)
        print(f"🤖 Agent: {response}")

if __name__ == "__main__":
    asyncio.run(main())
![image](https://github.com/user-attachments/assets/fe441ad5-d50b-43f5-97c7-139ea94738c1)


## **📚 Learn with Demos**

Explore the framework's capabilities through our curated set of tutorials. Run them to see the framework in action.

* **main.py**: The best place to start. Learn the fundamentals of building and running a single agent.  
* **demo\_rag\_from\_documents.py**: A deep dive into Retrieval-Augmented Generation. Learn how to make an agent an expert on your documents.  
* **demo\_structured\_output.py**: Learn how to reliably extract structured JSON data from unstructured text, complete with validation and self-correction.  
* **demo\_model\_comparison.py**: See the Model Abstraction Layer in action by comparing responses from different LLMs side-by-side.  
* **run\_multi\_agent\_demo.py**: The most advanced demo. Learn how to orchestrate a team of specialized agents to solve a complex problem that's impossible for a single agent.

## 

## **🏛️ Framework Architecture**

The framework is organized into several key directories:

* core/: Contains the abstract interfaces and fundamental data structures (Message, Action, etc.) that define the framework's contracts.  
* mal/: The Model Abstraction Layer, containing adapters for different LLM providers.  
* modules/: Concrete implementations of the core interfaces (e.g., ReActPlanner, ChromaDBVectorStore).  
* agent/: Contains the agent definitions and multi-agent orchestration logic.  
* action/: Components related to tools, tool execution, and registries.  
* memory/: Implementations for short-term (WorkingMemory) and long-term (LongTermMemory) memory.  
* config/: For application-wide configuration.  
* api.py: A convenient, centralized import aggregator for all major framework components.

##  

## **📁 Folder Structure**

fair_llm/
├── modules/                          # Main implementations for each functional module
│   ├── communication/                # Messaging protocols between agents or services
│   ├── perception/                   # Input preprocessing, parsing, sensory processing
│   ├── security/                     # Validation, sandboxing, and security enforcement
│   ├── learning/                     # Fine-tuned model managers, checkpoints, selection logic
│   ├── planning/                     # Task decomposition and tool sequencing (e.g., ReAct)
│   ├── mal/                          # Model Abstraction Layer - wrappers for LLMs (OpenAI, HF, etc.)
│   ├── memory/                       # Vector stores, retrievers, summarizers, and embedders
│   ├── action/                       # Tool execution modules and tool registries
│   │   └── tools/                    # Tool implementations
│   │       └── builtin_tools/        # Built-in tools like calculator, weather, etc.
│   └── agent/                        # Agent orchestration logic and control loops
│
├── perception/                       # Optional raw perception modules or shared components
├── communication/                    # Optional shared communication utilities
├── mal/                              # Optional shared model adapters outside module scope
├── action/                           # Optional shared toolsets outside module scope
│   └── tools/
│       └── builtin_tools/
├── reasoning/                        # Legacy or experimental planning systems (e.g., Plan-and-Execute)
├── agent/                            # Legacy or experimental agent scaffolds
├── learning/                         # Shared model-loading logic
├── security/                         # Shared validation logic
├── config/                           # YAML or JSON configuration and environment files
├── memory/                           # Shared memory components
│
├── core/                             # Core interfaces and foundational types
│   └── interfaces/                   # Abstract base classes for all modules
│
├── api.py                            # Centralized import hub for simplified usage
├── main.py                           # Entry-point demo runner
├── README.md                         # Project documentation
![image](https://github.com/user-attachments/assets/916b142d-83df-4879-b589-6ef8d690127d)


## **🤝 Contributing**

Contributions are welcome\! If you have ideas for new features, tools, or improvements, please feel free to open an issue or submit a pull request.
