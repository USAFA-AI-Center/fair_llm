# FAIR-LLM: Flexible, Agnostic, and Interoperable Reasoning Framework

A lightweight, modular framework for building callable, agentic, RAG-enabled systems using LLMs and multimodal models. This system prioritizes flexibility, composability, and ease of extension.

---

## 🧠 What It Offers

- 📦 Modular components for tools, memory, planning, LLMs, etc.
- 🧠 RAG (retrieval-augmented generation) pipeline support
- 🔌 Tool calling and orchestration
- 🔐 Secure sandboxed execution (plug-in ready)
- ⚙️ Local model adapters (e.g., HuggingFace Mixtral/Mistral)
- 👁 Perception and planning modules for full agent flow
- ✅ Clean interfaces for easy extension and testing

---

## 📁 Folder Structure

```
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
```

---

## 🚀 Getting Started

1. **Install dependencies:**

```bash
pip install -r requirements.txt  # if defined
```

2. **Run the demo:**

```bash
python3 main.py
```

3. **Try it out:**

Type natural language requests like:

```
What's 2 + 2 * 3?
```

And the system will parse, optionally call the `calculator` tool, and respond.

---

## 🧩 Modifying or Extending

- Create your own tools and register them with `InMemoryToolRegistry`.
- Swap the `DummyChatModel` for `HFChatModel` (Mistral or Mixtral).
- Add more perception or planning strategies via the `core/interfaces`.

---

## 🛠 Future Improvements

- Plug-in security validators for sandboxed tool exec
- Built-in support for popular RAG systems (LangChain, LlamaIndex)
- WebSocket or REST API server for runtime inference
- CLI tooling and config loaders

---

Crafted to help engineers build powerful AI systems — without vendor lock-in.
