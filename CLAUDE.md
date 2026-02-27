# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FAIR-LLM is a Python framework for building vendor-agnostic agentic LLM applications. FAIR = Flexible, Agnostic, Interoperable, Reasoning. Developed by the USAFA Falcon AI Research Lab.

## Commands

```bash
# Install (editable with test deps)
pip install -e ".[test]"

# Run all tests
pytest

# Unit tests only (no GPU/API keys needed)
pytest tests/modules/mal/ \
  --ignore=tests/modules/mal/test_hf_regression.py \
  --ignore=tests/modules/mal/test_openai_regression.py \
  --ignore=tests/modules/mal/test_anthropic_regression.py \
  --ignore=tests/modules/mal/test_ollama_regression.py \
  --ignore=tests/modules/mal/test_load_balancer_regression.py

# Test a specific module
pytest tests/modules/memory/ -v
pytest tests/modules/planning/ -v
pytest tests/modules/action/ -v

# Build check (used by Jenkins CI)
python -m compileall -q fairlib/

# Run demos
python demos/demo_single_agent_calculator.py
python demos/demo_rag_from_documents.py
```

## Architecture

All components follow an interface-driven design: abstract base classes in `fairlib/core/interfaces/`, concrete implementations in `fairlib/modules/`.

### Model Abstraction Layer (MAL) — `fairlib/modules/mal/`
Every adapter implements `AbstractChatModel` from `core/interfaces/llm.py`:
- `OpenAIAdapter` — OpenAI API (GPT-4, GPT-3.5)
- `AnthropicAdapter` — Anthropic API (Claude)
- `HuggingFaceAdapter` — Local transformers (v4 & v5), supports quantization
- `OllamaAdapter` — Local LLMs via Ollama
- `LoadBalancerAdapter` — Distributed vLLM cluster, connects to vllm_load_manager REST API on port 8123

### Agent System — `fairlib/modules/agent/`
- `SimpleAgent` — Single-agent orchestration (planner + executor + memory loop)
- `HierarchicalAgentRunner` + `ManagerPlanner` — Multi-agent with manager-worker delegation

### Planning — `fairlib/modules/planning/`
- `ReActPlanner` — Structured JSON output for capable models (GPT-4, Claude)
- `SimpleReActPlanner` — Key-value format for smaller/local models
- Both implement `AbstractPlanner`; choose based on model capability

### Memory — `fairlib/modules/memory/`
- `WorkingMemory` — Short-term conversation history
- `SummarizingMemory` — Summarizes old messages to preserve context
- Vector stores: `ChromaDBVectorStore`, `InMemoryVectorStore`, FAISS-based
- `SentenceTransformerEmbedder` (multi-qa-mpnet) for embeddings
- `SimpleRetriever` with optional reranking

### Tools — `fairlib/modules/action/tools/`
All implement `AbstractTool`, registered via `ToolRegistry`. Includes: calculator, calculus, web search, weather, graphing, code execution, grading (essay + code), RAG knowledge base.

### MCP — `fairlib/modules/mcp/`
Model Context Protocol client (`MCPClient`, `MCPToolAdapter`) and server (`MCPServer`).

### Central API — `fairlib/__init__.py`
Uses lazy-loading for fast startup. Import everything from `fairlib` directly:
```python
from fairlib import SimpleAgent, OpenAIAdapter, ToolRegistry, WorkingMemory
```

### Configuration — `fairlib/config/settings.yml`
Copy from template, add API keys. Controls model selection, RAG settings, security, caching.

### Core Data Structures — `fairlib/core/`
- `message.py`: `Message`, `Thought`, `Action`, `Observation`, `FinalAnswer`
- `types.py`: `Document`, `FinalGrade`, `GradingCriterion`

## Coding Rules

- **fairlib must remain domain-agnostic.** Never hardcode application-specific names (agent names, tool names, topic strings, etc.) from downstream projects like fair_llm_tutor or fair_prompt_optimizer. If sanitization or filtering is needed, operate on fairlib's own protocol terms (e.g. `delegate`, `final_answer`, `tool_name`) or accept patterns via configuration — never pattern-match for specific end-user agents or domains.
- Always use the abstract interfaces when adding new components — never bypass the interface layer
- New MAL adapters must implement `AbstractChatModel` (invoke, ainvoke, stream, astream)
- New tools must implement `AbstractTool` and register with `ToolRegistry`
- Use `SimpleReActPlanner` for local/small models, `ReActPlanner` for GPT-4/Claude-class models
- Keep `fairlib/__init__.py` updated when adding new public classes (lazy-loading pattern)
- Configuration belongs in `fairlib/config/settings.yml`, not hardcoded
- Regression tests (files named `test_*_regression.py`) require GPU or API keys — keep them separate from unit tests
