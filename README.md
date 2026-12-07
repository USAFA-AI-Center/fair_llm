# fairlib

fairlib is a Python library for building AI agents. An agent is a language model in a loop: it plans a step, calls a tool, reads the result and decides again. fairlib comes from the USAFA AI Center's Falcon AI Research (FAIR) Lab. The package on PyPI is `fair-llm`, and the import name is `fairlib`.

## Design ideas

fairlib's design rests on four ideas:

- Modular parts. Components are meant to be recombined. You can add tools, write your own planner, change model providers or change memory behavior without rewriting the rest of the agent.
- No vendor lock-in. The Model Abstraction Layer (MAL) puts each model provider behind an adapter. The rest of fairlib talks only to a `ChatModel`, so the same agent runs on OpenAI, Anthropic, Gemini, Ollama and Hugging Face models.
- Shared interfaces. Every part you can replace has an interface in `fairlib/core/interfaces/`. You extend fairlib by implementing one, and the parts pass shared message types between them.
- Explicit reasoning. The agent runs a ReAct loop: the planner chooses a step, a tool runs, and the planner reads the result before it chooses the next step.

## What fairlib includes

- The agent loop. `SimpleAgent` runs a `ReActPlanner` over a `ChatModel`, a `ToolRegistry` and a `ToolExecutor`. The planner reads one JSON object per reply by default (`ReplyFormat.JSON_ACTION`). `ReplyFormat.KEY_VALUE` asks for `Thought:`, `Action:`, `tool_name:` and `tool_input:` lines instead, for a small model that struggles with strict JSON.
- Model adapters. `OpenAIAdapter`, `AnthropicAdapter`, `GeminiAdapter`, `HuggingFaceAdapter`, `OllamaAdapter` and `LoadBalancerAdapter` (for a vLLM load manager). Each one runs under a `ChatModel`.
- Typed tools. A tool declares Pydantic input and output schemas. The executor validates every input against the input schema, and the tool catalog the model reads is generated from the schemas.
- Multi-agent teams. `WorkerAgentTool` wraps an agent as a tool. `build_worker_manager` builds a manager agent that can delegate independent subtasks to its workers in one turn.
- Retrieval-augmented generation (RAG). Document processing and chunking, `SentenceTransformerEmbedder`, the `FaissVectorStore` and `ChromaDBVectorStore` backends, and `RAGQueryTool`, which gives an agent a retriever. `CitationVerifier` checks the citations in an answer.
- MCP. `MCPToolSource` gives a `ToolRegistry` the tools of a Model Context Protocol server, over stdio, SSE or Streamable HTTP. `MCPServer` serves your own tools.
- Memory. The session log keeps the conversation. A compactor (`WindowCompactor`, `SummarizingCompactor`) bounds what the model reads, and a pinned message survives compaction verbatim. `VectorLongTermMemory` keeps messages across sessions, in any vector store.
- Events. Every agent step publishes typed events on the agent's event bus, `agent.events`. With streaming on, the tokens of each model call arrive as events too.
- Reliability. `agent.arun` takes a validator, an action verifier and lifecycle hooks. A loop guard notices a repeated call. Every failure out of `arun` is a typed `FairlibError`.
- Security. `SecurityManager` screens tool input, enforces opt-in capability grants and an egress allowlist, runs your authorizers, and runs tools in bounded or isolated child processes. See the Security section below.
- Evaluation. `arun_cell` runs your agent on your own tasks and writes the evidence of each run. See the Evaluate your agent section below.
- Persistence. `save_agent_config` writes an agent's configuration to a file, and `load_agent` builds the agent back from it.

## Getting started

### 1\. Prerequisites

- Python 3.11, 3.12, 3.13 or 3.14

### 2\. Installation

Use a virtual environment.

#### Use fairlib in a project

The base install is what fairlib's core imports: `httpx`, `pydantic` and `pyyaml`. It runs the agent loop, the planner, the security manager and every shipped tool except two: `AdvancedCalculusTool` needs the `math` extra, and `CodeExecutionTool` needs the `code` extra. Of the model adapters, it runs `OllamaAdapter` and `LoadBalancerAdapter`. Every other backend is an extra. A feature whose extra is not installed raises `MissingExtraError` when it is imported or constructed. The error's `extra` field names the extra to install. `CodeExecutionTool` is the exception: it builds without pytest, and its first call raises `ConfigurationError` naming `pip install "fair-llm[code]"`.

```bash
pip install fair-llm                  # the base: Ollama, the load balancer, the agent loop
pip install "fair-llm[openai]"        # + OpenAIAdapter
pip install "fair-llm[anthropic]"     # + AnthropicAdapter
pip install "fair-llm[gemini]"        # + GeminiAdapter
pip install "fair-llm[local]"         # + HuggingFaceAdapter (local models)
pip install "fair-llm[grammar]"       # + constrained decoding for local models
pip install "fair-llm[rag]"           # + Chroma and FAISS stores, sentence-transformers
pip install "fair-llm[documents]"     # + DocumentProcessor (PDF, Office, OCR)
pip install "fair-llm[mcp]"           # + Model Context Protocol client and server
pip install "fair-llm[math]"          # + AdvancedCalculusTool
pip install "fair-llm[code]"          # + CodeExecutionTool (pytest)
pip install "fair-llm[all]"           # every extra above
```

Extras combine: `pip install "fair-llm[openai,rag]"`. Importing a name needs only that name's extra. `from fairlib import *` imports every name, so it needs `fair-llm[all]`.

| Extra | Installs | For |
|-------|----------|-----|
| `openai` | openai | `OpenAIAdapter` |
| `anthropic` | anthropic | `AnthropicAdapter` |
| `gemini` | google-genai | `GeminiAdapter` |
| `local` | torch, transformers, accelerate, packaging | `HuggingFaceAdapter` |
| `huggingface` | the `local` extra | another name for `local` |
| `grammar` | the `local` extra and xgrammar | constrained decoding on `HuggingFaceAdapter` |
| `rag` | chromadb, faiss-cpu, numpy, sentence-transformers | `ChromaDBVectorStore`, `FaissVectorStore`, `SentenceTransformerEmbedder`, `CrossEncoderRerankingRetriever` |
| `documents` | pdfplumber, pdf2image, pytesseract, pillow, python-docx, python-pptx, pandas, openpyxl | `DocumentProcessor` |
| `mcp` | mcp | `MCPToolSource`, `MCPServer` |
| `math` | sympy | `AdvancedCalculusTool` |
| `code` | pytest | `CodeExecutionTool` |
| `all` | every extra above | everything |

Dependencies are version ranges, not pins, so fair-llm installs beside the versions your project already uses. Your own lock file pins the environment. The versioning policy is docs/VERSIONING.md in the source distribution. It says what the 1.x releases keep stable and how a deprecation is announced.

OCR in `DocumentProcessor` also needs the `poppler` and `tesseract` system programs. pip cannot install them. Install them with the system package manager, for example `apt install poppler-utils tesseract-ocr`. OCR is off by default. Turn it on with `enable_ocr` under `rag_system.document_processing` in the settings file.

#### Develop fairlib

To change fairlib itself, install a checkout of the source in editable mode, so your edits under `fairlib/` take effect without a reinstall. This command installs the locked environment CI uses, with every extra and the test tools:

```bash
cd fair_llm
uv sync --frozen --extra all --extra test   # the versions in uv.lock, into .venv
```

Or install the declared ranges with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,test]"
```

`pyproject.toml` declares the ranges, and `uv.lock` holds the resolved environment. `make requirements` generates `requirements.txt` from `uv.lock`; never edit that file by hand.

#### Install troubleshooting

If `import fairlib` fails or imports an unexpected API, check which distribution you installed:

```bash
pip show fair-llm    # must show Name: fair-llm and your pinned version
python -c "import fairlib; print(fairlib.__version__)"
```

- `pip install fairlib` installs an unrelated project. This library is `fair-llm`.
- A feature raises `MissingExtraError`: install the extra its `extra` field names, for example `pip install "fair-llm[rag]"`.

### 3\. Configuration

fairlib reads its settings from one YAML file, `settings.yml` in `fairlib/config/`. The file names your models and sets the limits, the security policy and the RAG paths. It is loaded with `yaml.safe_load` into the `settings` object.

- To use a file of your own, point the `FAIR_LLM_SETTINGS` environment variable at it, or call `configure_settings(path=...)`. Whoever controls the process environment controls which file is loaded, security settings included.
- A hosted provider's adapter reads its key from an environment variable: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` (or else `GOOGLE_API_KEY`). Keep keys out of scripts and settings files.
- To change a few settings for one block of code, such as a test, wrap the block in `settings_overlay({"limits.orchestration.max_attempts": 3})`. The values are validated, applied for the block, and restored when it ends.

### 4\. Run your first agent

This agent answers a question with a calculator tool. It needs the `openai` extra and `OPENAI_API_KEY`. Save it as `main.py`:

```python
import asyncio

from fairlib import (
    ChatModel,
    OpenAIAdapter,
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolRegistry,
)


async def main() -> None:
    llm = ChatModel(OpenAIAdapter(model_name="gpt-4o"))

    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())

    planner = ReActPlanner(llm, registry)
    # The agent builds its executor from the planner's registry.
    agent = SimpleAgent(llm=llm, planner=planner)

    answer = await agent.arun("What is (100 + 50) / 25?")
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
```

Run it with `python main.py`. Only the import and the model line name a provider. Import `OllamaAdapter` instead, and `ChatModel(OllamaAdapter("qwen2.5:7b"))` runs the same agent on a local Ollama server with the base install.

## Documentation

The guide is the PDF docs/A Guide to the FAIR Agentic Framework.pdf in the repository. Its LaTeX source is in docs/latex/, and the documentation site's source is in docs/site/. None of them is in the source distribution. To build the site in a checkout, run `pip install -e ".[docs]"` and then `mkdocs build --strict`. The release notes are docs/CHANGELOG.md in the source distribution.

## Evaluate your agent

An evaluation runs your agent on tasks you declare and records what happened. You write an `AgentBuilder`: an async function of `(task, workspace)` that builds a new agent. Each task is a `TaskSpec` with the prompt the agent receives and a `Checker`. The checker is an async function that reads a `CheckContext` after the run and returns a `CheckResult`. The agent never sees it.

`arun_cell` builds a new agent for every run of a task and writes the evidence (`tasks.jsonl`, `calls.jsonl` and `cell.json`) under `out_dir/<label>/rep1`. `write_report(out_dir)` writes `SUMMARY.md`, one row per label and condition. A variant is a second builder, or a `settings_overlay` around the call. The example runs a Hugging Face model with constrained decoding, so it needs the `grammar` extra and a GPU.

```python
import asyncio
from pathlib import Path

from fairlib import (
    AbstractAgent,
    AgentBuilder,
    ChatModel,
    CheckContext,
    CheckResult,
    HuggingFaceAdapter,
    ReActPlanner,
    SimpleAgent,
    SimpleCalculatorTool,
    TaskSpec,
    ToolRegistry,
    arun_cell,
    settings_overlay,
    write_report,
)


async def change_is_correct(context: CheckContext) -> CheckResult:
    return CheckResult(passed="49" in context.answer)


def calculator_agents(llm: ChatModel) -> AgentBuilder:
    async def build(task: TaskSpec, workspace: Path) -> AbstractAgent:
        registry = ToolRegistry()
        registry.register_tool(SimpleCalculatorTool())
        return SimpleAgent(llm=llm, planner=ReActPlanner(llm, registry))

    return build


async def main() -> None:
    llm = ChatModel(
        HuggingFaceAdapter("qwen25-7b", do_sample=False), options={"max_tokens": 512}
    )
    prompt = (
        "A notebook costs 3 dollars and a pen costs 1 dollar. "
        "How much change do you get from 60 dollars after buying 3 notebooks and 2 pens?"
    )
    tasks = [TaskSpec(task_id="change", prompt=prompt, check=change_is_correct)]
    out = Path("evaluation_out")
    cell = await arun_cell(
        calculator_agents(llm), tasks, out_dir=out, label="calculator"
    )
    with settings_overlay({"planner.constrained_decoding": False}):
        await arun_cell(calculator_agents(llm), tasks, out_dir=out, label="text-path")
    print(cell.successes, "of", len(cell.tasks), "tasks passed")
    print("evidence in", cell.directory)
    write_report(out)


if __name__ == "__main__":
    asyncio.run(main())
```

## Security

A `SecurityManager` takes part in every tool call when you pass it to the `ToolExecutor`: `ToolExecutor(registry, SecurityManager(LocalWorkspace()))`. Without one, nothing is screened, and a tool that must run in a child process is refused. The manager's first argument is a workspace: the backend its child processes run on. `LocalWorkspace` runs them on this host.

- Capability grants are opt-in. By default a security manager has no capability bag and enforces no grants. A `CapabilityBag` denies every tool, path, host and model it does not grant, so `CapabilityBag()` denies all of them. Pass one as `SecurityManager(..., capability_bag=bag)`. Or list the grants under `security.grants` in the settings file and build the manager with `SecurityManager.from_settings(settings, LocalWorkspace())`. In the settings file, `grants: {}` is the deny-all bag. The shipped value is `grants: null`, which enforces no grants. This default holds for every 1.x release.
- The egress allowlist (`security.allowed_egress`, or `SecurityManager(..., allowed_egress=...)`) checks the network targets a tool declares in `network_egress`. It is not a network sandbox: a destination a tool takes from its input is checked only when the tool calls `context.security.check_egress(host, port)` before it connects.
- An input screen judges each tool input. With none passed, the manager uses `default_input_screen`. A screen you pass as `SecurityManager(..., input_screen=screen)` also judges each user turn and each tool result.
- An `Authorizer` decides each tool call: `Allow`, `Deny` or `Ask`. Pass authorizers as `SecurityManager(..., authorizers=[...])`, or as `agent.arun(goal, authorizers=[...])` for one run. A `Deny` is final. An `Ask` waits for a person's answer. When no one can answer, `arun` returns a `NeedsInput`, and a later `arun(ResumeInput(...))` continues the run.
- A tool declares where it runs. `IsolationLevel.BOUNDED` runs it in a child process held to the `limits.compute` bounds. When every bound is 0, as it is by default, it runs in the agent's process. A bounded child runs as the same user, so it is a resource bound, never a sandbox. `IsolationLevel.ISOLATED` runs it in a confined child that writes only its own working directory and opens no network socket. On `LocalWorkspace` the isolated level needs Linux x86_64 with Landlock ABI 4 or later (kernel 6.7 and later) and seccomp.
- Model-written code runs only at the isolated level, through `RunPythonTool`, `CodeExecutionTool` or `ShellTool`. Under a security manager whose workspace cannot reach that level, a run that registers one of them ends with `SandboxUnavailableError` before any model call. It never runs at a weaker level.

docs/SECURITY.md shows a secure agent configuration. docs/THREAT_MODEL.md is the threat model. docs/design/0001-capability-enforcement-default.md records why grants are opt-in. All three are in the source distribution.

## Learn with demos

The demos are in 17 topic folders under demos/ in the repository, not in the source distribution. Start with demos/getting_started. Each demo's docstring names the extras and the model it needs, and the command that runs it. The site's Tutorials tab walks the folders in the guide's learning order.

## Folder Structure

```
fair_llm/
|-- fairlib/
|   |-- __init__.py      (the public API)
|   |-- config/          (settings.yml)
|   |-- conformance/     (one conformance suite per interface)
|   |-- core/            (the public types, errors and events, and the classes that drive the interfaces)
|   |   `-- interfaces/  (the contracts you implement)
|   |-- evaluation/      (arun_cell, write_report, the load evaluation and the evaluation command line)
|   |-- modules/         (the shipped implementations, one package per capability)
|   |   |-- action/      (the shipped tools)
|   |   |-- agent/       (SimpleAgent, workers as tools, the agent factory)
|   |   |-- communication/  (InMemoryCommunicator)
|   |   |-- mal/         (the model adapters)
|   |   |-- mcp/         (the MCP client and server)
|   |   |-- memory/      (compactors, long-term memory, vector stores, retrievers)
|   |   |-- orchestration/  (JobRunner, FileJobStore)
|   |   |-- planning/    (ReActPlanner)
|   |   `-- security/    (LocalWorkspace, its child runner and the child's confinement)
|   `-- utils/           (chunking, document processing, the response pool)
|-- demos/               (one folder per topic)
|-- docs/
|   |-- A Guide to the FAIR Agentic Framework.pdf
|   |-- Agentic System Design Blueprint.pdf
|   |-- CHANGELOG.md
|   |-- QA_AND_DEPENDENCIES.md
|   |-- SECURITY.md
|   |-- THREAT_MODEL.md
|   |-- VERSIONING.md
|   |-- design/          (the design records)
|   |-- latex/           (the guide's source)
|   `-- site/            (the documentation site's pages)
|-- tests/
|-- CODE_OF_CONDUCT.md
|-- CONTRIBUTING.md
|-- LICENSE.md
|-- Makefile
|-- mkdocs.yml
|-- pyproject.toml
|-- README.md
|-- requirements.txt
|-- SECURITY.md
`-- uv.lock
```

## Contact

Questions, security reports and code of conduct concerns go to austin.w@ardentinc.com. Report a suspected vulnerability privately to that address, never in a public issue. Include the fair-llm version, the Python version and platform, a description of the problem, and the smallest steps that reproduce it. SECURITY.md in the source distribution has the full policy.

## Contributing

Contributions are welcome. CONTRIBUTING.md in the source distribution says how a change is designed (interface first). It holds the per-PR design checklist and the conformance suite each new implementation passes. It names the checks you run (`make qa-fast`, `make qa`) and the ones the maintainer runs. It also says how to sign off your commits. Everyone taking part follows the code of conduct, CODE_OF_CONDUCT.md (Contributor Covenant 2.1). docs/QA_AND_DEPENDENCIES.md describes the gates, the coverage floor and the dependency-update policy. It is also in the source distribution.
