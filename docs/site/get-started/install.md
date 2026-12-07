<!-- guide: ch12 "Installing fairlib and Running the Demos", sections "The Package and Its Demos", "Recommended Environment Setup", "A Practical Python Recommendation", "Framework-Only Installation", "Optional Extras", "Full Demo Environment Setup", "Settings, Environment Variables and Credentials", "What Each Demo Family Needs"; ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems" (enable_ocr is off by default); extras from pyproject.toml; MissingExtraError from fairlib/core/optional_deps.py; settings paths from fairlib/config/settings.yml -->

# Install

This page sets up a clean environment for fairlib.
It covers the package, its extras, the demos and the settings file.

## The idea

Three names are related, but they are not the same thing.

- The installable package is `fair-llm` on PyPI.
- The import name is `fairlib`. Your code starts with `import fairlib`, or imports the names it needs from it.
- The demos live in the `demos/` folder of the repository. The PyPI package holds only `fairlib`, so you get the demos by cloning the repository.

!!! warning "Never `pip install fairlib`"
    A different PyPI project is named `fairlib`.
    It is not this framework.

## Why it matters

A dedicated virtual environment keeps fairlib's packages apart from everything else on your machine.
Do not try to repair a crowded global Python installation.

Readers often confuse an installation problem with a credential problem.
They are different.
A script can import cleanly and still fail at runtime because its model backend or service is not configured.
This page covers the installation.
[Provider keys](provider-keys.md) covers the credentials.

## Install fairlib

fairlib requires Python 3.11 or later.
Its tests run on Python 3.11, 3.12, 3.13 and 3.14.

Choose one of two installs.
The pip install gives you the framework only.
The git clone gives you the demos beside the framework source they teach.

=== "pip"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install fair-llm
    ```

    The base install is small: `httpx`, `pydantic` and `pyyaml`.
    It runs the agent loop, the planner, the security manager and every shipped tool except two: `AdvancedCalculusTool` needs the `math` extra, and `CodeExecutionTool` needs the `code` extra.
    Of the model adapters, it runs `OllamaAdapter` and `LoadBalancerAdapter`.
    Every other backend is an optional extra.

=== "git clone"

    ```bash
    git clone https://github.com/USAFA-AI-Center/fair_llm.git
    cd fair_llm
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -e ".[all,test]"
    ```

    The `-e` flag installs fairlib in editable mode.
    An edit under `fairlib/` takes effect at once.
    With every extra present, a demo does not fail on a missing Python package.

!!! note "On Windows"
    The activation step changes.
    Create the environment with `python -m venv .venv`.
    Activate it with `.venv\Scripts\activate`.

## Choose extras

Each extra adds the packages for one family of features.
Name the extras you need in brackets:

=== "pip"

    ```bash
    pip install "fair-llm[local,rag]"
    ```

=== "git clone"

    ```bash
    pip install -e ".[local,rag]"
    ```

| Extra | What it adds | Main packages |
|---|---|---|
| `openai` | `OpenAIAdapter` | `openai` |
| `anthropic` | `AnthropicAdapter` | `anthropic` |
| `gemini` | `GeminiAdapter` | `google-genai` |
| `local` | `HuggingFaceAdapter` for local models | `torch`, `transformers`, `accelerate` |
| `huggingface` | Another name for `local` | the `local` packages |
| `grammar` | Constrained decoding for local models | `xgrammar`, with `local` |
| `rag` | `ChromaDBVectorStore`, `FaissVectorStore` and `SentenceTransformerEmbedder`; `sentence-transformers` also holds the `CrossEncoder` a re-ranker scores with | `chromadb`, `faiss-cpu`, `sentence-transformers` |
| `documents` | `DocumentProcessor` for PDF and Office files, and for image files when OCR is on | `pdfplumber`, `pdf2image`, `pytesseract`, `python-docx`, `python-pptx`, `openpyxl`, `pandas`, `pillow` |
| `mcp` | The Model Context Protocol client and server | `mcp` |
| `math` | `AdvancedCalculusTool` | `sympy` |
| `code` | `CodeExecutionTool` | `pytest` |
| `all` | Every extra above | |
| `test` | The test tools | `pytest` and the lint and type tools |
| `docs` | The tools that build this documentation site | `mkdocs`, `mkdocs-material`, `mkdocstrings`, `ruff` |

The `test` and `docs` extras are not part of `all`.
Name them beside it, as in `pip install -e ".[all,test,docs]"`.

### When an extra is missing

When a feature needs an extra you did not install, fairlib raises `MissingExtraError`.
The error names the extra to install.
`CodeExecutionTool` is the exception: it builds without pytest, and its first call raises `ConfigurationError` naming `pip install "fair-llm[code]"`.
For example, `OpenAIAdapter` without the `openai` extra raises:

```text
OpenAIAdapter requires the 'openai' optional dependency (openai is not installed). Install with: pip install 'fair-llm[openai]'
```

The error's `extra` field holds the extra's name, so code can route on the field instead of the message.

### System packages for OCR

`DocumentProcessor` reads text from images through OCR only when `enable_ocr` under `rag_system.document_processing` in `settings.yml` is on.
It is off by default.
OCR also needs the `poppler` and `tesseract` system programs, which pip cannot install.
Install both programs before you turn it on.

## Check the install

Open Python and import the public API:

```python
import fairlib
from fairlib import ChatModel, SimpleAgent, ToolRegistry

print("fairlib", fairlib.__version__)
```

It prints `fairlib 1.0.0`.
This does not prove that every demo's dependencies are present.
It confirms that the package is installed and that the `fairlib` import works.

## Settings

fairlib reads its settings from `settings.yml` in `fairlib/config/`.
It loads the file into `AppSettings`.
To use a file of your own, point the `FAIR_LLM_SETTINGS` environment variable at it:

```bash
export FAIR_LLM_SETTINGS=/path/to/my_settings.yml
```

The settings file names your models and holds the `api_keys` block.
[Provider keys](provider-keys.md) explains both.

## Get the demos

The demos come with the git clone.
They sit in 17 topic folders, from `getting_started` to `autograders`.

Every demo opens with a docstring of five parts:

- **Overview** says what the demo does.
- **Teaches** names the fairlib classes and calls it shows.
- **You will see** describes the output.
- **Prerequisites** names the extras to install, the hardware, any service or key, and the model.
- **Run** gives the command.

Read the docstring before you run a demo.
A demo runs from the repository root:

```bash
python demos/getting_started/demo_single_agent_calculator.py
```

??? note "What each demo family needs"
    The extras cover the Python packages.
    Many demos also need hardware or a service that no package provides.

    - **Local-model demos:** most demos run a Hugging Face model on a local GPU through the `local` extra. The calculator demo expects a GPU with about 16 GB. The model downloads on first use.
    - **Ollama demos:** these need an Ollama server on `localhost:11434` with the model pulled. The base install is enough on the Python side.
    - **RAG demos:** these need the `rag` extra, and usually `documents` and `local` as well.
    - **MCP demos:** these need the `mcp` extra. The search demos also need a running MCP search server and its API key.
    - **Load-balancer demos:** these need a running `vllm_load_manager` with at least one `vllm_load_node` serving the model.

## Next steps

- [Quickstart](first-agent.md) builds and runs the smallest agent.
- [Provider keys](provider-keys.md) sets the keys and picks the model.
