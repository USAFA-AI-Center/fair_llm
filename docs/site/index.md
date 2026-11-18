---
hide:
  - toc
---

<!-- guide: intro "Introduction: From Language Models to Autonomous Agents"; ch01 "Introducing the FAIR Framework", "The Anatomy of a FAIR Agent"; install facts from pyproject.toml -->

# fairlib

fairlib is a modular Python framework for building agentic applications.
An agent wraps a language model in software structure.
That structure includes an execution loop, tool selection, memory and prompt composition.
The model supplies reasoning ability, and the surrounding software supplies discipline.

FAIR stands for Flexible, Agnostic, Interoperable, Reasoning.
The same agent can run on OpenAI, Anthropic, Ollama, Hugging Face models and other adapters.
You add tools, swap planners or change model providers without rewriting the rest.

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } __Get started__

    ---

    Install the package and run a first agent.

    [:octicons-arrow-right-24: Get started](get-started/install.md)

-   :material-sync:{ .lg .middle } __Concepts__

    ---

    Follow one request through the agent loop: plan, act, observe, repeat.

    [:octicons-arrow-right-24: The agent loop](concepts/agent-loop.md)

-   :material-wrench-outline:{ .lg .middle } __How-to guides__

    ---

    Short recipes for one task each.

    [:octicons-arrow-right-24: How-to guides](how-to/index.md)

-   :material-school-outline:{ .lg .middle } __Tutorials__

    ---

    Read a complete demo and the ideas behind it.

    [:octicons-arrow-right-24: Your first agent](tutorials/first-agent.md)

-   :material-code-braces:{ .lg .middle } __API reference__

    ---

    The contracts you implement, rendered from their docstrings.

    [:octicons-arrow-right-24: API reference](reference/agent-and-planner.md)

</div>

## Install

The package is published as `fair-llm` and imported as `fairlib`.
It needs Python 3.11 or later.

=== "Base"

    ```bash
    pip install fair-llm
    ```

    The base install adds three packages: `httpx`, `pydantic` and `pyyaml`.

=== "With a provider"

    ```bash
    pip install "fair-llm[openai]"
    ```

    Each provider SDK is an extra: `openai`, `anthropic` and `gemini`.
    The `local` extra runs Hugging Face models on your own hardware.

=== "Everything"

    ```bash
    pip install "fair-llm[all]"
    ```

    The `all` extra installs every provider and feature extra.

Extras combine, as in `pip install "fair-llm[openai,rag]"`.
The other extras are `grammar`, `rag`, `documents`, `mcp` and `math`.
