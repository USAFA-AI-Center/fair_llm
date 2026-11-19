---
hide:
  - toc
---

<!-- guide: intro "Introduction"; ch01 "Introducing fairlib", "The Anatomy of a fairlib Agent"; install facts from pyproject.toml -->

# fairlib

fairlib is a modular Python framework for building agentic applications.
An agent wraps a language model in software structure.
That structure includes an execution loop, tool selection, memory and prompt composition.
The model supplies reasoning ability, and the surrounding software supplies discipline.

fairlib comes from the Falcon AI Research Lab (FAIR).
The same agent can run on OpenAI, Anthropic, Gemini, Ollama and Hugging Face models.
You add tools, write your own planner or change model providers without rewriting the rest.

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } __Get started__

    ---

    Install the package, run a first agent and set your provider keys.

    [:octicons-arrow-right-24: Install](get-started/install.md)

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
[Install](get-started/install.md) lists every extra, the git clone with the demos, and the settings file.
The [Quickstart](get-started/first-agent.md) builds the smallest agent.
[Provider keys](get-started/provider-keys.md) sets the keys and picks the model.
