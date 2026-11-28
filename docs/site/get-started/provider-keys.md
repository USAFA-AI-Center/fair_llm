<!-- guide: ch12 "Installing fairlib and Running the Demos", sections "The Package and Its Demos", "Settings, Environment Variables and Credentials", "Three Good First Modifications"; ch05 "Core Framework Modules (A Deep Dive)", section "The Gateway to the World: The Model Abstraction Layer (modules/mal/)"; ch01 "The FAIR Agentic Framework Explained", section "The Anatomy of a fairlib Agent"; key names from fairlib/config/settings.yml and fairlib/core/config_schemas.py -->

# Provider keys

This page sets the keys a model backend needs and shows how an agent names its model.

## The idea

An agent reaches its model through a `ChatModel`.
The `ChatModel` drives one adapter, and the adapter names the model.
A hosted provider's adapter also needs that provider's key.
Keys and tokens come from the environment.

## Why it matters

Never write a key into a script.
A script with a key in it leaks the key to everyone who reads the script.

Each provider sits behind its adapter, and the rest of fairlib talks only to the `ChatModel`.
So you change the model backend without redesigning the agent.

## Set the keys

Each hosted provider's adapter reads its key from an environment variable:

| Provider | Adapter | Environment variable | Extra |
|---|---|---|---|
| OpenAI | `OpenAIAdapter` | `OPENAI_API_KEY` | `openai` |
| Anthropic | `AnthropicAdapter` | `ANTHROPIC_API_KEY` | `anthropic` |
| Google Gemini | `GeminiAdapter` | `GEMINI_API_KEY`, or else `GOOGLE_API_KEY` | `gemini` |
| Hugging Face | `HuggingFaceAdapter` | `HF_TOKEN`, only for a gated or private model | `local` |
| Ollama | `OllamaAdapter` | none | none |

Export the variable in the shell that runs your script:

=== "Linux and macOS"

    ```bash
    export OPENAI_API_KEY="your-key"
    ```

=== "Windows"

    ```powershell
    $env:OPENAI_API_KEY = "your-key"
    ```

For Hugging Face, you can log in once in place of setting `HF_TOKEN`:

```bash
hf auth login
```

`HuggingFaceAdapter` also takes an `auth_token` argument, but the demos rely on the environment.

!!! warning "fairlib does not read a `.env` file"
    fairlib reads the process environment.
    It does not read a `.env` file itself.
    Export the variables in your shell, or load the file into the environment before fairlib starts.

### The api_keys block

`settings.yml` also has an `api_keys` block:

```yaml
api_keys:
  openai_api_key: null
  anthropic_api_key: null
  gemini_api_key: null
```

Leave its entries null and keep keys in the environment.
When an entry is set, `ModelManager` passes it to the adapter it builds.
An adapter you build yourself reads its environment variable.

## Choose a model

The adapter's model name picks the model.
Only the import and the line that builds the model change from one backend to the next:

=== "Hugging Face"

    ```python
    from fairlib import ChatModel, HuggingFaceAdapter

    llm = ChatModel(HuggingFaceAdapter("qwen25-7b", do_sample=False))
    ```

    The model runs on your own GPU.
    `qwen25-7b` is a short name for the Hugging Face model `Qwen/Qwen2.5-7B-Instruct`.
    A full repository id works too.

=== "Ollama"

    ```python
    from fairlib import ChatModel, OllamaAdapter

    llm = ChatModel(OllamaAdapter("qwen2.5:7b"))
    ```

    The model is served by an Ollama server on `localhost:11434`.
    Pull the model on that server first.

=== "OpenAI"

    ```python
    from fairlib import ChatModel, OpenAIAdapter

    llm = ChatModel(OpenAIAdapter(model_name="gpt-4o"))
    ```

    Name the model with `model_name=`.
    The adapter's first argument is the API key.

Pass the `ChatModel` to the planner and the agent, as in the [Quickstart](first-agent.md).
Agents and planners refuse a bare adapter with a `ConfigurationError` that says to wrap it.

### Name a model in settings

The `models` block of `settings.yml` names models by alias.
Each row gives the provider and the provider's model name:

```yaml
models:
  openai_gpt4:
    provider: "openai"
    model_name: "gpt-4o"
    temperature: 0.7
    max_tokens: 2000

default_model: "openai_gpt4"
```

`ModelManager.get_model` builds the `ChatModel` that a row names:

```python
from fairlib import ModelManager

llm = ModelManager().get_model("openai_gpt4")
```

With no alias, `get_model` builds the row that `default_model` names.
To use a settings file of your own, point `FAIR_LLM_SETTINGS` at it, as [Install](install.md#settings) shows.

## Models for the demos

Most demos pick their model from the `FAIR_LLM_DEMO_MODEL` environment variable when it is set.
That is how you point a demo at a model your machine can hold.
Each demo's Prerequisites section names its default model.

```bash
FAIR_LLM_DEMO_MODEL=qwen25-14b python demos/getting_started/demo_single_agent_calculator.py
```

The value goes to the demo's own adapter.
So it must be a model name that adapter accepts.
