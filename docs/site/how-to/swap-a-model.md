<!-- guide: ch05 "Core Framework Modules (A Deep Dive)", section "The Gateway to the World: The Model Abstraction Layer (modules/mal/)"; ch01 "The FAIR Agentic Framework Explained", section "The Anatomy of a fairlib Agent" -->

# How to swap a model

Swap the model when you move an agent from a local GPU to a hosted provider, or the other way round.
Only the line that builds the `ChatModel` changes.
The planner, the tools and the agent stay as they are.

## 1. Install the provider's extra

Each hosted provider needs its extra, and a local Hugging Face model needs `local`.
Ollama and the load balancer need no extra.

```bash
pip install "fair-llm[anthropic]"
```

The [Install](../get-started/install.md#choose-extras) page lists the extras.
A hosted provider also needs its key in the environment.
The [Provider keys](../get-started/provider-keys.md) page names each variable.

## 2. Change the line that builds the model

Every adapter goes inside a `ChatModel`:

=== "Hugging Face"

    ```python
    from fairlib import ChatModel, HuggingFaceAdapter

    llm = ChatModel(HuggingFaceAdapter("qwen25-7b", do_sample=False))
    ```

    The model runs on your own GPU, through the `local` extra.

=== "Ollama"

    ```python
    from fairlib import ChatModel, OllamaAdapter

    llm = ChatModel(OllamaAdapter("qwen2.5:7b"))
    ```

    The model is served by an Ollama server on `localhost:11434`.

=== "OpenAI"

    ```python
    from fairlib import ChatModel, OpenAIAdapter

    llm = ChatModel(OpenAIAdapter(model_name="gpt-4o"))
    ```

=== "Anthropic"

    ```python
    from fairlib import AnthropicAdapter, ChatModel

    llm = ChatModel(AnthropicAdapter(model_name="claude-opus-4-8"))
    ```

=== "Gemini"

    ```python
    from fairlib import ChatModel, GeminiAdapter

    llm = ChatModel(GeminiAdapter(model_name="gemini-3.6-flash"))
    ```

=== "Load balancer"

    ```python
    from fairlib import ChatModel, LoadBalancerAdapter

    llm = ChatModel(LoadBalancerAdapter("localhost", "mistralai/Mistral-7B-Instruct-v0.3"))
    ```

    A `vllm_load_manager` on port 8123 spreads the requests across its GPU nodes.

The hosted adapters take the model as `model_name=`.
Their first argument is the API key.

Pass the new `llm` wherever the old one went.
Agents and planners refuse a bare adapter with a `ConfigurationError` that says to wrap it.

## 3. Or name the model in settings

To change models without touching code, name each model in the `models` block of `settings.yml`.
Then ask `ModelManager` for it:

```python
from fairlib import ModelManager

llm = ModelManager().get_model("anthropic_claude")
```

[Name a model in settings](../get-started/provider-keys.md#name-a-model-in-settings) shows a settings row.

## 4. Check what the new model declares

Models differ in what they can do.
Each adapter declares it in a `ModelCapabilities` record:

```python
print(llm.get_model_capabilities())
```

Compare `generation_options`, `input_media`, `max_context_window` and `streaming` between the old model and the new one.

Branch on this record, never on the provider.
A request for an option or a media type the model does not declare is refused with `ConfigurationError`.

## The result

The agent runs on the new model with no other change.
Every `ChatModel` has the same `ainvoke` and `astream`, so no planner, agent or tool code knows which provider answers.

## See also

- Concept: [Models](../concepts/models.md), including how to write your own adapter.
- Demos in `demos/models/`:
    - one per adapter, such as [`demo_anthropic_adapter.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_anthropic_adapter.py) and [`demo_ollama_adapter.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_ollama_adapter.py);
    - [`demo_model_manager.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_model_manager.py): models by role, chosen by a settings file;
    - [`demo_model_capabilities.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_model_capabilities.py): branch on what each model declares;
    - [`demo_request_shape_across_routes.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_request_shape_across_routes.py): the same agent on three providers, with the request each one receives.
- Guide: chapter "Core Framework Modules (A Deep Dive)", section "The Gateway to the World: The Model Abstraction Layer (modules/mal/)".
