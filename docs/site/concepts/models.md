<!-- guide: ch01 "The FAIR Agentic Framework Explained", section "The Anatomy of a fairlib Agent"; ch05 "Core Framework Modules (A Deep Dive)", sections "The Architectural Heart: core/interfaces/", "The Gateway to the World: The Model Abstraction Layer (modules/mal/)" -->

# Models

fairlib reaches every language model through one layer: the Model Abstraction Layer (MAL), in `modules/mal/`.
Each provider sits behind an adapter, and a `ChatModel` drives the adapter.
This page covers that split, the shipped adapters, what an adapter declares, and how to write your own.

## The idea

An adapter implements `AbstractModelAdapter`.
It turns a request into its provider's payload.
It also makes the one transport call.
A `ChatModel` wraps one adapter and does the rest:

```python
from fairlib import ChatModel, OpenAIAdapter

llm = ChatModel(OpenAIAdapter(model_name="gpt-4o"))
```

Agents, planners, compactors, grading tools and worker managers take that `ChatModel`.
Each refuses a bare adapter with a `ConfigurationError` that says to wrap it.

## Why it matters

No module outside `modules/mal/` knows which provider is in use.
`ReActPlanner` does not know whether it talks to OpenAI or a local Hugging Face model.
It only knows a `ChatModel`.

Every `ChatModel` exposes the same `ainvoke` and `astream` methods.
So changing the adapter changes no planner, agent or tool code.

## A small example

To move an agent to a model served by Ollama, change the import and the line that builds the model:

```python
from fairlib import ChatModel, OllamaAdapter

llm = ChatModel(OllamaAdapter(model_name="llama3"))  # (1)!
```

1.  The rest of the agent stays as it was.
    The [Provider keys](../get-started/provider-keys.md) page sets the keys a hosted provider needs.

`ChatModel` owns the call's deadline and its resends:

```python
llm = ChatModel(adapter, timeout=30, max_retries=2)
```

`timeout` sets a call's deadline in seconds.
`max_retries` sets how many times a retryable failure is resent.
Generation defaults go in the `options` mapping, whatever the adapter.

## The full picture

### The shipped adapters

| Adapter | What it reaches |
|---|---|
| `OpenAIAdapter` | OpenAI's chat completion API. |
| `AnthropicAdapter` | Anthropic's Claude models. |
| `GeminiAdapter` | Google's Gemini models. |
| `HuggingFaceAdapter` | A model run locally through the Transformers library. It needs Transformers v5. |
| `OllamaAdapter` | A model served by a local Ollama server. |
| `LoadBalancerAdapter` | A `vllm_load_manager` service, which spreads requests across one or more GPU nodes. |

The first five are provider adapters.
`LoadBalancerAdapter` fits a lab or classroom where many agents or users share one inference backend.
It talks to the load manager directly and wraps no other adapter.

### What an adapter declares

An adapter declares what its model can do in a `ModelCapabilities` record.
A higher layer branches on that record, never on the provider.
The record states, among other things:

- `streaming`: whether `astream` delivers the reply as it is generated;
- `tool_calling`: whether the provider takes native tool definitions;
- `max_context_window`: the model's context length in tokens, or `None`;
- `generation_options`: the provider-neutral option names the adapter carries.

A model declares `response_schema` in `generation_options` only when it constrains its reply to a schema.
The [Planner](planner.md#constrained-decoding) page shows how the planner uses that declaration.

??? note "Why the adapter holds no retry"
    An adapter holds no deadline, breaker or resend, because `ChatModel` owns all three.
    A resend publishes `ModelRetryEvent`.
    The `breaker` settings turn on the circuit breaker, and a change of its state publishes `BreakerStateChangeEvent`.
    So every adapter gets the same deadline, breaker and resends.

### Models from settings

`ModelManager.get_model` builds the `ChatModel` that a row of the `models` settings names.
It builds the model on the first call for that row and keeps it.
A later call for the same row returns the same `ChatModel`.

```python
from fairlib import ModelManager

manager = ModelManager()
llm = manager.get_model()  # (1)!
llm = manager.get_model("anthropic_claude")  # (2)!
```

1.  With no name, the row is `default_model` from `settings.yml`.
2.  A row of the `models` section of `settings.yml`.

The manager hands a row's kwargs `timeout` and `max_retries` to the `ChatModel` it builds.
A row that sets neither takes `llm.timeout` and `llm.max_retries` from the settings.

### Write your own adapter

An adapter for a new provider implements `AbstractModelAdapter`, from `core/interfaces/model_adapter.py`.
It has six abstract methods:

```python
from fairlib import AbstractModelAdapter


class MyAdapter(AbstractModelAdapter):
    def __init__(self, model_name, **kwargs):  # (1)!
        ...

    def prepare(self, request, *, stream):  # (2)!
        ...

    async def generate(self, payload):  # (3)!
        ...

    def get_model_capabilities(self):  # (4)!
        ...

    def describe_config(self):  # (5)!
        ...

    def network_egress(self):  # (6)!
        ...

    def estimate_token_count(self, text):  # (7)!
        ...
```

1.  `ModelManager` builds the adapter with a row's `model_name` and its kwargs, by keyword.
2.  Turns a `ModelRequest` into the provider's payload.
3.  Makes the one transport call and yields what comes back as events.
4.  Returns the `ModelCapabilities` record.
5.  Returns a `ModelDescription` of the adapter's configuration.
6.  Returns the `(host, port)` targets the adapter connects to.
7.  Estimates the tokens in a text.

Pass the adapter to `ChatModel`, as with a shipped one.
To name it from a settings row, give `ModelManager` a provider name for it:

```python
manager = ModelManager(providers={"mine": MyAdapter})
llm = manager.get_model("my_alias")  # (1)!
```

1.  The `my_alias` row of the settings says `provider: mine`.

The docstrings of `AbstractModelAdapter` state the full contract.
Prove an adapter with `check_conformance(ModelAdapterCase(...))` from `fairlib.conformance` before an agent runs on it.
