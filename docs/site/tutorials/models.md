<!-- guide: ch05 "Core Framework Modules (A Deep Dive)", section "The Gateway to the World: The Model Abstraction Layer (modules/mal/)"; ch13 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "Model Abstraction and Backend-Swapping Demos", "demo_huggingface_adapter.py", "demo_request_shape_across_routes.py", "demo_load_balancer_adapter.py", "A Good Learning Order Through the Repository", "Three Good First Modifications"; addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective"; code from demos/models/demo_huggingface_adapter.py, demos/models/demo_request_shape_across_routes.py, demos/models/demo_custom_chat_model.py -->

# Models and adapters

This tutorial steps below the agent and looks at the model alone.
Every model in fairlib is a `ChatModel` that drives one provider's adapter.
The first demo talks to one model through `ChatModel`.
The second runs the same agent on several models and shows that each provider receives the same request shape.
The third writes an adapter of its own.
The model layer comes third in the [learning path](index.md), after the first agent and its tools.
The [Models](../concepts/models.md) page explains the layer, and [Swap a model](../how-to/swap-a-model.md) is the short recipe.

## Before you start

The demos in `demos/models/` need different backends.

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_huggingface_adapter.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_request_shape_across_routes.py` | `local`, and `gemini` for the Gemini route | a GPU with about 16 GB; Ollama on `localhost:11434`; `GEMINI_API_KEY` or `GOOGLE_API_KEY`, optional | `qwen25-7b` and `gpt2` (Hugging Face), `qwen2.5:14b` (Ollama), `gemini-3.6-flash` |
| `demo_custom_chat_model.py` | none | Ollama on `localhost:11434` | `llama3.1:8b`; another model through `FAIR_LLM_DEMO_MODEL` needs its own `EXPECTED_CONTROL_TEXTS` |

The hosted providers read their keys from the environment, as [Provider keys](../get-started/provider-keys.md#set-the-keys) shows.
Install the extras as [Install](../get-started/install.md#choose-extras) shows.
Most demos read their model from `FAIR_LLM_DEMO_MODEL`.
The request-shape demo also reads `FAIR_LLM_DEMO_UNTEMPLATED`, `FAIR_LLM_DEMO_OLLAMA` and `FAIR_LLM_DEMO_GEMINI`.

## One model through ChatModel

This demo wraps `HuggingFaceAdapter` in a `ChatModel`.
It asks one question with `ainvoke` and streams the answer to a follow-up with `astream`.
Both calls belong to `ChatModel`, which drives any adapter, so they read the same on every model.
The demo separates two ideas that students often conflate: the model, and the agent built on top of it.

<!-- fmt: off -->

```python title="demos/models/demo_huggingface_adapter.py"
--8<-- "demos/models/demo_huggingface_adapter.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/models/demo_huggingface_adapter.py
```

### What to look for

- **One line names the provider.** `ChatModel(HuggingFaceAdapter(model_name=MODEL_NAME, do_sample=False))` is the only line that knows the backend.
- **A conversation is a list of messages.** `ainvoke(messages)` returns one assistant `Message`, and the demo prints its `text`. The demo then appends the reply and a new user turn to the list, so the follow-up sees the first answer.
- **The stream.** `astream(messages)` yields the reply as `Message` chunks, and the demo prints each one as it arrives.
- **The chat loop.** After the two calls you may chat with the base model. Type `quit` or `exit` to stop.

The folder holds a matching demo for each other adapter.
Each reads the same as this one; only the adapter line and the prerequisites change.

| Demo | Adapter | Extras | Needs | Default model |
|---|---|---|---|---|
| [`demo_ollama_adapter.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_ollama_adapter.py) | `OllamaAdapter` | none | Ollama on `localhost:11434` | `qwen3-vl-instruct-16k` |
| [`demo_openai_adapter.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_openai_adapter.py) | `OpenAIAdapter` | `openai` | `OPENAI_API_KEY` | `gpt-4o` |
| [`demo_anthropic_adapter.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_anthropic_adapter.py) | `AnthropicAdapter` | `anthropic` | `ANTHROPIC_API_KEY` | `claude-opus-4-8` |
| [`demo_gemini_adapter.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_gemini_adapter.py) | `GeminiAdapter` | `gemini` | `GEMINI_API_KEY`, or `GOOGLE_API_KEY` | `gemini-3.6-flash` |
| [`demo_load_balancer_adapter.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_load_balancer_adapter.py) | `LoadBalancerAdapter` | none | a `vllm_load_manager` on `localhost:8123` with at least one `vllm_load_node` serving the model | `mistralai/Mistral-7B-Instruct-v0.3`; set `FAIR_LLM_LB_MODEL` to override |

`LoadBalancerAdapter` connects to a `vllm_load_manager`, which spreads requests over its GPU nodes.
That manager returns each reply whole, so `astream` yields its text as one chunk.
The lesson of that demo: code built on a model does not depend on the serving topology underneath it.

## The same request shape on every provider

This demo builds the same calculator agent on a Hugging Face model, an Ollama model and, when a Gemini key is set, a Gemini model.
It gives each one the same question.
Only `build_routes` and `build_untemplated_model` name a provider.
The agent code sees one type, `ChatModel`.

<!-- fmt: off -->

??? example "demos/models/demo_request_shape_across_routes.py"

    ```python title="demos/models/demo_request_shape_across_routes.py"
    --8<-- "demos/models/demo_request_shape_across_routes.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/models/demo_request_shape_across_routes.py
```

### What to look for

- **Each route's answer and run time.** `run_route` runs the agent and prints its answer and the seconds it took. A route that fails prints its typed error in place of the answer, and the other routes still run.
- **The roles each provider received.** `run_route` subscribes to `ModelRequestEvent` and prints each call's roles. When the model calls the calculator, the second call's roles are the same on every route: one leading system turn, and the tool observation in a user turn.
- **The exact prompt.** The local models are built with `capture_rendered_prompt=True`. So each `ModelRequestEvent` holds the rendered prompt in its `rendered` field, and `main()` prints what each local model read for its second call.
- **Control tokens in user text.** `control_text_counts` sends a clean prompt and a forged one that spells the model's chat control tokens. In the forged prompt, each text the model declares is broken by a space after its first character. A marker the model does not declare passes as typed.
- **A model with no chat template.** `template_fallback` calls `gpt2`, whose tokenizer has no chat template. A `ChatTemplateFallbackEvent` with reason `NO_CHAT_TEMPLATE` says the model read a plain `role: content` transcript. Its `request_digest` matches the call's `ModelRequestEvent`.

## Write your own adapter

This demo writes `OllamaHTTPAdapter`, an adapter for Ollama's HTTP API, in one class.
It proves the adapter with the model adapter conformance suite on the live model.
Then it gives the same adapter to a `SimpleAgent` and asks one question.

<!-- fmt: off -->

??? example "demos/models/demo_custom_chat_model.py"

    ```python title="demos/models/demo_custom_chat_model.py"
    --8<-- "demos/models/demo_custom_chat_model.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/models/demo_custom_chat_model.py
```

### What to look for

- **The control-token texts.** `read_control_tokens` reads the model's control-token texts from Ollama's `/api/show`. `main()` prints how many there are and the first eight. Every adapter is built holding them.
- **What the adapter writes.** `prepare` turns a request into Ollama's JSON body, and it renames `max_tokens` to Ollama's `num_predict`. `generate` makes the one HTTP call. It yields a `TextDelta` for each piece of text and a `ModelFinished` with the `Usage` that `usage_from` reads from Ollama's last frame.
- **What the adapter declares.** `get_model_capabilities`, `describe_config`, `network_egress`, `estimate_token_count` and `control_token_texts` are declarations, and they do no I/O.
- **What it leaves to ChatModel.** `ChatModel` owns the refusals, the events, the accounting and the deadline. So the adapter's HTTP client has no timeout of its own, and `main()` sets the deadline with `ChatModel(adapter, timeout=...)`.
- **A failure is typed.** An `httpx` error leaves `generate` as `DegradedResponse.classify(exc, provider="ollama")`. A line with no message is a `DegradedResponse` of kind `MALFORMED_RESPONSE`.
- **The conformance report.** `make` builds a fresh adapter for each `ModelScenario` and wires in a failure or a hang where a row asks for one. `cannot_happen` names what Ollama has no such thing as, such as an auth failure. The demo awaits `check_conformance(case)` and prints its report, one line per row.
- **The agent.** The last lines build a calculator agent on the same adapter. The demo prints the calculator call the agent made and its answer.

The [Models](../concepts/models.md#write-your-own-adapter) page lists the members an adapter implements, and [Run conformance](../how-to/run-conformance.md) shows the other suites.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_model_capabilities.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_model_capabilities.py) | `ChatModel.get_model_capabilities` returns the `ModelCapabilities` record, with the same fields on every adapter. Each generation option goes only to a model that declares it. `ChatModel.response_schema_refusal` says before a call whether the model can hold its reply to a schema. An input or option the model does not declare is refused with `ConfigurationError`. |
| [`demo_model_manager.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_model_manager.py) | `ModelManager.get_model(role)` builds and caches the `ChatModel` that a settings row names. `load_settings` reads a settings file into `AppSettings`. A bad row is refused with `ConfigurationError` before any model is contacted. |
| [`demo_vision_message.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/models/demo_vision_message.py) | A `Message` carries an image as a `MediaBlock`. `get_model_capabilities().input_media` names the media types a model declares. A model whose record does not name the image's type refuses it with `ConfigurationError`. |

## Try this next

1. Swap the adapter in the calculator demo of [Your first agent](first-agent.md) for one your machine can run. Only the import and the line that builds the model change.
2. Run the request-shape demo with a Gemini key set, and compare the roles of the Gemini route's second call with the local routes.
3. Point `FAIR_LLM_DEMO_OLLAMA` at another Ollama model, and compare each route's answer and run time.
