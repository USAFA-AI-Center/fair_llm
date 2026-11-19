<!-- guide: ch12 "The Horizon - Present Power and Future Potential", section "What fairlib Already Does Well"; ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What the Executor Does Around Every Call", "A Tool Builder Checklist"; ch05 "Core Framework Modules (A Deep Dive)", section "The Architectural Heart: core/interfaces/"; ch13 "Installing fairlib and Running the Demos", section "What Each Demo Family Needs"; code from demos/conformance/demo_tool_conformance.py, demos/conformance/demo_vector_store_conformance.py -->

# Conformance

You extend fairlib by implementing one of its interfaces, such as `AbstractTool` or `AbstractVectorStore`.
Every interface ships a conformance suite.
You declare a case for your component, and `check_conformance` runs the suite and returns a report.
The report shows whether your component keeps the contract, before an agent depends on it.
This tutorial reads two demos.
The first proves a tool and a broken twin of it.
The second proves a vector store written in plain Python, then searches it from an agent.
In the [learning path](index.md) this is the last page: you can now write the parts fairlib runs, and prove them.
The [Prove a tool](../concepts/tools.md#prove-a-tool) section explains the tool suite, and [Run conformance](../how-to/run-conformance.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_tool_conformance.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_vector_store_conformance.py` | `local`, `rag` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_chat_model_conformance.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_input_screen_conformance.py` | `local` | a GPU with about 30 GB | `qwen25-14b` |

The tool and vector-store suites need no model.
Those two demos load a language model only for the agent that follows the suite.

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Prove a tool

This demo writes a unit-conversion tool and runs the tool suite on it.
Then it runs the suite on a twin that returns an error string instead of raising `ToolInvocationError`.
Last, it gives the working tool to a `SimpleAgent`.

<!-- fmt: off -->

```python title="demos/conformance/demo_tool_conformance.py"
--8<-- "demos/conformance/demo_tool_conformance.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/conformance/demo_tool_conformance.py
```

### What to look for

- **A typed failure.** `UnitConverterTool.acall` raises `ToolInvocationError` with the kind `VALIDATION` for a unit it does not know. That is the typed way a tool reports a failure.
- **The case.** `build_case` sets the fields of `ToolCase` this tool needs. `make` builds a fresh tool for each check. `example_input` must succeed, and its observation must contain `expected_fragment`. `failing_input` must be refused on the typed channel. `parallel_inputs` run at once and must each get their own answer. `watched_root` is a folder this `READ_ONLY` tool must leave untouched. The case also names the time bound, the report's name and the security manager the dispatch meets.
- **One call, one report.** `check_conformance(case)` is awaited inside the demo's event loop. It runs every check and returns a `ConformanceReport`, and it never raises. `report.render()` prints one line per check: passed, failed, not applicable or not observed. The first report's header says `conforms`.
- **The twin fails one row.** `ErrorStringConverterTool` returns `Error: unknown unit ...` as a normal result. Its report holds one failure, the `typed_failure` row: the failing input produced an observation instead of a `ToolInvocationError`.
- **The last row.** `runs_with_partners` runs the tool inside a `SimpleAgent` run, with the suite's own minimal partners.
- **The tool in an agent.** `build_agent` registers the working tool and runs one question. Its executor holds the same `SECURITY_MANAGER` the suite used.

## Prove a vector store

This demo writes `CosineVectorStore`, which keeps documents and their embeddings in a list and ranks them by cosine similarity.
The vector-store suite checks it.
Then the same class holds a small lab handbook and backs an agent's knowledge-base search.

<!-- fmt: off -->

??? example "demos/conformance/demo_vector_store_conformance.py"

    ```python title="demos/conformance/demo_vector_store_conformance.py"
    --8<-- "demos/conformance/demo_vector_store_conformance.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/conformance/demo_vector_store_conformance.py
```

### What to look for

- **Four async methods.** A store implements `aadd_documents`, `asimilarity_search`, `adelete` and `aclear`. `CosineVectorStore` does each in a few lines.
- **fairlib's checks, not your own.** `checked_document_metadata` refuses metadata that is not scalars. `checked_embedding_batch` and `checked_vector_length` refuse an embedder answer the store cannot keep or compare. `checked_metadata_filter` refuses a filter outside the shared vocabulary, and `metadata_matches` matches a document against it. `adelete` passes `required=True`, so a delete always names what it removes.
- **The suite's report.** `VectorStoreCase(make=CosineVectorStore)` builds a fresh store from the suite's own embedder for each check. The demo prints the count of checks, failures and checks not observed. Then it prints each finding's status, its check and its detail. Every filter rule of the vocabulary has its own check.
- **A filtered search.** With a `SentenceTransformerEmbedder`, the demo searches the handbook twice for the filament log. The second search passes `metadata_filter={"topic": ("computing", "social")}`, which leaves out the facilities pages, where the best hit lives.
- **The store behind an agent.** `RAGQueryTool(SimpleRetriever(store), top_k=3)` is the agent's one tool. `on_tool_call` prints the search the model wrote and the numbered passages it read back. The answer is one that only the handbook holds.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_chat_model_conformance.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/conformance/demo_chat_model_conformance.py) | `ModelAdapterCase` proves an adapter: `make` wires it for each `ModelScenario`, here a stand-in for generation under the real tokenizer, and `cannot_happen` states what a local model has no such thing as. `probe_live_adapter` makes three real calls on the model; it is no part of the suite. `ConformanceReport` and `ConformanceFinding` are typed data. |
| [`demo_input_screen_conformance.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/conformance/demo_input_screen_conformance.py) | An input screen of your own, `refuse_ssn`, passed as `SecurityManager(input_screen=)`. `InputScreenCase` and `check_conformance` prove it, and the demo branches on each finding's `CheckStatus` member. Then `arun` raises `InvalidAgentInputError` for a request the screen rejects, and no run starts. |

## Try this next

1. In the tool demo, leave `failing_input` out of `build_case`. The report then says `not proven`, because the `typed_failure` row is not observed.
2. In the vector-store demo, add a document whose metadata holds a list. `aadd_documents` refuses it with `ConfigurationError`, and the store keeps nothing from that call.
3. Write a store over a backend of your own, and pass its class to `VectorStoreCase(make=...)` before you give it to a retriever.
