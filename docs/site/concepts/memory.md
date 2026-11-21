<!-- guide: ch09 "The Agent's Mind - Architecting Advanced Memory Systems", sections "A Common Confusion to Resolve Up Front", "Conversation and Knowledge in fairlib", "Short-Term Memory: The Conversational Context", "Retrieval: The Knowledge Library (RAG)", "Blueprint for an Advanced Memory Architecture", "Scoped and Persistent Memory: Giving Each User Their Own Brain", "Dynamic Memory: Remember and Recall", "Managed Forgetting: Pruning and Time-Based Decay", "RAG Is Not the Same Thing as Memory" -->

# Memory

In fairlib, "memory" is three separate ideas.
Each one has its own component and its own contract.
This page covers all three and shows where each one enters the model's context.

## The idea

Keep these three ideas apart:

1.  **The session log** keeps the conversation of the current session.
    The model reads a view of it, which a compactor may shorten.
2.  **Retrieval** searches knowledge stored outside the context window.
    An embedder, a vector store and a retriever form the pipeline.
    A tool gives the search to the model.
3.  **Long-term memory** keeps facts across sessions.
    It lives behind `AbstractLongTermMemory`.
    Tools and a context provider call it.

## Why it matters

An agent with no memory answers each query in isolation.
An agent that kept everything in its context would overflow the model's context window and pay for every token.
A memory design decides three things: what the model reads, what it can search, and what it keeps for later.

Each idea answers one of those questions.
Mixing them up makes a design hard to reason about.

## A small example

This agent pins a budget and reports each compaction:

```python
from fairlib import (
    AgentEventBus,
    MemorySummarizedEvent,
    Message,
    SimpleAgent,
    WindowCompactor,
)


def on_compaction(event: MemorySummarizedEvent) -> None:
    print(
        f"{event.compactor_id} {event.cause}: "
        f"{len(event.dropped)} messages leave the view"
    )


bus = AgentEventBus()
bus.subscribe(MemorySummarizedEvent, on_compaction)
agent = SimpleAgent(
    llm,
    planner,
    tool_executor=executor,
    events=bus,
    compactor=WindowCompactor(max_size=6),  # (1)!
)

budget = Message.user("My total budget is 900 USD.", importance="pinned")  # (2)!
await agent.arun(budget)
for question in ["What does lodging cost?", "And food?", "What is left?"]:
    await agent.arun(question)
```

1.  The window keeps the view near 6 messages by dropping the oldest groups.
2.  A pinned message stays in the view through every compaction.

When the window drops older turns, the subscriber prints a line such as `window trim: 1 messages leave the view`.
The budget is still the first message the model reads.

## The full picture

### The session log

Every agent keeps its session in a `SessionLog`.
The log stores records: each user turn and correction as a `Message`, each `ToolCallBatch`, one `Observation` per call, and each `FinalAnswer`.
The model reads the transcript, a view of the log that the planner renders.
The [agent loop](agent-loop.md#how-the-model-reads-the-session-log) page shows how the planner renders it.

The log carries over from one `arun` to the next.
It is the agent's memory of the session until you reset it with `#!python await agent.session_log.reset()`.

The system prompt is not in the session log.
The planner builds it on every call.
So no compactor drops the role or the tool catalog.

### Compaction

A compactor decides what the view reads in place of older turns.
It implements `Compactor`.
`SimpleAgent` takes one as `compactor=` and asks it for one change once per step.
With no compactor, the default, the view keeps every turn.

The log records each change as a `Range` record.
The older records stay in the log.
So the view changes, and the history does not.

fairlib ships two compactors:

| Compactor | What it does |
|---|---|
| `WindowCompactor(max_size=20)` | Keeps the view near `max_size` messages by dropping the oldest groups. It always keeps the current request, every pinned group and the newest group. The model stops reading whatever it drops. |
| `SummarizingCompactor(llm, max_history_length=10, messages_to_keep_at_end=4, max_context_tokens=None)` | Has `llm` summarize the older groups when the view holds more than `max_history_length` messages. With `max_context_tokens` set, a token estimate over that budget starts a compaction too. The view then reads the summary, the request group, every pinned group and the newest `messages_to_keep_at_end` messages. |

A view is made of groups, and a compaction takes or leaves each group whole.
A step always stays with its observations.

**Pinning.**
A `Message` has an `importance` of `"normal"` or `"pinned"`.
A pinned message's group survives compaction verbatim.
Pin the facts the whole session depends on, such as a hard constraint the user states once.

**Events.**
The log publishes a `MemorySummarizedEvent` after each compaction it records.
The event has four fields:

- `compactor_id`, the compactor that asked for the change;
- `cause`, one of `"trim"`, `"compaction"` or `"snip"`;
- `dropped`, the messages the view stops reading;
- `messages`, the messages it reads in their place.

When the compactor raises, or the log refuses its change, the log records nothing.
It publishes a `CompactionFailedEvent` instead.
Subscribe to these events.
Do not infer a compaction by counting messages.

### Persistent sessions

A session log lives in the process unless you open it over a session store.
A store implements `AbstractSessionStore`.
fairlib ships two: `FileSessionStore(directory)` and `SqliteSessionStore(path)`.
A backend such as Redis is one more implementation of that contract.

Give each user a session id.
An agent over the reopened log carries on where that user's conversation ended:

```python
from fairlib import FileSessionStore, SessionLog, SimpleAgent

sessions = FileSessionStore("./data/sessions")
log = await SessionLog.open(sessions, "user_12345")
agent = SimpleAgent(llm, planner, tool_executor=executor, session_log=log)
```

### Retrieval

Retrieval holds the agent's knowledge.
fairlib builds it as a Retrieval-Augmented Generation (RAG) pipeline.
Each component sits behind its own contract:

- **Embedder.**
  An `AbstractEmbedder` turns text into vectors.
  fairlib ships `SentenceTransformerEmbedder`.
  It loads its model, `all-MiniLM-L6-v2` by default, when it is built.
  The first build downloads the model from the Hugging Face Hub.
- **Vector store.**
  An `AbstractVectorStore` embeds each `Document` with the embedder it holds and stores both.
  A document's metadata maps each key to a scalar, such as a source file name or a page number.
- **Retriever.**
  An `AbstractRetriever` finds the relevant chunks for a query.
  `SimpleRetriever(store)` runs the store's similarity search.
- **Tool.**
  `RAGQueryTool` gives the search to the model.
  The model sees it in the catalog as `search_knowledge_base` and decides when to call it.

fairlib ships three vector stores:

| Store | Where the documents live |
|---|---|
| `InMemoryVectorStore` | In the process. They are lost when the process exits. It suits tests and learning. |
| `ChromaDBVectorStore` | Wherever the chromadb client you pass keeps them. A chromadb `PersistentClient` keeps them on disk. |
| `FaissVectorStore` | In a FAISS index in its `index_dir`. Each add writes `index.faiss` and `mapping.json` there. A new store over the same directory reads them back with `await store.load()`. |

This builds a small knowledge base and gives it to an agent:

```python
from fairlib import (
    Document,
    InMemoryVectorStore,
    RAGQueryTool,
    SentenceTransformerEmbedder,
    SimpleRetriever,
)

store = InMemoryVectorStore(SentenceTransformerEmbedder())
await store.aadd_documents(
    [
        Document(
            "Cadets sign out at the CQ desk.",
            {"source": "handbook.pdf", "page": 12},
        ),
    ]
)
registry.register_tool(RAGQueryTool(SimpleRetriever(store)))
```

`RAGQueryTool` returns `top_k` passages, 2 by default.
Each passage carries a marker such as `[S1]`.
The tool asks the model to cite each fact by its marker.

The agent can read this knowledge base, but it cannot add to it.
Your application loads the documents.

**Re-ranking.**
`CrossEncoderRerankingRetriever(base, cross_encoder, rerank_k=20)` wraps another retriever.
It fetches `rerank_k` candidates from its base, and the cross-encoder you pass re-orders them.
It works over any store.

**One knowledge base per user.**
Give each user their own collection or index.
With `ChromaDBVectorStore`, name one collection per user on a persistent client.
With `FaissVectorStore`, give each user their own index directory.

### Long-term memory

An agent that holds only `RAGQueryTool` can read its knowledge base but never add to it.
A long-term memory lets the agent keep what it learns across sessions.
`AbstractLongTermMemory` has three abstract members: `remember(message)`, `recall(query, top_k)` and `forget(metadata_filter)`.
A tool or a context provider calls it.
No agent drives it directly.

`VectorLongTermMemory` implements it over any vector store.
It keeps each remembered message as one document.
One store, or one collection, holds one person's memory, so give each user their own.

Three shipped components call the memory:

| Component | How the model meets it |
|---|---|
| `RememberTool` | The model calls the `remember` tool with one fact. The tool declares `MUTATING`. It stamps the call's run id and taint on the fact as metadata. |
| `RecallTool` | The model calls the `recall` tool when it decides to look facts up. It returns up to 3 facts by default. |
| `RecallContextProvider` | The model reads recalled facts without asking. On every model request of a run, the provider recalls by the text of the run's request. |

```python
from fairlib import (
    InMemoryVectorStore,
    RecallContextProvider,
    RecallTool,
    RememberTool,
    SentenceTransformerEmbedder,
    SimpleAgent,
    ToolExecutor,
    VectorLongTermMemory,
)

memory = VectorLongTermMemory(InMemoryVectorStore(SentenceTransformerEmbedder()))
registry.register_tool(RememberTool(memory))
registry.register_tool(RecallTool(memory))
agent = SimpleAgent(
    llm,
    planner,
    tool_executor=ToolExecutor(registry),
    context_providers=[RecallContextProvider(memory)],
)
```

The model learns the two tools from the catalog fairlib generates from their schemas.
You write no prompt example by hand.

`RecallContextProvider` returns one message.
It lists what it recalled under a header.
The header says the facts were kept earlier, may be out of date, and give way to the conversation.
Like every context provider's message, it joins the front of the run's request turn.
The session log never stores it.
The [Prompts](prompts.md#context-providers) page covers context providers.

!!! warning "A recalled fact is untrusted"
    The agent counts the provider's message as untrusted.
    So a run that recalls anything is tainted from its first step.
    A model chose to keep each fact in an earlier run, so the mark is deserved.
    fairlib ships no authorizer for this policy, so you write one.
    The [Security](security.md#authorizers-and-taint) page shows how.

### Forgetting

fairlib ships the calls that forget:

- A vector store removes the documents whose metadata matches a filter with `adelete(metadata_filter)`.
- A long-term memory does the same with `forget(metadata_filter)`.
- `aclear()` empties a whole store.

The forgetting policy is yours to build on those calls.

A metadata filter matches by equality or by membership in a list.
It has no range comparison, such as "older than".
So stamp each document with a coarse date key, such as the month, and delete by a list of old months:

```python
from fairlib import Document

await store.aadd_documents(
    [
        Document(
            "The range is closed for repairs.",
            {"source": "notices", "month": "2026-11"},
        ),
    ]
)

# A monthly job you schedule removes the months past your threshold.
removed = await store.adelete({"month": ["2026-07", "2026-08"]})
```

`RememberTool`'s stamps let a memory forget by run, with `{"run_id": ...}`.
They also let it forget every fact an untrusted run kept, with `{"taint": "untrusted"}`.

??? note "Two more forgetting strategies"
    **Agent-driven forgetting.**
    Write a tool that implements `AbstractTool` and calls `memory.forget`.
    Declare its side effect `MUTATING`, and register it only on a privileged admin agent.

    **Least-recently-used pruning.**
    Write a retriever that wraps another, as `CrossEncoderRerankingRetriever` wraps its base.
    Have it record when it returns each document, keyed by an id you put in the metadata.
    A vector store cannot change a stored document's metadata, so keep the access times in your own table.
    When the knowledge base grows past your limit, delete the ids no one has retrieved recently.

!!! tip "RAG is not memory"
    The session log keeps track of what has happened in this interaction.
    Retrieval fetches knowledge that lives outside it.
    Both can shape what the model reads next, but they solve different problems.
