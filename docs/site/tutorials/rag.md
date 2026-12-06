<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", sections "Grounding Agents in Reality: Advanced RAG", "The Technical RAG Pipeline:"; ch09 "The Agent's Mind - Architecting Advanced Memory Systems", sections "Retrieval: The Knowledge Library (RAG)", "RAG Is Not the Same Thing as Memory"; ch12 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "Knowledge-Grounded and RAG Demos", "demo_rag_from_documents.py", "demo_faiss_rag_from_readme.py", "Three Good First Modifications"; code from demos/rag/demo_rag_from_documents.py, demos/rag/demo_faiss_rag_from_readme.py -->

# Retrieval (RAG)

A model's knowledge is static and general.
Retrieval-augmented generation (RAG) gives the model specific passages from your documents, so its answer rests on a source.
RAG is not the same thing as memory.
The session log keeps what happened in this conversation, and retrieval fetches knowledge that lives outside it.
This tutorial reads two demos that answer questions from the repository's `README.md`.
The first is the introductory RAG demo: it chunks text, stores it in ChromaDB and gives an agent a search tool.
The second keeps the same agent and changes the retrieval stack: a FAISS store saved to disk, and a re-ranker on every search.
RAG is not one magic object.
It is a loader, a splitter, an embedder, a store, a retriever, and an agent that knows how to search.
In the [learning path](index.md) retrieval comes after memory and the team demos.
The [Memory](../concepts/memory.md#retrieval) page explains each part, and [Add RAG](../how-to/add-rag.md) is the short recipe.

## Before you start

Most RAG demos need the `rag` extra, and usually `documents` and `local` as well.

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_rag_from_documents.py` | `documents`, `local`, `rag` | two GPUs, about 60 GB in total | `qwen3-coder-30b` |
| `demo_faiss_rag_from_readme.py` | `documents`, `local`, `rag` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_custom_grounding.py` | `local`, `rag` | a GPU with about 30 GB | `qwen25-14b` |
| `demo_document_upload.py` | `documents`, `local`, `rag` | a GPU with about 16 GB; the `poppler` and `tesseract` system binaries for OCR | `qwen25-7b` |
| `demo_two_sided_grounding.py` | `local` | a GPU with about 30 GB | `qwen25-14b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows, and the OCR binaries as [System packages for OCR](../get-started/install.md#system-packages-for-ocr) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.
The embedder downloads its model from the Hugging Face Hub the first time it is built.

## Chunks, a store and a search tool

Part 1 splits a sample text into chunks with `DocumentProcessor`.
It uses the named strategies and two chunkers that the demo writes itself.
It then retrieves from a small in-memory store, nearest first and with a metadata filter.
Part 2 follows the classic pipeline.
It splits `README.md` into chunks, embeds them with `SentenceTransformerEmbedder`, and stores them in a `ChromaDBVectorStore`.
A `RAGQueryTool` then gives the agent a search tool over them.

<!-- fmt: off -->

```python title="demos/rag/demo_rag_from_documents.py"
--8<-- "demos/rag/demo_rag_from_documents.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/rag/demo_rag_from_documents.py
```

### What to look for

- **Named strategies.** `demo_chunking_filters_incremental` prints the sample's chunks under the named strategies `"sentence"`, `"fixed"` and `"semantic"`. The processor's config sets `"sentence"` as its default, and `strategy=` picks another for one call.
- **Chunkers of your own.** A chunker is an async function of `(text, max_chars)`, passed to `split_text` as `strategy=`. `overlapping_chunks` starts each chunk with the last 6 characters of the one before. `whole_word_chunks` packs whole words up to `max_chars`.
- **An incremental add.** The second `aadd_documents` call adds the poetry passage without rebuilding the store.
- **Nearest first, and filtered.** `SimpleRetriever(store)` runs the store's similarity search. The nearest passage to "verse and rhyme" is the poetry one. With `metadata_filter={"topic": "math"}`, only the two math passages come back.
- **The ingestion.** In Part 2, `process_file` extracts and chunks `README.md`. Each `Document` it returns is one chunk, and its metadata traces the chunk back to its source file. The demo prints how many chunks it stored.
- **Each search.** The model chooses the `search_knowledge_base` tool, which is `RAGQueryTool(retriever, top_k=5)`. `on_tool_call` prints each query and the passage markers it returned, such as `[S1] [S2]`. The tool asks the model to cite each fact by its marker.
- **A fresh log per question.** `rag_agent.session_log.reset()` runs before each question. Each question is its own lookup, so the model searches again instead of answering from the previous passages.

## FAISS and a re-ranker

`DocumentProcessor` splits `README.md` into chunks, and the chunks go into a `FaissVectorStore`, which saves its index to disk.
Every search is re-ranked: a `CrossEncoderRerankingRetriever` scores the candidates with a sentence-transformers `CrossEncoder`.
Retrieval quality depends on chunking, on the vector store, on persistence, and on re-ranking after retrieval.
The demo shows those choices inside the same agent structure.

<!-- fmt: off -->

```python title="demos/rag/demo_faiss_rag_from_readme.py"
--8<-- "demos/rag/demo_faiss_rag_from_readme.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/rag/demo_faiss_rag_from_readme.py
```

### What to look for

- **A store on disk.** `FaissVectorStore(embedder=..., index_dir=..., normalize=True)` keeps its index under `demos/rag/outputs/faiss_rag_from_readme`. `await vector_store.load()` reads an index already saved there, and returns `False` when the directory holds none.
- **The re-ranker.** `CrossEncoderRerankingRetriever(base=base_retriever, cross_encoder=scorer, rerank_k=15)` fetches 15 candidates from the base retriever. The cross-encoder scores them, and the best `top_k=8` reach the agent.
- **Any scorer.** The re-ranker takes a `CrossEncoderScorer`: an object whose `predict` scores `(query, passage)` pairs. The sentence-transformers `CrossEncoder` is one as it ships, so the demo passes it with no wrapper.
- **Each search.** `on_tool_call` prints each query and its `[S#]` markers. A `LoopGuardTrippedEvent` line appears if the model repeats a search with the same input and gets the same result.
- **The answers.** The agent answers three questions about the framework from what the passages say.
- **The saved files.** After the questions, the demo lists the store's directory: `index.faiss` and `mapping.json`. It then removes the directory.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_custom_grounding.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/rag/demo_custom_grounding.py) | A grounder is one async function, a `GroundedContextBuilder`, passed as `RAGQueryTool(grounder=)`. It gives each `GroundedSource` a marker and writes the `GroundedContext` block the model reads. `escape_grounding_delimiters` stops retrieved text from forging a citation. `CitationVerifier.verify` resolves each marker in the answer to its source. |
| [`demo_document_upload.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/rag/demo_document_upload.py) | `settings_overlay` sets the upload settings: where uploads land, which file types are documents, the largest upload, the longest chunk and OCR. `DocumentProcessor.save_uploaded_file`, `extract_segments` and `split_text` turn an upload into chunks. `DocumentProcessingError` refuses a bad upload. A `TextExtractor` of your own reads a new file type, and `TextExtractorCase` with `check_conformance` proves it. |
| [`demo_two_sided_grounding.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/rag/demo_two_sided_grounding.py) | On the context side, the default grounder `numbered_sources` numbers each passage and `GroundingAppliedEvent` reports the markers. On the answer side, `extract_citations` finds the citations and `CitationVerifier.verify(lookup=)` checks each one against the sources that run retrieved. A `SourceLookup` that breaks raises `CitationVerificationError`. |

## Try this next

1. Point a RAG demo at a document from your own project or course. Change `readme_path` to your file, and change the questions to match it.
2. In the FAISS demo, comment out `shutil.rmtree(index_dir)`. After the run, open `mapping.json` in the store's directory. It holds each chunk's text and metadata beside the index.
3. Pass `base_retriever` to `RAGQueryTool` in place of `retriever`, and compare the passages each search returns with and without re-ranking.
