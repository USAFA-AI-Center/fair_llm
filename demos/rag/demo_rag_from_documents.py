# <NOT_REVIEWED>
"""
Answer questions from a document with retrieval-augmented generation.

Overview:
    Part 1 chunks a sample text with the named strategies and two chunkers
    the demo writes itself, one of them with overlap, then
    retrieves from a small in-memory store, nearest first and with a
    metadata filter. Part 2 indexes the README.md one folder above demos/
    (the fair_llm checkout's) in ChromaDB and gives an agent a search tool
    over it to answer two questions about fairlib.

Teaches:
    - DocumentProcessor: splits text into chunks and turns a file into
        Documents
    - a chunker: an async function of (text, max_chars), passed to split_text
        as its strategy: one here whose overlap repeats the end of one chunk at
        the start of the next, and one that keeps words whole
    - SimpleRetriever: similarity search, with an optional metadata filter
    - ChromaDBVectorStore and SentenceTransformerEmbedder: embed and store the
        chunks
    - RAGQueryTool: the search tool the agent calls

You will see:
    The chunks of each strategy, the nearest and the filtered hits of Part 1,
    then for each question the agent's searches with the passage
    markers they returned, and its answer.

Prerequisites:
    - Packages: pip install "fair-llm[documents,local,rag]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/rag/demo_rag_from_documents.py
"""

import asyncio
import logging
import os
import re
import sys
from pathlib import Path

# ChromaDBVectorStore takes a chromadb client the caller builds, so the demo
# imports chromadb itself; without the rag extra it stops here and says which
# extra to install.
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except ImportError:
    sys.exit('chromadb not found. Run: pip install "fair-llm[rag,documents,local]"')

from fairlib import (
    ChatModel,
    ChromaDBVectorStore,
    ConfigurationError,
    Document,
    DocumentProcessor,
    HuggingFaceAdapter,
    InMemoryVectorStore,
    RAGQueryTool,
    ReActPlanner,
    RoleDefinition,
    SentenceTransformerEmbedder,
    SimpleAgent,
    SimpleRetriever,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s")
# INFO for this demo and fairlib only: every other library stays at WARNING.
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.getLogger("fairlib").setLevel(logging.INFO)

# The 14B is the default: the 7B tends to answer from the README title and
# name three of the four principles even with the principles passage in its
# context.
MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-14b")

# Passages returned per search. README sections are long, and a section
# heading often lands in a different chunk than the list under it; plain
# similarity search (no re-ranker here) can rank that list chunk below the
# top five, so eight passages leave room for both.
TOP_K = 8


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print each knowledge-base search: the query and the markers it returned.

    A retrieved passage starts with its marker alone on a line, so only those
    lines count; the cite-only instruction's example marker does not.
    """
    status = "ok" if event.succeeded else "failed"
    numbers = sorted(
        {int(n) for n in re.findall(r"^\[S(\d+)\]$", event.observation or "", re.M)}
    )
    markers = " ".join(f"[S{n}]" for n in numbers)
    print(f"  [{event.tool_name}] {event.tool_input} -> {status}: {markers}")


async def overlapping_chunks(text: str, max_chars: int) -> list[str]:
    """A chunker of the demo's own: fixed width, overlapping by 6 characters.

    Each chunk starts with the last 6 characters of the one before, so text
    cut at the end of one chunk is repeated at the start of the next. What it
    cannot chunk it refuses with a FairlibError, as any chunker does: at 6
    characters or fewer, the overlap leaves no step forward.
    """
    if max_chars <= 6:
        raise ConfigurationError(
            "overlapping_chunks repeats 6 characters, so max_chars must be over "
            f"6; it is {max_chars}."
        )
    step = max_chars - 6
    cuts = [text[i : i + max_chars] for i in range(0, len(text), step)]
    return [cut.strip() for cut in cuts if cut.strip()]


async def whole_word_chunks(text: str, max_chars: int) -> list[str]:
    """A chunker of the demo's own: packs whole words up to max_chars.

    An async function of the text and max_chars is all a chunker needs. A word
    longer than max_chars becomes a chunk of its own.
    """
    chunks = []
    current = ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current = current + " " + word
        else:
            chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


async def demo_chunking_filters_incremental() -> None:
    """Part 1: chunking strategies, metadata filters, incremental adds."""
    print("\n=== Part 1: Chunking, metadata filters, incremental indexing ===")

    processor = DocumentProcessor(
        {
            "files_directory": ".",
            "supported_extensions": {".txt"},
            "max_chunk_chars": 45,
            "chunking_strategy": "sentence",
        }
    )
    sample = (
        "Algebra studies symbols. Geometry studies shapes. Poetry studies language."
    )
    print("Sentence chunks:", await processor.split_text(sample))
    print(
        "Fixed chunks:",
        await processor.split_text(sample, strategy="fixed", max_chars=20),
    )
    # A strategy of your own goes through the same strategy argument.
    print(
        "Fixed chunks, overlap 6:",
        await processor.split_text(sample, strategy=overlapping_chunks, max_chars=20),
    )
    print(
        "Whole-word chunks:",
        await processor.split_text(sample, strategy=whole_word_chunks, max_chars=20),
    )
    print(
        "Semantic chunks:",
        await processor.split_text(sample, strategy="semantic", max_chars=45),
    )

    store = InMemoryVectorStore(SentenceTransformerEmbedder())
    await store.aadd_documents(
        [
            Document("Algebra context: variables and equations.", {"topic": "math"}),
            Document("Geometry context: shapes and proofs.", {"topic": "math"}),
        ]
    )
    # Incremental update: append without rebuilding the store.
    await store.aadd_documents(
        [Document("Poetry context: meter and imagery.", {"topic": "literature"})]
    )

    retriever = SimpleRetriever(store)
    nearest = await retriever.aretrieve("verse and rhyme", top_k=1)
    print("Nearest to 'verse and rhyme':", [doc.page_content for doc in nearest])
    math_hits = await retriever.aretrieve(
        "verse and rhyme", top_k=3, metadata_filter={"topic": "math"}
    )
    print("Math-only retrieval:", [doc.page_content for doc in math_hits])


async def demo_chroma_rag_agent() -> None:
    """Part 2: full Chroma-backed RAG agent with real HuggingFace inference."""
    print("\n=== Part 2: Chroma-backed RAG agent (real inference) ===")

    logger.info("Initializing RAG components...")
    try:
        llm = ChatModel(
            HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
        )
        embedder = SentenceTransformerEmbedder()
        vector_store = ChromaDBVectorStore(
            # Telemetry off: the client sends no usage events.
            client=chromadb.Client(ChromaSettings(anonymized_telemetry=False)),
            collection_name="readme_rag",
            embedder=embedder,
        )
        retriever = SimpleRetriever(vector_store)
    except Exception as exc:
        logger.critical(f"Failed to initialize RAG components: {exc}", exc_info=True)
        return

    # The repository's own README.md, found from this file's location so the
    # demo reads the same document from any working directory.
    readme_path = Path(__file__).resolve().parents[2] / "README.md"
    if not readme_path.exists():
        logger.error(f"{readme_path} not found; this demo answers from that file.")
        return

    doc_proc = DocumentProcessor({"files_directory": str(readme_path.parent)})
    # process_file extracts and chunks the whole file: each returned Document
    # is one chunk carrying its source label, so every one of them is ingested.
    documents = await doc_proc.process_file(str(readme_path))
    if not documents:
        logger.error("DocumentProcessor returned no documents from README.md.")
        return

    print(f"README.md split into {len(documents)} chunks; ingesting all of them.")
    await vector_store.aadd_documents(documents)
    logger.info("README.md chunks ingested into the Chroma vector store.")

    rag_tool = RAGQueryTool(retriever, top_k=TOP_K)
    tool_registry = ToolRegistry()
    tool_registry.register_tool(rag_tool)

    planner = ReActPlanner(llm, tool_registry)
    executor = ToolExecutor(tool_registry)
    working_memory = WorkingMemory()

    # The role reaches the model through the planner's prompt builder, the
    # seam every planner renders its system prompt from.
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a helpful AI assistant and an expert on the FAIR-LLM framework. "
        "You MUST use the 'search_knowledge_base' tool to answer questions about "
        "the framework, its principles, or its architecture. Your first "
        "action for every new question is a search_knowledge_base call made "
        "for that question, even when earlier passages look related; never "
        "answer a question before that search. "
        "Answer only from what the returned passages say, never from memory. "
        "A passage can stop partway through: when one announces a list or a "
        "definition that none of the passages contains, search again using "
        "the words it introduces before you answer."
    )
    # Each question is its own lookup, so every run starts from a clean
    # history: with the previous question's passages still in memory the
    # model answers the next question from them instead of searching.
    rag_agent = SimpleAgent(
        llm, planner, working_memory, tool_executor=executor, stateless=True
    )
    rag_agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    logger.info("RAG agent created.")

    questions = [
        "What are the core principles of the FAIR-LLM framework?",
        "What is the Model Abstraction Layer (MAL) and why is it important?",
    ]
    for question in questions:
        print(f"\nYou: {question}")
        try:
            response = await rag_agent.arun(question)
            print(f"Agent: {response}")
        except Exception as exc:
            logger.error("Agent run failed for %r: %s", question, exc, exc_info=True)
            print("Agent: I encountered an error and could not process your request.")


async def main() -> None:
    await demo_chunking_filters_incremental()
    await demo_chroma_rag_agent()


if __name__ == "__main__":
    asyncio.run(main())
