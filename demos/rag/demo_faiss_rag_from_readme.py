# <NOT_REVIEWED>
"""
Answer questions from the README with FAISS retrieval and cross-encoder re-ranking.

Overview:
    DocumentProcessor chunks the repository's README.md into a
    FaissVectorStore. A ReAct agent answers three questions through a
    RAGQueryTool whose retriever re-ranks every search with a CrossEncoder.

Teaches:
    - FaissVectorStore: a vector store saved as index.faiss and mapping.json
    - CrossEncoderRerankingRetriever: re-ranks a base retriever's candidates
        with a cross-encoder
    - CrossEncoderScorer: the protocol the re-ranker scores with;
        sentence-transformers' CrossEncoder satisfies it as written
    - RAGQueryTool: gives the agent a retriever as the search_knowledge_base
        tool

You will see:
    Each search with its query and the [S#] passage markers it returned,
    the agent's answers, and the store's files before it is removed.

Prerequisites:
    - Packages: pip install "fair-llm[documents,local,rag]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b

Run:
    python demos/rag/demo_faiss_rag_from_readme.py
"""

import asyncio
import logging
import re
import shutil
from pathlib import Path

from sentence_transformers import CrossEncoder

from fairlib import (
    ChatModel,
    CrossEncoderRerankingRetriever,
    CrossEncoderScorer,
    DocumentProcessor,
    FaissVectorStore,
    HuggingFaceAdapter,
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

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("demo_faiss_rag_from_documents")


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


async def main():
    """Set up and run the FAISS + ReRank RAG agent demonstration."""

    logger.info(
        "Initializing FAISS RAG components with DocumentProcessor + Cross-Encoder re-ranking..."
    )

    # The demo's own folder for the FAISS store, under the git-ignored
    # demos/rag/outputs/; it is removed again at the end of the run.
    index_dir = Path(__file__).resolve().parent / "outputs" / "faiss_rag_from_readme"
    index_dir.mkdir(parents=True, exist_ok=True)

    # The embedding and re-ranking models. Each search fetches rerank_k
    # candidates from the base retriever; the cross-encoder scores them and
    # the best top_k reach the agent.
    embed_model = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
    cross_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k = 5
    rerank_k = 15

    try:
        llm = ChatModel(
            HuggingFaceAdapter("qwen25-7b", do_sample=False),
            options={"max_tokens": 512},
        )
        embedder = SentenceTransformerEmbedder(model_name=embed_model)
    except Exception as e:
        logger.critical(f"Failed to initialize LLM or embedder: {e}", exc_info=True)
        return

    vector_store = FaissVectorStore(
        embedder=embedder,
        index_dir=str(index_dir),
        normalize=True,
    )
    await vector_store.load()

    base_retriever = SimpleRetriever(vector_store)
    # The re-ranker takes any CrossEncoderScorer: an object whose predict
    # scores (query, passage) pairs. sentence-transformers' CrossEncoder is
    # one as it ships, so the demo passes it with no wrapper; a scorer of your
    # own with the same predict goes through the same argument.
    scorer: CrossEncoderScorer = CrossEncoder(cross_model)
    retriever = CrossEncoderRerankingRetriever(
        base=base_retriever, cross_encoder=scorer, rerank_k=rerank_k
    )

    # Load, chunk, and ingest the repository's own README.md using
    # DocumentProcessor (semantic split). The path is built from this file's
    # location, so the demo reads the same document from any working directory.
    readme_path = Path(__file__).resolve().parents[2] / "README.md"
    if not readme_path.exists():
        logger.error(f"{readme_path} not found; this demo answers from that file.")
        return

    doc_proc = DocumentProcessor({"files_directory": str(readme_path.parent)})

    # process_file extracts and chunks the file; each returned Document is one
    # chunk carrying its source label.
    documents = await doc_proc.process_file(str(readme_path))
    if not documents:
        logger.error("DocumentProcessor returned no documents from README.md.")
        return

    logger.info(
        f"README.md processed into {len(documents)} Document chunks. Ingesting into FAISS..."
    )
    await vector_store.aadd_documents(documents)
    logger.info("README.md chunks ingested into the FAISS vector store.")

    # Build the ReACT Agent
    # top_k passages per search: a README heading and its bullet list often
    # land in neighbouring chunks, so one search needs room for both.
    rag_tool = RAGQueryTool(retriever, top_k=top_k)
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
    rag_agent = SimpleAgent(llm, planner, working_memory, tool_executor=executor)
    rag_agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    logger.info("RAG Agent created with re-ranked retriever.")

    questions = [
        "What are the core principles of the FAIR-LLM framework?",
        "What is the Model Abstraction Layer (MAL) and why is it important?",
        "How does the framework handle multi-agent collaboration?",
    ]

    for q in questions:
        print(f"\nYou: {q}")
        try:
            resp = await rag_agent.arun(q)
            print(f"Agent: {resp}")
        except Exception as e:
            logger.error(f"Agent error for question '{q}': {e}", exc_info=True)
            print("Agent: I encountered an error and couldn't process your request.")

    # aadd_documents persisted the store: the directory holds the FAISS index
    # and its JSON mapping (the texts and metadata), and no pickle.
    print(f"\nPersisted FAISS store {index_dir}:")
    for entry in sorted(index_dir.iterdir()):
        print(f"  {entry.name} ({entry.stat().st_size} bytes)")

    # remove created faiss directory
    try:
        if index_dir.exists() and index_dir.is_dir():
            shutil.rmtree(index_dir)
            logger.info(f"Cleaned up FAISS store directory: {index_dir}")
    except Exception as e:
        logger.warning(f"Could not remove FAISS store directory {index_dir}: {e}")


if __name__ == "__main__":
    asyncio.run(main())
