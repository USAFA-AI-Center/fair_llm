import asyncio
import logging
import shutil
from pathlib import Path

from fairlib import (
    settings,
    OpenAIAdapter,
    ToolRegistry,
    ToolExecutor,
    WorkingMemory,
    ReActPlanner,
    SimpleAgent,
    ManagerPlanner,
    HierarchicalAgentRunner,
    SentenceTransformerEmbedder,
)
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
from fairlib.modules.action.tools.knowledge_tool import KnowledgeBaseQueryTool
from fairlib.utils.document_processor import DocumentProcessor
from sentence_transformers import CrossEncoder

from fairlib.utils.rag_prompts import RAGPromptBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("demo_faiss_rag_directory_multi_agent")

async def main():
    rag_cfg = getattr(settings, "rag_system", None)

    files_dir = Path(getattr(getattr(rag_cfg, "paths", None), "files_directory", "./docs")).resolve()
    index_dir = Path(getattr(getattr(rag_cfg, "paths", None), "vector_store_dir", "./.faiss_store_demo")).resolve()
    index_dir.mkdir(parents=True, exist_ok=True)

    embed_model = getattr(getattr(rag_cfg, "embeddings", None), "embedding_model",
                          "sentence-transformers/multi-qa-mpnet-base-dot-v1")
    cross_model = getattr(getattr(rag_cfg, "embeddings", None), "cross_encoder_model",
                          "cross-encoder/ms-marco-MiniLM-L-6-v2")
    batch_size = getattr(getattr(rag_cfg, "embeddings", None), "batch_size", 64)
    use_gpu = bool(getattr(getattr(rag_cfg, "vector_store", None), "use_gpu", False))
    pool_mult = int(getattr(getattr(rag_cfg, "retrieval", None), "pool_multiplier", 3))
    max_pool = int(getattr(getattr(rag_cfg, "retrieval", None), "max_initial_retrieval_docs", 75))
    top_k = int(getattr(getattr(rag_cfg, "retrieval", None), "default_top_k", 15))
    rerank_k = min(top_k * pool_mult, max_pool)

    llm = OpenAIAdapter(
        api_key=getattr(settings.api_keys, "openai_api_key"),
        model_name=settings.models.get("openai_gpt4", {"model_name": "gpt-4o"}).model_name,
    )
    embedder = SentenceTransformerEmbedder(model_name=embed_model)

    vector_store = FaissVectorStore(
        embedder=embedder,
        index_dir=str(index_dir),
        use_gpu=use_gpu,
        normalize=True,
        batch_size=batch_size,
    )
    vector_store.load()

    if not files_dir.exists() or not files_dir.is_dir():
        logger.error(f"Materials directory not found: {files_dir} — create it and add files before running.")
        return

    doc_proc = DocumentProcessor({"files_directory": str(files_dir)})
    docs = doc_proc.load_documents_from_folder(str(files_dir))
    if not docs:
        logger.error(f"No supported files found in {files_dir}.")
        return

    logger.info(f"Ingesting {len(docs)} chunks into FAISS...")
    vector_store.add_documents(docs)
    logger.info("✅ Ingest complete.")

    cross_encoder = CrossEncoder(cross_model)
    base_retriever = type("SimpleRetrieverShim", (), {
        "__init__": lambda s, vs: setattr(s, "vs", vs),
        "retrieve": lambda s, query, top_k=top_k: vector_store.similarity_search(query, k=top_k),
        "aretrieve": lambda s, query, top_k=top_k: vector_store.asimilarity_search(query, k=top_k),
    })(vector_store)
    retriever = CrossEncoderRerankingRetriever(base=base_retriever, cross_encoder=cross_encoder, rerank_k=rerank_k)
    kb_tool = KnowledgeBaseQueryTool(retriever)

    # ------------------------------------------------------------------------
    # PROMPT INJECTION
    # We’ll give the IntentDetector a crisp taxonomy, and the RAGWorker a
    # composite role pulled from RAGPromptBuilder’s definitions.
    # ------------------------------------------------------------------------

    INTENTS = ["analysis", "summary", "comparison", "general", "search", "citation", "chart"]

    intent_detector_role = (
        "You are an Intent Detector for a RAG system. "
        "Given a user query, choose exactly ONE of these intents: "
        + ", ".join(f"'{i}'" for i in INTENTS) + ".\n"
        "Rules:\n"
        "• Respond ONLY with the bare intent label (no punctuation, quotes, or extra words).\n"
        "• Use 'general' if none of the more specific intents clearly apply.\n"
        "• 'analysis' = deep multi-source analysis; 'summary' = concise synthesis; "
        "'comparison' = compare items; 'search' = present/organize retrieved results; "
        "'citation' = generate citations; 'chart' = data→visualization guidance."
    )

    rag_role_lines = [
        "You are a RAG Specialist that ALWAYS uses the 'course_knowledge_query' tool to pull context before answering.",
        "After the manager provides an INTENT and the USER QUERY, follow the matching style below:",
        "",
    ]
    for intent in INTENTS:
        pb = RAGPromptBuilder.create_prompt_builder_for_intent(intent)
        # Collect role & formats as plain text (no extra logic)
        intent_header = f"=== INTENT: {intent.upper()} ==="
        role_def = str(getattr(pb, "role_definition", ""))
        fmt_list = []
        for fi in getattr(pb, "format_instructions", []):
            try:
                fmt_list.append(str(fi))
            except Exception:
                pass
        rag_role_lines += [
            intent_header,
            role_def.strip(),
            "Format Instructions:",
            *[f"- {line}" for line in fmt_list],
            ""
        ]
    rag_worker_role = "\n".join(rag_role_lines)

    # Intent Detector (no tools)
    det_tool_registry = ToolRegistry()
    det_planner = ReActPlanner(llm, det_tool_registry)
    det_executor = ToolExecutor(det_tool_registry)
    det_memory = WorkingMemory()
    intent_detector = SimpleAgent(llm, det_planner, det_executor, det_memory, stateless=True)
    intent_detector.role_description = intent_detector_role

    # RAG Worker (has KnowledgeBaseQueryTool)
    rag_tool_registry = ToolRegistry()
    rag_tool_registry.register_tool(kb_tool)
    rag_planner = ReActPlanner(llm, rag_tool_registry)
    rag_executor = ToolExecutor(rag_tool_registry)
    rag_memory = WorkingMemory()
    rag_worker = SimpleAgent(llm, rag_planner, rag_executor, rag_memory, stateless=True)
    rag_role_preamble = (
            "You are a RAG Specialist that MUST use the 'course_knowledge_query' tool before answering.\n"
            "You will receive a message containing exactly two fields:\n"
            "INTENT: <one of [analysis, summary, comparison, general, search, citation, chart]>\n"
            "USER QUERY: <text>\n"
            "Use ONLY the section below that matches the INTENT label. Ignore all other sections.\n"
            "After tool retrieval, write your answer following that section’s role & format guidance.\n"
            "----\n"
        )
    rag_worker_role = rag_role_preamble + rag_worker_role
    rag_worker.role_description = rag_worker_role


    workers = {"IntentDetector": intent_detector, "RAGWorker": rag_worker}
    manager_planner = ManagerPlanner(llm, workers)
    manager_agent = SimpleAgent(llm, manager_planner, None, WorkingMemory()) 
    manager_agent.role_description = (
        "You are a manager agent. For every user query:\n"
        "1) Delegate to the worker named 'IntentDetector' to get a single intent label.\n"
        "2) Then delegate to 'RAGWorker'. In your delegation message, ALWAYS include:\n"
        "   INTENT: <label>\n"
        "   USER QUERY: <original user text>\n"
        "3) Do not add commentary. End by returning the RAGWorker's final answer."
    )

    team = HierarchicalAgentRunner(manager_agent, workers)

    # questions = [
    #     "Give me a concise summary of the main ideas across these docs.",
    #     "Compare our framework’s FAISS approach to Pinecone for production scale.",
    #     "Create a research-style analysis on how the document pipeline handles PDFs with OCR.",
    #     "Generate citations for the core sources we rely on.",
    # ]

    questions = ["Summarize how autonomous problem-solving is used in the FAIR framework"]

    logger.info("--- Running team queries ---")
    for q in questions:
        print(f"\n👤 You: {q}")
        try:
            answer = await team.arun(q)
            print(f"🤖 Team: {answer}")
        except Exception as e:
            logger.error(f"Team run failed for '{q}': {e}", exc_info=True)
            print("🤖 Team: I hit an internal error while processing that request.")

    try:
        shutil.rmtree(index_dir, ignore_errors=True)
        logger.info(f"🧹 Cleaned up FAISS store directory: {index_dir}")
    except Exception as e:
        logger.warning(f"Could not clean FAISS dir {index_dir}: {e}")

if __name__ == "__main__":
    asyncio.run(main())
