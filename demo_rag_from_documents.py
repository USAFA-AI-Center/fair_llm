# demo_rag_from_documents.py
import asyncio
import chromadb
from sentence_transformers import SentenceTransformer

"""
This script provides a complete, hands-on tutorial for Retrieval-Augmented
Generation (RAG), a fundamental pattern for creating knowledgeable AI agents.

**The Use Case:**
Imagine you want to build an AI assistant that is an expert on YOUR project's
documentation. The base language model has no knowledge of your specific code or
README files. RAG is the process of providing the LLM with that knowledge at the
moment it's needed.

**The Workflow:**
1.  **Load:** We will load a document (our project's README.md).
2.  **Split:** We'll break the document into smaller, manageable chunks.
3.  **Embed:** We'll convert each chunk into a numerical representation (a vector)
    using an embedding model.
4.  **Store:** We will store these vectors in a specialized database called a
    Vector Store (we'll use ChromaDB).
5.  **Retrieve & Augment:** When a user asks a question, we'll embed their
    question, search the vector store for the most relevant document chunks, and
    provide those chunks to the LLM as context along with the original question.
6.  **Generate:** The LLM, now equipped with the relevant context, generates a
    well-informed answer.

This script demonstrates how to integrate this entire workflow into the
FAIR-LLM framework using the `LongTermMemory` and a custom `RetrieverTool`.
"""

#NOTE: To run this demo, you would need to install a few libraries for handling the vector store and embeddings: pip install chromadb sentence-transformers

# --- Step 1: Import all necessary components ---
from core.config import settings
from mal.openai_adapter import OpenAIAdapter
from action.tools.base import AbstractTool
from action.tools.registry import ToolRegistry
from action.executor import ToolExecutor
from memory.base import WorkingMemory, LongTermMemory
from modules.memory.embedder import AbstractEmbedder
from modules.memory.vector_store import ChromaDBVectorStore
from modules.planning.react_planner import ReActPlanner
from modules.agent.simple_agent import SimpleAgent
from file_content_fetcher import fetch as fetch_file_content

# --- Step 2: Define a custom RetrieverTool ---
# This tool allows the agent to interact with its LongTermMemory.
class RetrieverTool(AbstractTool):
    """A tool for retrieving relevant information from long-term memory."""
    name = "knowledge_retriever"
    description = (
        "Searches your knowledge base for information relevant to the user's query. "
        "Use this when the user asks about specific topics you should know about."
    )

    def __init__(self, memory: LongTermMemory):
        self.memory = memory

    def use(self, query: str) -> str:
        """Performs a similarity search in the long-term memory."""
        print(f"--- Retrieving knowledge for query: '{query}' ---")
        results = self.memory.retrieve_relevant_chunks(query, top_k=3)
        if not results:
            return "Observation: No relevant information found in the knowledge base."
        # Format the results clearly for the LLM.
        return "Observation: The following information was found:\n" + "\n---\n".join(results)

# --- Step 3: Define a real embedder using sentence-transformers ---
class SentenceTransformerEmbedder(AbstractEmbedder):
    """An embedder that uses a sentence-transformer model."""
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(text).tolist()

# A simple text splitter for the demo
def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks

async def main():
    # --- Step 4: Initialize Core RAG and Framework Components ---
    print("Initializing RAG components...")
    llm = OpenAIAdapter(api_key=settings.api_keys.openai_api_key, model_name=settings.models["openai_gpt4"].model_name)
    embedder = SentenceTransformerEmbedder()
    # Using an in-memory ChromaDB client for simplicity
    chroma_client = chromadb.Client()
    vector_store = ChromaDBVectorStore(client=chroma_client, collection_name="readme_rag", embedder=embedder)
    
    # --- Step 5: Load, Split, and Ingest the Document into LongTermMemory ---
    print("Loading and ingesting document into Long-Term Memory...")
    # Fetch the content of the project's README file.
    readme_content = fetch_file_content(
        query="Fetch the README for the RAG demo",
        source_references=['uploaded:usafa-ai-center/fair_llm/USAFA-AI-Center-FAIR_LLM-dc2e9fcee514adb02d7c1f3a597bf05b6f1ca047/README.md']
    )
    
    # Split the document into smaller chunks.
    chunks = split_text(readme_content)
    print(f"Document split into {len(chunks)} chunks.")

    # Create the LongTermMemory instance and add the documents.
    long_term_memory = LongTermMemory(vector_store)
    long_term_memory.add_document(chunks)
    print("✅ Document successfully ingested into Long-Term Memory.")

    # --- Step 6: Create the RAG-Powered Agent ---
    print("\nBuilding the RAG agent...")
    # The agent is given the RetrieverTool to access its new knowledge.
    retriever_tool = RetrieverTool(long_term_memory)
    
    tool_registry = ToolRegistry()
    tool_registry.register_tool(retriever_tool)
    
    planner = ReActPlanner(llm, tool_registry)
    executor = ToolExecutor(tool_registry)
    working_memory = WorkingMemory()
    
    rag_agent = SimpleAgent(llm, planner, executor, working_memory)
    rag_agent.role_description = "You are a helpful AI assistant and an expert on the FAIR-LLM framework. You must use the 'knowledge_retriever' tool to answer questions about the framework."
    print("✅ RAG Agent created.")

    # --- Step 7: Interact with the Agent ---
    print("\n--- Starting Interaction with RAG Agent ---")
    questions = [
        "What are the core principles of the FAIR-LLM framework?",
        "What is the Model Abstraction Layer (MAL) and why is it important?",
        "How does the framework handle security?"
    ]

    for question in questions:
        print(f"\n👤 You: {question}")
        response = await rag_agent.arun(question)
        print(f"🤖 Agent: {response}")

if __name__ == "__main__":
    asyncio.run(main())
