"""
PDF RAG Agent Demo using FAIR-LLM
---------------------------------
Demonstrates a Retrieval-Augmented Generation pipeline over historical PDFs.
"""

import asyncio
import pdfplumber
from fair_llm.api import *

# Step 1: Load PDF and chunk into documents
def load_and_chunk_pdf(filepath, chunk_size=500, overlap=50):
    with pdfplumber.open(filepath) as pdf:
        text = "\n".join([page.extract_text() or "" for page in pdf.pages])
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(Document(page_content=chunk, metadata={"source": filepath}))
    return chunks

# Step 2: Embed and store
def build_vector_store(documents):
    embedder = DummyEmbedder()  # swap with real embedder later
    store = InMemoryVectorStore()
    for doc in documents:
        store.add_documents([doc])
    retriever = SimpleRetriever(embedder, store)
    return retriever, embedder, store

# Step 3: Dummy memory and executor
class DummyMemory:
    def __init__(self): self.messages = []
    async def aadd_message(self, msg): self.messages.append(msg)
    async def aget_messages(self, limit=None): return self.messages[-limit:] if limit else self.messages
    async def aclear(self): self.messages = []

class DirectExecutor(AbstractActionExecutor):
    def execute_tool(self, name, args, reg): return reg.get_tool(name).execute(**args)
    async def aexecute_tool(self, name, args, reg): return self.execute_tool(name, args, reg)

# Step 4: Assemble and run the agent
async def run_agent_query(filepath, query):
    docs = load_and_chunk_pdf(filepath)
    retriever, embedder, store = build_vector_store(docs)

    memory = DummyMemory()
    planner = ReActPlanner()
    perception = EchoPreprocessor()
    executor = DirectExecutor()
    tool_registry = InMemoryToolRegistry()
    tool_registry.register_tool(calculator)

    # Use dummy model for demonstration
    llm = DummyChatModel()  # Replace with HFChatModel for real analysis

    agent = SimpleAgent(
        llm=llm,
        memory=memory,
        tool_registry=tool_registry,
        action_executor=executor,
        perception=perception,
        planner=planner
    )

    # Feed context from retriever
    context = retriever.retrieve(query, top_k=3)
    for doc in context:
        await memory.aadd_message(Message(role="system", content=doc.page_content))

    # Ask agent the question
    print(f"🔍 Asking: {query}")
    response = await agent.arun(query)
    print(f"🤖 Agent Response: {response}")

if __name__ == "__main__":
    filepath = "path_to_historical.pdf"  # <-- Replace this with actual PDF path
    query = "What were the causes of the civil unrest in 1863?"
    asyncio.run(run_agent_query(filepath, query))