"""Demo: RAG chunking, metadata filters, and incremental indexing in an agent loop.

Run with:
    PYTHONPATH=. python demos/demo_rag_chunking_filters_incremental.py
"""

import asyncio

from demo_agentic_support import ScriptedChatModel, build_agent, react_json
from fairlib import (
    AbstractTool,
    Document,
    InMemoryVectorStore,
    SimpleRetriever,
)
from fairlib.utils.document_processor import DocumentProcessor


class FilteredRagTool(AbstractTool):
    """Agent tool that scopes retrieval with metadata filters."""

    name = "filtered_rag_query"
    description = "Queries the demo RAG store. Input format: '<topic>|<query>'."

    def __init__(self, retriever: SimpleRetriever) -> None:
        self.retriever = retriever

    def use(self, tool_input: str) -> str:
        topic, _, query = tool_input.partition("|")
        topic = topic.strip()
        query = query.strip() or tool_input
        documents = self.retriever.retrieve(query, top_k=3, metadata_filter={"topic": topic})
        if not documents:
            return f"No context found for topic={topic!r}."
        return "\n".join(document.page_content for document in documents)


async def main() -> None:
    processor = DocumentProcessor(
        {
            "files_directory": "./files",
            "supported_extensions": {".txt"},
            "max_chunk_chars": 45,
            "chunking_strategy": "sentence",
        }
    )
    text = "Algebra studies symbols. Geometry studies shapes. Poetry studies language."
    print("Sentence chunks:", processor.split_text(text))
    print("Fixed chunks:", processor.split_text(text, strategy="fixed", max_chars=20))

    store = InMemoryVectorStore()
    store.add_documents(
        [
            Document("Algebra context: variables and equations.", {"topic": "math"}),
            Document("Geometry context: shapes and proofs.", {"topic": "math"}),
        ]
    )
    # Incremental update: append new documents without rebuilding the store.
    store.add_documents([Document("Poetry context: meter and imagery.", {"topic": "literature"})])

    retriever = SimpleRetriever(store)
    print("Math-only retrieval:", [d.page_content for d in retriever.retrieve("context", metadata_filter={"topic": "math"})])
    print("Hybrid preload:", retriever.retrieve_hybrid("context", preload_k=1, explore_k=3).preloaded[0])

    llm = ScriptedChatModel(
        [
            react_json("filtered_rag_query", "math|What does geometry study?", "Use the scoped RAG tool for math context."),
            react_json("final_answer", "Geometry studies shapes and proofs in the math context.", "The filtered retrieval returned the relevant math chunk."),
        ]
    )
    agent = build_agent(llm, [FilteredRagTool(retriever)])
    print("Agent answer:", await agent.arun("Using only math documents, what does geometry study?"))


if __name__ == "__main__":
    asyncio.run(main())
