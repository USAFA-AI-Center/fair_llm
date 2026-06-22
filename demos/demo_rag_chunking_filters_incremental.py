"""Demo: RAG chunking strategies, metadata filters, and incremental indexing."""

from fairlib.core.types import Document
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.utils.document_processor import DocumentProcessor

processor = DocumentProcessor({
    "files_directory": "./files",
    "supported_extensions": {".txt"},
    "max_chunk_chars": 45,
    "chunking_strategy": "sentence",
})

text = "Algebra studies symbols. Geometry studies shapes. Poetry studies language."
print("Sentence chunks:", processor.split_text(text))
print("Fixed chunks:", processor.split_text(text, strategy="fixed", max_chars=20))

store = InMemoryVectorStore()
store.add_documents([
    Document("Algebra context", {"topic": "math"}),
    Document("Geometry context", {"topic": "math"}),
])
# Incremental update: append new documents without rebuilding the store.
store.add_documents([Document("Poetry context", {"topic": "literature"})])

retriever = SimpleRetriever(store)
print("Math only:", [d.page_content for d in retriever.retrieve("context", metadata_filter={"topic": "math"})])
print("Hybrid preload:", retriever.retrieve_hybrid("context", preload_k=1, explore_k=3).preloaded[0])
