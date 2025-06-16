from fair_llm.core.interfaces.memory import AbstractRetriever
from fair_llm.core.interfaces.memory import AbstractEmbeddingModel
from fair_llm.core.interfaces.memory import AbstractVectorStore
from fair_llm.core.types import Document

class SimpleRetriever(AbstractRetriever):
    def __init__(self, embedder: AbstractEmbeddingModel, vector_store: AbstractVectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5, **kwargs):
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.similarity_search(query_vec, top_k)

    async def aretrieve(self, query: str, top_k: int = 5, **kwargs):
        query_vec = await self.embedder.aembed_query(query)
        return await self.vector_store.asimilarity_search(query_vec, top_k)