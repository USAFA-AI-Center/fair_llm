from fair_llm.core.interfaces.memory import AbstractVectorStore
from fair_llm.core.types import Document
import numpy as np

class InMemoryVectorStore(AbstractVectorStore):
    def __init__(self):
        self.store = []  # list of (embedding, Document)

    def add_documents(self, documents: list):
        for doc in documents:
            embedding = [1.0] * 10  # dummy 10-dim vector
            self.store.append((embedding, doc))

    async def aadd_documents(self, documents: list):
        self.add_documents(documents)

    def similarity_search(self, query_embedding: list, top_k: int = 5):
        ranked = sorted(self.store, key=lambda x: -np.dot(query_embedding, x[0]))
        return [doc for _, doc in ranked[:top_k]]

    async def asimilarity_search(self, query_embedding: list, top_k: int = 5):
        return self.similarity_search(query_embedding, top_k)