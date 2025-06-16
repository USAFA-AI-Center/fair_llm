from fair_llm.core.interfaces.memory import AbstractEmbeddingModel

class DummyEmbedder(AbstractEmbeddingModel):
    def embed_documents(self, texts):
        return [[1.0] * 10 for _ in texts]

    async def aembed_documents(self, texts):
        return self.embed_documents(texts)

    def embed_query(self, text):
        return [1.0] * 10

    async def aembed_query(self, text):
        return self.embed_query(text)