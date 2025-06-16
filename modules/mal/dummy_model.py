from fair_llm.core.interfaces.llm import AbstractChatModel
from fair_llm.core.types import Message

class DummyChatModel(AbstractChatModel):
    def invoke(self, messages, **kwargs):
        return Message(role="assistant", content="Hello!")

    async def ainvoke(self, messages, **kwargs):
        return self.invoke(messages, **kwargs)

    def stream(self, messages, **kwargs):
        yield self.invoke(messages, **kwargs)

    async def astream(self, messages, **kwargs):
        yield self.invoke(messages, **kwargs)

    def get_model_capabilities(self):
        return {"function_calling": False}