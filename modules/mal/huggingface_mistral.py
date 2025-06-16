from fair_llm.core.interfaces.llm import AbstractChatModel
from fair_llm.core.types import Message

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

class HFChatModel(AbstractChatModel):
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct-v0.1", device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
        self.generator = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer, device=device or 0)

    def invoke(self, messages, **kwargs):
        prompt = self._format(messages)
        result = self.generator(prompt, max_new_tokens=256)[0]["generated_text"]
        return Message(role="assistant", content=result)

    async def ainvoke(self, messages, **kwargs):
        return self.invoke(messages, **kwargs)

    def stream(self, messages, **kwargs):
        yield self.invoke(messages, **kwargs)

    async def astream(self, messages, **kwargs):
        yield self.invoke(messages, **kwargs)

    def _format(self, messages):
        return "\n".join([f"{msg.role}: {msg.content}" for msg in messages if msg.content])

    def get_model_capabilities(self):
        return {"function_calling": False}