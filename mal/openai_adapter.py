from openai import OpenAI

from core.interfaces import AbstractChatModel
from core.message import Message


class OpenAIAdapter(AbstractChatModel):
    def __init__(self, model="gpt-4o"):  # Use best available
        self.client = OpenAI()
        self.model = model

    def invoke(self, messages, **kwargs):
        formatted = [{"role": m.role, "content": m.content} for m in messages]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=formatted,
            temperature=kwargs.get("temperature", 0.7),
        )
        content = response.choices[0].message.content
        return Message(role="assistant", content=content)
