import os
from anthropic import Anthropic
from core.message import Message
from core.interfaces import AbstractChatModel


class AnthropicAdapter(AbstractChatModel):
    def __init__(self):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def invoke(self, messages, **kwargs):
        # Claude requires system + user turns formatted this way
        prompt = "\n\n".join([f"{m.role.upper()}: {m.content}" for m in messages if m.role in ["user", "assistant"]])

        response = self.client.messages.create(
            model="claude-3-opus-20240229",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )

        return Message(role="assistant", content=response.content[0].text)
