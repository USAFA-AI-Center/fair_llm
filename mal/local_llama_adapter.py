# requires local ollama run: "ollama run llama3"
import requests
from core.message import Message
from core.interfaces import AbstractChatModel


class OllamaAdapter(AbstractChatModel):
    def __init__(self, model_name="llama3", host="http://localhost:11434"):
        self.model_name = model_name
        self.host = host

    def invoke(self, messages, **kwargs):
        prompt = "\n".join([f"{m.role.capitalize()}: {m.content}" for m in messages]) + "\nAssistant:"
        response = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
            },
            timeout=30
        )
        response.raise_for_status()
        data = response.json()
        return Message(role="assistant", content=data["response"])
