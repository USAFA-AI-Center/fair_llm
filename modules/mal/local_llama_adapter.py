# mal/local_llama_adapter.py
"""
This module provides a model adapter for connecting to local language models
served by Ollama.

This adapter requires a running Ollama instance. To run, execute a command like:
`ollama run llama3`

It also requires the 'httpx' library for both sync and async HTTP requests.
Install it with: pip install httpx
"""
import json
from typing import List, Dict, Any, Generator, AsyncGenerator

from core.interfaces.llm import AbstractChatModel
from core.message import Message

# Handle the optional httpx dependency
try:
    import httpx
except ImportError:
    # Set httpx to None if it's not installed. The class will raise an error on instantiation.
    httpx = None


class OllamaAdapter(AbstractChatModel):
    """
    An adapter for interacting with local models via the Ollama API.

    This class handles communication with the Ollama server's `/api/chat`
    endpoint, supporting single-shot, streaming, synchronous, and asynchronous
    interactions.
    """
    def __init__(self, model_name: str = "llama3", host: str = "http://localhost:11434"):
        """
        Initializes the OllamaAdapter.

        Args:
            model_name: The name of the model to use (e.g., "llama3", "mistral").
            host: The URL of the Ollama server.

        Raises:
            ImportError: If the 'httpx' library is not installed.
        """
        if httpx is None:
            raise ImportError(
                "The 'httpx' library is not installed. "
                "Please install it to use OllamaAdapter by running: pip install httpx"
            )
        self.model_name = model_name
        self.api_url = f"{host}/api/chat"
        print(f"✅ OllamaAdapter initialized for model '{self.model_name}' at '{self.api_url}'")

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, synchronous call to the Ollama chat endpoint.
        """
        # Convert our Message objects to the format Ollama expects.
        payload = {
            "model": self.model_name,
            "messages": [msg.to_dict() for msg in messages],
            "stream": False,
            "options": kwargs
        }

        # Use a synchronous client for this method.
        with httpx.Client(timeout=60.0) as client:
            response = client.post(self.api_url, json=payload)
            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)
            
            # The full response from Ollama is a single JSON object.
            full_response_data = response.json()
            assistant_message = full_response_data.get("message", {})
            
            return Message(
                role=assistant_message.get("role", "assistant"),
                content=assistant_message.get("content", "").strip()
            )

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, asynchronous call to the Ollama chat endpoint.
        """
        payload = {
            "model": self.model_name,
            "messages": [msg.to_dict() for msg in messages],
            "stream": False,
            "options": kwargs
        }

        # Use an asynchronous client for this method.
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.api_url, json=payload)
            response.raise_for_status()
            
            full_response_data = response.json()
            assistant_message = full_response_data.get("message", {})

            return Message(
                role=assistant_message.get("role", "assistant"),
                content=assistant_message.get("content", "").strip()
            )

    def stream(self, messages: List[Message], **kwargs: Any) -> Generator[Message, None, None]:
        """
        Creates a synchronous generator that streams chunks of the model's response.
        """
        payload = {
            "model": self.model_name,
            "messages": [msg.to_dict() for msg in messages],
            "stream": True,  # Enable streaming
            "options": kwargs
        }

        # The streaming response is a series of JSON objects separated by newlines.
        with httpx.Client(timeout=60.0) as client:
            with client.stream("POST", self.api_url, json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        delta = chunk.get("message", {}).get("content", "")
                        yield Message(role="assistant", content=delta)

    async def astream(self, messages: List[Message], **kwargs: Any) -> AsyncGenerator[Message, None]:
        """
        Creates an asynchronous generator that streams chunks of the model's response.
        """
        payload = {
            "model": self.model_name,
            "messages": [msg.to_dict() for msg in messages],
            "stream": True, # Enable streaming
            "options": kwargs
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", self.api_url, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        chunk = json.loads(line)
                        delta = chunk.get("message", {}).get("content", "")
                        yield Message(role="assistant", content=delta)

    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Returns a dictionary describing the capabilities of the model.
        """
        # Standard Ollama models do not support OpenAI-style function/tool calling.
        return {"function_calling": False, "tool_calling": False}