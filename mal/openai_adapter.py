# mal/openai_adapter.py

import openai
from typing import List, Dict, Any, AsyncIterator, Iterator
from core.message import Message
from core.interfaces.llm import AbstractChatModel

# Guard for optional dependency
try:
    import openai
    OPENAI_INSTALLED = True
except ImportError:
    OPENAI_INSTALLED = False

class OpenAIAdapter(AbstractChatModel):
    """
    An adapter for interacting with OpenAI's chat models that correctly
    implements the full AbstractChatModel interface.
    """
    def __init__(self, api_key: str, model_name: str = "gpt-4-turbo-preview"):
        """
        Initializes the OpenAIAdapter.

        Args:
            api_key: Your OpenAI API key.
            model_name: The name of the OpenAI model to use.
        """
        if not OPENAI_INSTALLED:
            raise ImportError(
                "The 'openai' library is not installed. "
                "Please install it with `pip install openai` to use this adapter."
            )
        self.client = openai.OpenAI(api_key=api_key)
        self.model_name = model_name

    def _prepare_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """Helper to convert framework messages to OpenAI's format."""
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    # --- Implementing the Abstract Methods ---

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Synchronously invokes the model to get a single response.
        """
        openai_messages = self._prepare_messages(messages)
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=openai_messages,
                **kwargs
            )
            content = response.choices[0].message.content
            return Message(role="assistant", content=content)
        except Exception as e:
            print(f"An error occurred with the OpenAI API (invoke): {e}")
            return Message(role="assistant", content=f"Error: {e}")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Asynchronously invokes the model.
        """
        # A true async implementation would use an async HTTP client.
        # For simplicity, we wrap the sync call.
        return self.invoke(messages, **kwargs)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Streams the model's response chunk by chunk.
        """
        openai_messages = self._prepare_messages(messages)
        try:
            stream = self.client.chat.completions.create(
                model=self.model_name,
                messages=openai_messages,
                stream=True,
                **kwargs
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield Message(role="assistant", content=delta)
        except Exception as e:
            print(f"An error occurred with the OpenAI API (stream): {e}")
            yield Message(role="assistant", content=f"Error: {e}")

    async def astream(self, messages: List[Message], **kwargs: Any) -> AsyncIterator[Message]:
        """
        Asynchronously streams the model's response.
        """
        # A true async implementation is complex and requires an async HTTP library.
        # This basic generator demonstrates the principle.
        for chunk in self.stream(messages, **kwargs):
            yield chunk

    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Returns a dictionary of the model's known capabilities.
        """
        # This can be expanded with more details from the model API if needed.
        return {
            "supports_streaming": True,
            "supports_async": True,
            "max_context_window": 128000, # Example for gpt-4-turbo
        }

    # --- The `chat` method can now be a simple wrapper around `invoke` ---
    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """A simplified chat method for convenience, consistent with our demos."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content

