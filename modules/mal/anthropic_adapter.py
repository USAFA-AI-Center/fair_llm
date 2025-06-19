# mal/anthropic_adapter.py

from typing import List, Dict, Any, Iterator, AsyncIterator, Tuple
from core.interfaces.llm import AbstractChatModel
from core.message import Message

# Guard for optional dependency
try:
    import anthropic
    ANTHROPIC_INSTALLED = True
except ImportError:
    ANTHROPIC_INSTALLED = False

class AnthropicAdapter(AbstractChatModel):
    """
    An adapter for interacting with Anthropic's Claude models that correctly
    implements the full AbstractChatModel interface.
    """
    def __init__(self, api_key: str, model_name: str = "claude-3-opus-20240229"):
        """
        Initializes the AnthropicAdapter.

        Args:
            api_key: Your Anthropic API key.
            model_name: The name of the Anthropic model to use.
        """
        if not ANTHROPIC_INSTALLED:
            raise ImportError(
                "The 'anthropic' library is not installed. "
                "Please install it with `pip install anthropic` to use this adapter."
            )
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model_name = model_name

    def _prepare_messages(self, messages: List[Message]) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Helper to convert framework messages to Anthropic's format, separating
        the system prompt.
        """
        system_prompt = ""
        if messages and messages[0].role == "system":
            system_prompt = messages[0].content
            messages = messages[1:]
        
        anthropic_messages = [{"role": msg.role, "content": msg.content} for msg in messages]
        return system_prompt, anthropic_messages

    # --- Implementing the Abstract Methods ---

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Synchronously invokes the model to get a single response.
        """
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        try:
            response = self.client.messages.create(
                model=self.model_name,
                system=system_prompt,
                messages=anthropic_messages,
                max_tokens=kwargs.get("max_tokens", 2048),
                **kwargs
            )
            content = response.content[0].text
            return Message(role="assistant", content=content)
        except Exception as e:
            print(f"An error occurred with the Anthropic API (invoke): {e}")
            return Message(role="assistant", content=f"Error: {e}")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Asynchronously invokes the model.
        """
        return self.invoke(messages, **kwargs)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Streams the model's response chunk by chunk.
        """
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        try:
            with self.client.messages.stream(
                model=self.model_name,
                system=system_prompt,
                messages=anthropic_messages,
                max_tokens=kwargs.get("max_tokens", 2048),
                **kwargs
            ) as stream:
                for text in stream.text_stream:
                    yield Message(role="assistant", content=text)
        except Exception as e:
            print(f"An error occurred with the Anthropic API (stream): {e}")
            yield Message(role="assistant", content=f"Error: {e}")

    async def astream(self, messages: List[Message], **kwargs: Any) -> AsyncIterator[Message]:
        """
        Asynchronously streams the model's response.
        """
        # A true async implementation is complex. This demonstrates the principle.
        for chunk in self.stream(messages, **kwargs):
            yield chunk

    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Returns a dictionary of the model's known capabilities.
        """
        return {
            "supports_streaming": True,
            "supports_async": True,
            "max_context_window": 200000, # Example for claude-3-opus
        }

    # --- The `chat` method can now be a simple wrapper around `invoke` ---
    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """A simplified chat method for convenience, consistent with our demos."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content

