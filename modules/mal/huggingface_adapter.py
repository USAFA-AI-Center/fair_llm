import asyncio

try:
    import torch
    TORCH_INSTALLED = True
except ImportError:
    TORCH_INSTALLED = False

from typing import List, Dict, Any, AsyncIterator, Iterator, Optional



try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    TRANSFORMERS_INSTALLED = True
except ImportError:
    TRANSFORMERS_INSTALLED = False

from core.interfaces.llm import AbstractChatModel
from core.message import Message

class HuggingFaceAdapter(AbstractChatModel):
    """
    An adapter for running local Hugging Face chat models.

    This adapter uses the Hugging Face `transformers` library to load and run
    causal language models for chat-based interactions. It is designed to be
    a generic wrapper for instruction-tuned models that support the chat
    template format.

    Attributes:
        model_name (str): The Hugging Face model identifier.
        model: The loaded transformer model.
        tokenizer: The loaded tokenizer for the model.
        generator: The transformers pipeline for text generation.
    """

    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.1", **kwargs):
        """
        Initializes the HuggingFaceAdapter.

        Args:
            model_name (str): The name of the model to load from Hugging Face Hub.
            **kwargs: Additional keyword arguments to pass to the pipeline constructor,
                      such as `device_map` or `torch_dtype`.
        """
        self.model_name = model_name
        print(f"Initializing HuggingFaceAdapter with model: {self.model_name}")

        if not TORCH_INSTALLED:
            raise ImportError(
                "The 'torch' library is not installed. "
                "Please install it with 'pip install torch torchvision torchaudio' to use this adapter."
            )

        if not TRANSFORMERS_INSTALLED:
            raise ImportError(
                "The 'transformers' library is not installed. "
                "Please install it with 'pip install transformers' to use this adapter."
                "Also recommended: 'pip install datasets tokenizers accelerate'"
            )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Default to float16 for better performance on consumer GPUs
        torch_dtype = kwargs.pop("torch_dtype", torch.float16)
        # Automatically use available GPUs
        device_map = kwargs.pop("device_map", "auto")

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            device_map=device_map
        )
        
        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            **kwargs
        )
        print("✅ Hugging Face model and pipeline initialized.")

    def invoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Performs a synchronous chat completion.

        Args:
            messages (List[Message]): A list of messages forming the conversation history.
            **kwargs: Additional kwargs to pass to the generator pipeline.

        Returns:
            A single Message object from the assistant.
        """
        prompt = self._format_prompt(messages)
        
        # Default generation parameters can be set here
        max_new_tokens = kwargs.pop("max_new_tokens", 256)
        
        # The pipeline returns a list of dictionaries
        result = self.generator(prompt, max_new_tokens=max_new_tokens, **kwargs)
        
        # Extract only the newly generated text
        assistant_response = result[0]['generated_text'][len(prompt):]
        
        return Message(role="assistant", content=assistant_response.strip())

    async def ainvoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Performs an asynchronous chat completion by running the synchronous
        'invoke' method in a separate thread.
        """
        return await asyncio.to_thread(self.invoke, messages, **kwargs)

    def stream(self, messages: List[Message], **kwargs) -> Iterator[Message]:
        """
        Note: True streaming with Hugging Face pipelines is more complex and
        often requires a custom TextStreamer. This is a non-streaming
        placeholder that yields the final result in a single chunk.
        """
        yield self.invoke(messages, **kwargs)

    async def astream(self, messages: List[Message], **kwargs) -> AsyncIterator[Message]:
        """
        Note: See synchronous `stream` method. This is a non-streaming placeholder.
        """
        result = await self.ainvoke(messages, **kwargs)
        yield result

    def _format_prompt(self, messages: List[Message]) -> str:
        """
        Formats a list of Message objects into a string using the model's
        specific chat template.
        """
        chat_history = [msg.to_dict() for msg in messages]
        # apply_chat_template is the correct way to format prompts for chat models
        return self.tokenizer.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=True)

    def get_model_capabilities(self) -> Dict[str, Any]:
        """Returns a dictionary of the model's capabilities."""
        return {
            "function_calling": False, # Most open models do not support native function calling
            "streaming": False,      # Set to True if you implement a real streamer
            "tool_calling": False
        }