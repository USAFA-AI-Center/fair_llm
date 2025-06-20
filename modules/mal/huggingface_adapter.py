
# modules/mal/huggingface_adapter.py

"""
huggingface_adapter_fully_documented.py

A flexible adapter for running local Hugging Face transformer models as chat agents.
This module supports full precision and quantized models (via bitsandbytes),
streaming output, and CLI interaction. It wraps HuggingFace's transformers pipeline
into an interface that is agent-ready.

This module also includes:
- A CLI tool for interactive conversation with a model
- Alias-based model lookup
- Proper prompt formatting for chat models (with fallback)
"""

import asyncio
import sys
import argparse
from typing import List, Dict, Any, AsyncIterator, Iterator, Optional

# Import critical dependencies, detect install state
try:
    import torch
    TORCH_INSTALLED = True
except ImportError:
    TORCH_INSTALLED = False

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TextStreamer,
        pipeline,
        BitsAndBytesConfig
    )
    TRANSFORMERS_INSTALLED = True
except ImportError:
    TRANSFORMERS_INSTALLED = False

from core.interfaces.llm import AbstractChatModel
from core.message import Message

# Optional aliases for popular models
MODEL_REGISTRY = {
    
    # --- Dolphin Models ---
    "dolphin3-llama32-3b": "cognitivecomputations/Dolphin3.0-Llama3.2-3B",
    "dolphin3-llama31-8b": "cognitivecomputations/Dolphin3.0-Llama3.1-8B",
    "dolphin3-qwen25-0.5b": "cognitivecomputations/Dolphin3.0-Qwen2.5-0.5B",
    "dolphin3-qwen25-3b": "cognitivecomputations/Dolphin3.0-Qwen2.5-3b",
    "dolphin27-mixtral-8x7b": "cognitivecomputations/dolphin-2.7-mixtral-8x7b",

    # --- Mistral / Mixtral ---
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.1",
    "mistral-8b": "mistralai/Ministral-8B-Instruct-2410",
    "openhermes": "teknium/OpenHermes-2.5-Mistral-7B",
    "nous": "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO",

    # --- Tiny and Fast Models ---
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "phi": "microsoft/phi-2",

    # --- LLaMA 2 and 3 ---
    "llama2-7b": "meta-llama/Llama-2-7b-chat-hf",
    "llama2-13b": "meta-llama/Llama-2-13b-chat-hf",
    "llama3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "llama3-70b": "meta-llama/Meta-Llama-3-70B-Instruct",

    # --- Zephyr / RedPajama / DeepSeek ---
    "zephyr": "HuggingFaceH4/zephyr-7b-beta",
    "redpajama": "togethercomputer/RedPajama-INCITE-Chat-3B-v1",
    "deepseek-coder": "deepseek-ai/deepseek-coder-6.7b-instruct",

    # --- Reka R1 Family ---
    "reka-r1": "reka-ai/R1",
    "reka-mini": "reka-ai/R1-Mini",

    # --- Other Good Models ---
    "openchat": "openchat/openchat-3.5-1210",
    "gemma": "google/gemma-7b-it",
}


class HuggingFaceAdapter(AbstractChatModel):
    """
    Adapter for HuggingFace transformer models used in chat-style interactions.

    Features:
    - Loads models from HuggingFace Hub or local disk.
    - Optionally supports 4-bit quantization using bitsandbytes.
    - Optional streaming via TextStreamer.
    - Compatible with FAIR-LLM agent interface.
    """

    def __init__(self, model_name: str = "dolphin3-llama32-3b", quantized: bool = False, stream: bool = False, **kwargs):
        # Use alias if defined
        self.model_name = MODEL_REGISTRY.get(model_name.lower(), model_name)
        self.verbose = kwargs.pop("verbose", True)
        self.enable_streaming = stream

        if not TORCH_INSTALLED or not TRANSFORMERS_INSTALLED:
            raise ImportError("This adapter requires both 'torch' and 'transformers' libraries.")

        if self.verbose:
            print(f"🔧 Loading HuggingFace model: {self.model_name} (quantized={quantized}, stream={stream})")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # Default device and precision
        torch_dtype = kwargs.pop("torch_dtype", torch.float16)
        device_map = kwargs.pop("device_map", "auto")

        # Load the model (either quantized or full-precision)
        if quantized:
            quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, device_map=device_map, quantization_config=quant_config
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=torch_dtype, device_map=device_map
            )

        # Default generation settings
        self.default_gen_kwargs = {
            "max_new_tokens": kwargs.pop("max_new_tokens", 256),
            "temperature": kwargs.pop("temperature", 0.7),
            "top_p": kwargs.pop("top_p", 0.9),
            "do_sample": kwargs.pop("do_sample", True)
        }

        # Optional: use a streamer for real-time output
        if self.enable_streaming:
            self.streamer = TextStreamer(self.tokenizer)
            self.default_gen_kwargs["streamer"] = self.streamer
        else:
            self.streamer = None

        # Load pipeline (text-generation)
        self.generator = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer, **kwargs)

    def invoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Synchronously generates a chat response given message history.
        """
        prompt = self._format_prompt(messages)
        generation_args = {**self.default_gen_kwargs, **kwargs}
        result = self.generator(prompt, **generation_args)
        assistant_reply = result[0]['generated_text'][len(prompt):].strip()
        return Message(role="assistant", content=assistant_reply)

    async def ainvoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Async version of invoke, using a background thread.
        """
        return await asyncio.to_thread(self.invoke, messages, **kwargs)

    def stream(self, messages: List[Message], **kwargs) -> Iterator[Message]:
        """
        Initiates a streamed chat response. Output is streamed directly to console.
        """
        if not self.enable_streaming or not self.streamer:
            raise NotImplementedError("Streaming not enabled for this instance")
        self.invoke(messages, **kwargs)
        yield Message(role="assistant", content="[streamed output above]")

    async def astream(self, messages: List[Message], **kwargs) -> AsyncIterator[Message]:
        """
        Async streaming fallback (same as ainvoke).
        """
        result = await self.ainvoke(messages, **kwargs)
        yield result

    def _format_prompt(self, messages: List[Message]) -> str:
        """
        Formats prompt using tokenizer template if available, or a fallback.
        """
        try:
            chat_history = [msg.to_dict() for msg in messages]
            return self.tokenizer.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=True)
        except AttributeError:
            return "\n".join(f"{msg.role}: {msg.content}" for msg in messages)

    def get_model_capabilities(self) -> Dict[str, Any]:
        return {
            "function_calling": False,
            "streaming": self.enable_streaming,
            "tool_calling": False
        }

# --- CLI Interface for Testing the Adapter ---
def run_cli():
    """
    Simple command-line interface to interact with a local LLM using the adapter.
    """
    parser = argparse.ArgumentParser(description="Run HuggingFace LLM in CLI")
    parser.add_argument("--model", type=str, default="mistral", help="Model name or alias")
    parser.add_argument("--quant", action="store_true", help="Use quantized (4-bit) model")
    parser.add_argument("--stream", action="store_true", help="Enable streaming output")
    args = parser.parse_args()

    print(f"🤖 Using model: {args.model} (quantized={args.quant})")
    adapter = HuggingFaceAdapter(model_name=args.model, quantized=args.quant, stream=args.stream)

    print("\nType 'exit' to quit.\n")
    loop = asyncio.get_event_loop()

    try:
        while True:
            user_input = input("You: ")
            if user_input.lower() in ["exit", "quit"]:
                break
            user_message = Message(role="user", content=user_input)
            response = loop.run_until_complete(adapter.ainvoke([user_message]))
            print(f"Assistant: {response.content}\n")
    except KeyboardInterrupt:
        print("\n👋 Exiting...")

if __name__ == "__main__":
    run_cli()