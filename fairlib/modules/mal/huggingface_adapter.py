# fairlib.modules.mal/huggingface_adapter.py

# TODO:: look into multi-GPU inference (v5 functionality)

"""
huggingface_adapter.py

A flexible adapter for running local Hugging Face transformer models as chat agents.
This module supports full precision and quantized models (via bitsandbytes),
streaming output, and CLI interaction. It wraps HuggingFace's transformers pipeline
into an interface that is agent-ready.

This module also includes:
- A CLI tool for interactive conversation with a model
- Alias-based model lookup
- Proper prompt formatting for chat models (with fallback)
- Dual compatibility with transformers v4 and v5
"""

import asyncio
import sys
import argparse
import os
from threading import Thread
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
        TextIteratorStreamer,
        pipeline,
        BitsAndBytesConfig
    )
    TRANSFORMERS_INSTALLED = True
except ImportError:
    TRANSFORMERS_INSTALLED = False

# [v5 CHANGE] Version detection — gates all v5-specific behavior in this module.
# Transformers v5 introduced several breaking changes:
#   - apply_chat_template() may return BatchEncoding instead of str
#   - Jinja2 chat templates reject unexpected dict keys (metadata, None fields)
#   - AsyncTextIteratorStreamer added for true async streaming
#   - attn_implementation kwarg added to from_pretrained()
# We detect the version once at import time so each method can branch accordingly.
# The try/except handles edge cases where transformers is mocked in tests.
TRANSFORMERS_V5 = False
if TRANSFORMERS_INSTALLED:
    try:
        from packaging.version import parse as parse_version
        import transformers
        TRANSFORMERS_V5 = parse_version(transformers.__version__) >= parse_version("5.0.0")
    except Exception:
        pass

from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message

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
    "mistral-nemo": "mistralai/Mistral-Nemo-Instruct-2407",
    "openhermes": "teknium/OpenHermes-2.5-Mistral-7B",
    "nous": "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO",

    # --- Tiny and Fast Models ---
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "phi": "microsoft/phi-2",
    "phi4-mini-r": "microsoft/Phi-4-mini-reasoning",
    "phi4": "microsoft/phi-4",

    # --- LLaMA 2 and 3 ---
    "llama2-7b": "meta-llama/Llama-2-7b-chat-hf",
    "llama2-13b": "meta-llama/Llama-2-13b-chat-hf",
    "llama3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "llama3-70b": "meta-llama/Llama-3.3-70B-Instruct",

    # --- Zephyr / RedPajama / DeepSeek ---
    "zephyr": "HuggingFaceH4/zephyr-7b-beta",
    "redpajama": "togethercomputer/RedPajama-INCITE-Chat-3B-v1",
    "deepseek-coder": "deepseek-ai/deepseek-coder-6.7b-instruct",

    # --- Reka R1 Family ---
    "reka-r1": "reka-ai/R1",
    "reka-mini": "reka-ai/R1-Mini",

    # --- Qwen 2.5 ---
    "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen25-14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen25-coder-7b": "Qwen/Qwen2.5-Coder-7B-Instruct",

    # --- Gemma 2/3 ---
    "gemma": "google/gemma-7b-it",
    "gemma2-9b": "google/gemma-2-9b-it",
    "gemma3-12b": "google/gemma-3-12b-it",

    # --- Other Good Models ---
    "openchat": "openchat/openchat-3.5-1210",
}


class HuggingFaceAdapter(AbstractChatModel):
    """
    Adapter for HuggingFace transformer models used in chat-style interactions.
    Supports both transformers v4 and v5.
    """
    def __init__(self, model_name: str = "dolphin3-llama32-3b",
                 quantized: bool = False, stream: bool = False,
                 auth_token: Optional[str] = None, **kwargs):

        self.model_name = MODEL_REGISTRY.get(model_name.lower(), model_name)
        self.verbose = kwargs.pop("verbose", True)
        self.enable_streaming = stream

        # [v5 CHANGE] HF_TOKEN is the standard env var recognized by huggingface_hub
        # and transformers v5. We check it first, with fallback to the legacy name
        # HUGGING_FACE_HUB_TOKEN for backwards compatibility with older setups.
        self.auth_token = auth_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

        if not TORCH_INSTALLED or not TRANSFORMERS_INSTALLED:
            raise ImportError("This adapter requires both 'torch' and 'transformers' libraries.")

        if self.verbose:
            print(f"Loading HuggingFace model: {self.model_name} (quantized={quantized}, stream={stream})")

        loading_args = {"token": self.auth_token} if self.auth_token else {}

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **loading_args)

        dtype = kwargs.pop("torch_dtype", kwargs.pop("dtype", torch.float16))
        device_map = kwargs.pop("device_map", "auto")

        model_kwargs = {"device_map": device_map, **loading_args}

        if quantized:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=dtype
            )
        else:
            # [v5 CHANGE] In transformers v5, `torch_dtype` was renamed to `dtype`
            # in from_pretrained(). Using the old name emits a deprecation warning.
            if TRANSFORMERS_V5:
                model_kwargs["dtype"] = dtype
            else:
                model_kwargs["torch_dtype"] = dtype

        # [v5 CHANGE] Auto-enable Scaled Dot-Product Attention (SDPA) on v5.
        # v5 exposes the attn_implementation kwarg on from_pretrained(). Setting
        # "sdpa" uses PyTorch's optimized attention kernel for significantly faster
        # inference. This kwarg does not exist in v4 and would cause an error.
        # Users can override via kwargs (e.g., attn_implementation="flash_attention_2").
        if TRANSFORMERS_V5:
            model_kwargs.setdefault("attn_implementation", "sdpa")

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)

        self.default_gen_kwargs = {
            "max_new_tokens": kwargs.pop("max_new_tokens", 256),
            "temperature": kwargs.pop("temperature", 0.7),
            "top_p": kwargs.pop("top_p", 0.9),
            "do_sample": True
        }

        self.generator = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer, **kwargs)

    def _prepare_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """
        Convert Message objects to clean dicts with only populated fields.

        [v5 CHANGE] This method replaces the old Message.to_dict() / asdict() approach.
        The old code dumped every dataclass field, producing dicts like:
            {"role": "user", "content": "hi", "name": None, "tool_calls": None,
             "tool_call_id": None, "metadata": {}}
        In v4, apply_chat_template was lenient and ignored extra keys. In v5, the
        Jinja2 chat templates became strict — unexpected keys like "metadata" or
        None-valued fields cause template rendering errors or get inserted literally
        into the prompt. This method only includes fields that are actually set.
        """
        prepared = []
        for msg in messages:
            msg_dict = {"role": msg.role, "content": msg.content or ""}
            if msg.name:
                msg_dict["name"] = msg.name
            if msg.tool_calls:
                msg_dict["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                msg_dict["tool_call_id"] = msg.tool_call_id
            prepared.append(msg_dict)
        return prepared

    def _format_prompt(self, messages: List[Message]) -> str:
        """
        Formats a list of Message objects into a single, correctly formatted
        prompt string using the tokenizer's chat template.

        [v5 CHANGE] In v4, apply_chat_template(tokenize=False) always returns a
        plain string. In v5, some tokenizers return a BatchEncoding object instead
        (a dict-like with input_ids, attention_mask, etc.). The old code passed
        this directly to the pipeline and crashed. We now check the return type:
          - str -> use directly (v4 behavior, also works on most v5 tokenizers)
          - BatchEncoding (has input_ids) -> decode back to string
          - anything else -> str() fallback
        """
        try:
            chat_history = self._prepare_messages(messages)
            templated = self.tokenizer.apply_chat_template(
                chat_history, tokenize=False, add_generation_prompt=True
            )
            if isinstance(templated, str):
                return templated
            # [v5 CHANGE] Handle BatchEncoding return — decode token ids back to text
            if hasattr(templated, "input_ids"):
                return self.tokenizer.decode(templated.input_ids[0], skip_special_tokens=False)
            return str(templated)
        except Exception:
            # Fallback for models without a chat template
            return "\n".join(f"{msg.role}: {msg.content}" for msg in messages)

    def invoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Synchronously generates a chat response given message history.

        [v5 CHANGE] Uses return_full_text=False instead of the old approach of
        slicing the prompt off by string length: result[0]['generated_text'][len(prompt):]
        That slicing is fragile — if the tokenizer re-encodes the prompt slightly
        differently (which v5 does in some cases), the slice index is wrong and
        output is garbled. return_full_text=False works correctly on both v4 and v5.
        """
        prompt_string = self._format_prompt(messages)

        # [v5 CHANGE] In v5, passing generation kwargs (max_new_tokens, temperature, etc.)
        # as loose arguments alongside the pipeline's built-in generation_config is
        # deprecated. We wrap them in a GenerationConfig object instead. We also set
        # max_length=None to avoid the "both max_new_tokens and max_length set" warning
        # (the model's default generation_config has max_length=20).
        # On v4, we pass all generation kwargs directly as before.
        if TRANSFORMERS_V5:
            from transformers import GenerationConfig
            merged_kwargs = {**self.default_gen_kwargs, **kwargs, "max_length": None}
            gen_config = GenerationConfig(**merged_kwargs)
            result = self.generator(prompt_string, generation_config=gen_config, return_full_text=False)
        else:
            generation_args = {**self.default_gen_kwargs, **kwargs, "return_full_text": False}
            result = self.generator(prompt_string, **generation_args)

        assistant_reply = result[0]['generated_text'].strip()
        return Message(role="assistant", content=assistant_reply)

    async def ainvoke(self, messages: List[Message], **kwargs) -> Message:
        """Async version of invoke, using a background thread."""
        return await asyncio.to_thread(self.invoke, messages, **kwargs)

    def stream(self, messages: List[Message], **kwargs) -> Iterator[Message]:
        """
        Streams chat response tokens using TextIteratorStreamer and a background thread.

        [v5 CHANGE] Replaced the old TextStreamer (which only prints to stdout and
        cannot be iterated) with TextIteratorStreamer (produces an iterable queue).
        A background Thread runs model.generate() while the caller iterates chunks.
        This works on both v4 and v5.
        """
        if not self.enable_streaming:
            raise NotImplementedError("Streaming not enabled for this instance")

        prompt_string = self._format_prompt(messages)
        inputs = self.tokenizer(prompt_string, return_tensors="pt").to(self.model.device)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True)
        generation_args = {**self.default_gen_kwargs, **kwargs}
        generation_args.pop("return_full_text", None)
        generation_args["streamer"] = streamer

        thread = Thread(target=self.model.generate, kwargs={**inputs, **generation_args})
        thread.start()

        for text_chunk in streamer:
            if text_chunk:
                yield Message(role="assistant", content=text_chunk)

        thread.join()

    async def astream(self, messages: List[Message], **kwargs) -> AsyncIterator[Message]:
        """
        Async streaming.

        [v5 CHANGE] Transformers v5 added AsyncTextIteratorStreamer, which is a
        native async iterable — it integrates with "async for" without blocking
        the event loop. On v4, this class does not exist, so we fall back to
        ainvoke() and yield a single complete Message.
        """
        if not self.enable_streaming:
            raise NotImplementedError("Streaming not enabled for this instance")

        # [v5 CHANGE] Use AsyncTextIteratorStreamer for true non-blocking async streaming
        if TRANSFORMERS_V5:
            from transformers import AsyncTextIteratorStreamer

            prompt_string = self._format_prompt(messages)
            inputs = self.tokenizer(prompt_string, return_tensors="pt").to(self.model.device)

            async_streamer = AsyncTextIteratorStreamer(self.tokenizer, skip_prompt=True)
            generation_args = {**self.default_gen_kwargs, **kwargs}
            generation_args.pop("return_full_text", None)
            generation_args["streamer"] = async_streamer

            thread = Thread(target=self.model.generate, kwargs={**inputs, **generation_args})
            thread.start()

            async for text_chunk in async_streamer:
                if text_chunk:
                    yield Message(role="assistant", content=text_chunk)

            thread.join()
        else:
            # [v4 FALLBACK] AsyncTextIteratorStreamer does not exist in v4,
            # so we delegate to ainvoke() and yield a single complete Message.
            result = await self.ainvoke(messages, **kwargs)
            yield result

    def get_model_capabilities(self) -> Dict[str, Any]:
        return {
            "function_calling": False,
            "streaming": self.enable_streaming,
            "tool_calling": False
        }


def run_cli():
    """
    Simple command-line interface to interact with a local LLM using the adapter.
    """
    parser = argparse.ArgumentParser(description="Run HuggingFace LLM in CLI")
    parser.add_argument("--model", type=str, default="mistral-7b", help="Model name or alias")
    parser.add_argument("--quant", action="store_true", help="Use quantized (4-bit) model")
    parser.add_argument("--stream", action="store_true", help="Enable streaming output")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face Hub authentication token.")
    args = parser.parse_args()

    print(f"Using model: {args.model} (quantized={args.quant})")
    adapter = HuggingFaceAdapter(
        model_name=args.model,
        quantized=args.quant,
        stream=args.stream,
        auth_token=args.token
    )

    print("\nType 'exit' to quit.\n")

    history = []
    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ["exit", "quit"]:
                break

            history.append(Message(role="user", content=user_input))

            response = adapter.invoke(history)

            if not args.stream:
                 print(f"Assistant: {response.content}\n")

            history.append(response)

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nAn unexpected error occurred: {e}", file=sys.stderr)

if __name__ == "__main__":
    run_cli()
