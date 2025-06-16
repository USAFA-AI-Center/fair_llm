from mal.openai_adapter import OpenAIAdapter
from mal.anthropic_adapter import AnthropicAdapter
from mal.local_llama_adapter import OllamaAdapter


def get_model_adapter(model_name: str):
    model_name = model_name.lower()
    if model_name == "openai":
        return OpenAIAdapter()
    elif model_name == "anthropic":
        return AnthropicAdapter()
    elif model_name == "ollama":
        return OllamaAdapter()
    else:
        raise ValueError(f"Unknown model: {model_name}")

# TODO::
#   This registry needs to encode the capabilities of the configured models
#   eg: supports function calling, vision input, specific output formats, context window size
