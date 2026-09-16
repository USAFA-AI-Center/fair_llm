"""Settings-driven registry and factory for MAL model adapters."""

from typing import Callable, Dict, List, Union

from fairlib.core.config import settings
from fairlib.core.config_schemas import AppSettings, ModelSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel, AbstractLanguageModel
from fairlib.core.interfaces.model_manager import AbstractModelManager
from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter
from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
from fairlib.modules.mal.openai_adapter import OpenAIAdapter

Model = Union[AbstractChatModel, AbstractLanguageModel]
AdapterFactory = Callable[..., Model]

_PROVIDERS: Dict[str, AdapterFactory] = {
    "openai": OpenAIAdapter,
    "anthropic": AnthropicAdapter,
    "ollama": OllamaAdapter,
    "huggingface": HuggingFaceAdapter,
    "hf": HuggingFaceAdapter,
    "local": HuggingFaceAdapter,
    "load_balancer": LoadBalancerAdapter,
    "loadbalancer": LoadBalancerAdapter,
}


class ModelManager(AbstractModelManager):
    """Resolve configured model aliases into cached MAL adapters."""

    def __init__(self, app_settings: AppSettings = settings) -> None:
        self.settings = app_settings
        self._models: Dict[str, Model] = {}

    def list_models(self) -> List[str]:
        """Return configured model aliases in settings order."""
        return list(self.settings.models)

    def get_model(
        self, model_id: str, model_type: str = "chat"
    ) -> Union[AbstractChatModel, AbstractLanguageModel]:
        """Return the cached adapter configured for model_id."""
        if model_type not in {"chat", "text"}:
            raise ConfigurationError(
                f"Unknown model type {model_type!r}; expected 'chat' or 'text'."
            )
        if model_id not in self.settings.models:
            raise ConfigurationError(f"Model {model_id!r} is not configured.")

        model = self._models.get(model_id)
        if model is None:
            model = self._build_model(self.settings.models[model_id])
            self._models[model_id] = model

        expected_type = (
            AbstractChatModel if model_type == "chat" else AbstractLanguageModel
        )
        if not isinstance(model, expected_type):
            raise ConfigurationError(
                f"Model {model_id!r} does not implement the {model_type!r} model interface."
            )
        return model

    def _build_model(self, config: ModelSettings) -> Model:
        provider = config.provider.lower()
        factory = _PROVIDERS.get(provider)
        if factory is None:
            raise ConfigurationError(f"Unsupported model provider {config.provider!r}.")

        kwargs = dict(config.kwargs)
        if provider == "openai":
            kwargs.setdefault("model_name", config.model_name)
            if self.settings.api_keys.openai_api_key:
                kwargs.setdefault("api_key", self.settings.api_keys.openai_api_key)
        elif provider == "anthropic":
            kwargs.setdefault("model_name", config.model_name)
            if self.settings.api_keys.anthropic_api_key:
                kwargs.setdefault("api_key", self.settings.api_keys.anthropic_api_key)
        elif provider == "ollama":
            kwargs.setdefault("model_name", config.model_name)
            options = dict(kwargs.pop("options", {}))
            options.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                options.setdefault("max_tokens", config.max_tokens)
            kwargs["options"] = options
        elif provider in {"huggingface", "hf", "local"}:
            kwargs.setdefault("model_name", config.model_name)
            kwargs.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                kwargs.setdefault("max_new_tokens", config.max_tokens)
        else:
            kwargs.setdefault("model", config.model_name)
            kwargs.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                kwargs.setdefault("max_tokens", config.max_tokens)

        return factory(**kwargs)
