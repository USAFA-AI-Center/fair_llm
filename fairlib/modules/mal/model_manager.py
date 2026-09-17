"""Settings-driven registry and factory for MAL model adapters."""

from collections.abc import Mapping
from importlib import import_module
from inspect import signature
from threading import Lock
from typing import Callable, Dict, List, Tuple, Union

from fairlib.core.config import settings
from fairlib.core.config_schemas import AppSettings, ModelSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    AbstractLanguageModel,
    _credential_option_path,
)
from fairlib.core.interfaces.model_manager import AbstractModelManager

Model = Union[AbstractChatModel, AbstractLanguageModel]
AdapterFactory = Callable[..., Model]
LazyFactory = Tuple[str, str]

_PROVIDERS: Dict[str, Union[AdapterFactory, LazyFactory]] = {
    "openai": ("fairlib.modules.mal.openai_adapter", "OpenAIAdapter"),
    "anthropic": ("fairlib.modules.mal.anthropic_adapter", "AnthropicAdapter"),
    "gemini": ("fairlib.modules.mal.gemini_adapter", "GeminiAdapter"),
    "ollama": ("fairlib.modules.mal.local_llama_adapter", "OllamaAdapter"),
    "huggingface": ("fairlib.modules.mal.huggingface_adapter", "HuggingFaceAdapter"),
    "hf": ("fairlib.modules.mal.huggingface_adapter", "HuggingFaceAdapter"),
    "local": ("fairlib.modules.mal.huggingface_adapter", "HuggingFaceAdapter"),
    "load_balancer": (
        "fairlib.modules.mal.load_balancer_adapter",
        "LoadBalancerAdapter",
    ),
    "loadbalancer": (
        "fairlib.modules.mal.load_balancer_adapter",
        "LoadBalancerAdapter",
    ),
}


class ModelManager(AbstractModelManager):
    """Resolve configured model aliases into cached MAL adapters."""

    def __init__(self, app_settings: AppSettings = settings) -> None:
        self.settings = app_settings
        self._models: Dict[str, Model] = {}
        self._model_lock = Lock()
        self._model_locks: Dict[str, Lock] = {}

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

        expected_type = (
            AbstractChatModel if model_type == "chat" else AbstractLanguageModel
        )
        interface_error = (
            f"Model {model_id!r} does not implement the {model_type!r} model interface."
        )
        with self._model_lock:
            model = self._models.get(model_id)
            model_lock = self._model_locks.setdefault(model_id, Lock())
        if model is None:
            with model_lock:
                with self._model_lock:
                    model = self._models.get(model_id)
                if model is None:
                    model = self._build_model(model_id, self.settings.models[model_id])
                    if not isinstance(model, expected_type):
                        raise ConfigurationError(interface_error)
                    with self._model_lock:
                        self._models[model_id] = model

        if not isinstance(model, expected_type):
            raise ConfigurationError(interface_error)
        return model

    def _resolve_factory(self, provider: str) -> AdapterFactory:
        """Resolve a provider without importing unrelated adapter stacks."""
        factory_entry = _PROVIDERS.get(provider)
        if factory_entry is None:
            raise ConfigurationError(f"Unsupported model provider {provider!r}.")
        return (
            getattr(import_module(factory_entry[0]), factory_entry[1])
            if isinstance(factory_entry, tuple)
            else factory_entry
        )

    def _adapter_kwargs(self, config: ModelSettings) -> dict:
        """Translate one model setting into adapter constructor arguments."""
        provider = config.provider.lower()
        kwargs = dict(config.kwargs)
        timeout = self.settings.llm.timeout
        if timeout is not None:
            kwargs.setdefault("timeout", timeout)
        options = {}
        if provider in {"openai", "anthropic", "gemini", "ollama"}:
            configured_options = kwargs.pop("options", {})
            if configured_options is not None and not isinstance(
                configured_options, Mapping
            ):
                raise ConfigurationError("Model 'options' must be a mapping or null.")
            options = dict(configured_options or {})
            credential_path = _credential_option_path(options)
            if credential_path is not None:
                raise ConfigurationError(
                    f"Adapter options must not contain credential field "
                    f"{credential_path!r}; configure credentials through api_keys."
                )
        if provider in {"openai", "anthropic", "gemini"}:
            kwargs.setdefault("model_name", config.model_name)
            api_key = getattr(self.settings.api_keys, f"{provider}_api_key")
            if api_key:
                kwargs.setdefault("api_key", api_key)
            if provider != "anthropic":
                options.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                options.setdefault("max_tokens", config.max_tokens)
            kwargs["options"] = options
        elif provider == "ollama":
            kwargs.setdefault("model_name", config.model_name)
            options.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                options.setdefault("max_tokens", config.max_tokens)
            kwargs["options"] = options
        elif provider in {"huggingface", "hf", "local"}:
            kwargs.setdefault("model_name", config.model_name)
            kwargs.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                kwargs.setdefault("max_new_tokens", config.max_tokens)
        elif provider in {"load_balancer", "loadbalancer"}:
            kwargs.setdefault("model", config.model_name)
            generation_options = kwargs.get("generation_options")
            if generation_options is None:
                declared_options = None
            else:
                try:
                    declared_options = frozenset(generation_options)
                except Exception as exc:
                    raise ConfigurationError(
                        "Load-balancer generation_options must be iterable."
                    ) from exc
                kwargs["generation_options"] = declared_options
            if declared_options is None or "temperature" in declared_options:
                kwargs.setdefault("temperature", config.temperature)
            if config.max_tokens is not None and (
                declared_options is None or "max_tokens" in declared_options
            ):
                kwargs.setdefault("max_tokens", config.max_tokens)

        return kwargs

    def _build_model(self, model_id: str, config: ModelSettings) -> Model:
        provider = config.provider.lower()
        factory = self._resolve_factory(provider)
        try:
            kwargs = self._adapter_kwargs(config)
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exc}"
            ) from exc
        try:
            signature(factory).bind(**kwargs)
        except TypeError as exc:
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exc}"
            ) from exc
        try:
            return factory(**kwargs)
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exc}"
            ) from exc
