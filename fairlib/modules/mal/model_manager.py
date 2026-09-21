"""Settings-driven registry and factory for MAL model adapters.

ModelManager is the concrete AbstractModelManager: application code asks for a
configured alias and receives a ready adapter, without importing provider
modules or knowing how each adapter is constructed.

Configuration lives in AppSettings.models (and related api_keys / llm fields).
Each alias maps to a ModelSettings row with a provider name, model name, and
optional kwargs. Providers are registered lazily in _PROVIDERS as
(module, class) pairs so unused adapter stacks are not imported at process
start.

Adapters are built on first get_model for an alias, validated against the
requested interface (chat vs text), then cached. The map lock and the cache
belong to this manager instance; share one manager to share adapters. Each
alias also has its own lock so concurrent first lookups for different aliases
do not serialize, while a double-checked pattern prevents duplicate
construction for the same alias. A ConfigurationError raised while deriving
kwargs, binding the constructor signature, or constructing the adapter is
re-raised with the alias name attached; other exception types from the
adapter constructor pass through unchanged.
"""

from collections.abc import Mapping
from importlib import import_module
from inspect import signature
from threading import Lock
from typing import Callable, Dict, List, Optional, Tuple, Union

from fairlib.core.config import settings
from fairlib.core.config_schemas import AppSettings, ModelSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel, AbstractLanguageModel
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
    """Resolve configured model aliases into cached MAL adapters.

    Typical use:

        manager = ModelManager()  # or ModelManager(app_settings)
        for alias in manager.list_models():
            ...
        chat = manager.get_model()                    # settings.default_model
        chat = manager.get_model("my_alias")           # AbstractChatModel
        text = manager.get_model("my_alias", "text")   # AbstractLanguageModel

    The manager does not talk to providers itself. It translates one settings
    row into adapter kwargs (API keys, timeout, temperature, max tokens, and
    provider-specific option bags), binds those kwargs against the adapter
    constructor so typos fail before construction, then calls the factory.
    Successful instances stay in _models for the life of the manager; later
    get_model calls return the same object after re-checking the requested
    interface.
    """

    def __init__(self, app_settings: AppSettings = settings) -> None:
        self.settings = app_settings
        self._models: Dict[str, Model] = {}
        self._model_lock = Lock()
        self._model_locks: Dict[str, Lock] = {}

    def list_models(self) -> List[str]:
        """Return configured model aliases in settings insertion order.

        This is the inventory view: aliases present in settings, whether or
        not an adapter has been constructed yet.
        """
        return list(self.settings.models)

    def get_model(
        self, model_id: Optional[str] = None, model_type: str = "chat"
    ) -> Union[AbstractChatModel, AbstractLanguageModel]:
        """Return the cached adapter configured for model_id.

        Args:
            model_id: Alias key from settings.models. None resolves to
                settings.default_model.
            model_type: "chat" (default) requires AbstractChatModel;
                "text" requires AbstractLanguageModel.

        Returns:
            The cached adapter instance for that alias.

        Raises:
            ConfigurationError: Unknown model_type, unknown alias (or a
                dangling default_model), adapter does not implement the
                requested interface, unsupported provider, or
                invalid/mismatched constructor kwargs.
        """
        if model_type not in {"chat", "text"}:
            raise ConfigurationError(
                f"Unknown model type {model_type!r}; expected 'chat' or 'text'."
            )
        from_default = model_id is None
        if from_default:
            model_id = self.settings.default_model
        if model_id not in self.settings.models:
            if from_default:
                raise ConfigurationError(
                    f"default_model {model_id!r} is not configured."
                )
            raise ConfigurationError(f"Model {model_id!r} is not configured.")

        expected_type = (
            AbstractChatModel if model_type == "chat" else AbstractLanguageModel
        )
        interface_error = (
            f"Model {model_id!r} does not implement the {model_type!r} model interface."
        )
        # Map lock is only held for a dictionary read or write. Per-alias lock
        # is held across construction (local models can take minutes), so
        # building one alias never blocks a lookup of another.
        with self._model_lock:
            model = self._models.get(model_id)
            model_lock = self._model_locks.setdefault(model_id, Lock())
        if model is None:
            with model_lock:
                # Another thread may have finished building while we waited.
                with self._model_lock:
                    model = self._models.get(model_id)
                if model is None:
                    model = self._build_model(model_id, self.settings.models[model_id])
                    # Failed interface check leaves nothing cached.
                    if not isinstance(model, expected_type):
                        raise ConfigurationError(interface_error)
                    with self._model_lock:
                        self._models[model_id] = model

        # Cache hit was validated for the first caller's model_type, not this one.
        if not isinstance(model, expected_type):
            raise ConfigurationError(interface_error)
        return model

    def _resolve_factory(self, provider: str) -> AdapterFactory:
        """Import and return the adapter factory for provider on demand."""
        factory_entry = _PROVIDERS.get(provider)
        if factory_entry is None:
            raise ConfigurationError(f"Unsupported model provider {provider!r}.")
        return (
            getattr(import_module(factory_entry[0]), factory_entry[1])
            if isinstance(factory_entry, tuple)
            else factory_entry
        )

    def _adapter_kwargs(self, config: ModelSettings) -> dict:
        """Translate one model setting into adapter constructor arguments.

        Every write uses setdefault so an explicit entry under kwargs in the
        settings row wins over the temperature and max_tokens fields. api_key
        is only passed when set so the adapter's own environment lookup still
        applies. openai, anthropic, gemini, and ollama take sampling through
        an options bag; HuggingFace takes it as flat constructor arguments and
        renames max_tokens to max_new_tokens. The load-balancer arm only
        injects temperature and max_tokens when generation_options declares
        them, so an entry that narrows the option set still builds.
        """
        provider = config.provider.lower()
        # Start from the row's kwargs so later setdefaults never overwrite them.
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
        if provider in {"openai", "anthropic", "gemini"}:
            kwargs.setdefault("model_name", config.model_name)
            api_key = getattr(self.settings.api_keys, f"{provider}_api_key")
            # Omit when unset so the adapter still reads its environment variable.
            if api_key:
                kwargs.setdefault("api_key", api_key)
            if config.temperature is not None:
                options.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                options.setdefault("max_tokens", config.max_tokens)
            kwargs["options"] = options
        elif provider == "ollama":
            # Same options-bag shape as the cloud chat adapters above.
            kwargs.setdefault("model_name", config.model_name)
            if config.temperature is not None:
                options.setdefault("temperature", config.temperature)
            if config.max_tokens is not None:
                options.setdefault("max_tokens", config.max_tokens)
            kwargs["options"] = options
        elif provider in {"huggingface", "hf", "local"}:
            # Flat constructor args; HF spells the budget as max_new_tokens.
            kwargs.setdefault("model_name", config.model_name)
            if config.temperature is not None:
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
            # Only inject fields the narrowed generation_options set still allows.
            if config.temperature is not None and (
                declared_options is None or "temperature" in declared_options
            ):
                kwargs.setdefault("temperature", config.temperature)
            if config.max_tokens is not None and (
                declared_options is None or "max_tokens" in declared_options
            ):
                kwargs.setdefault("max_tokens", config.max_tokens)

        return kwargs

    def _build_model(self, model_id: str, config: ModelSettings) -> Model:
        """Construct one adapter; the caller stores the result in the cache."""
        provider = config.provider.lower()
        factory = self._resolve_factory(provider)
        try:
            kwargs = self._adapter_kwargs(config)
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exc}"
            ) from exc
        try:
            # Refuse a typo in the settings row before any client, socket, or
            # model weight is created.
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
