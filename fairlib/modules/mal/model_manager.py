# <NOT_REVIEWED>
"""Settings-driven registry and factory for MAL model adapters.

ModelManager is the registry: application code asks for a configured alias
and receives a ready chat adapter, without importing provider modules or
knowing how each adapter is constructed.

Configuration lives in AppSettings.models (and related api_keys / llm fields).
Each alias maps to a ModelSettings row with a provider name, model name, and
optional kwargs. Providers are registered lazily in _PROVIDERS as
(module, class) pairs so unused adapter stacks are not imported at process
start.

Adapters are built on first get_model for an alias. A built
AbstractModelAdapter is wrapped in a ChatModel, the result is checked to
implement AbstractChatModel, then cached. The map lock and the cache belong to this
manager instance; share one manager to share adapters. Each alias also has
its own lock so concurrent first lookups for different aliases do not
serialize, while a double-checked pattern prevents duplicate construction for
the same alias. A ConfigurationError raised while deriving
kwargs, binding the constructor signature, or constructing the adapter is
re-raised with the alias name attached; other exception types from the
adapter constructor pass through unchanged.
"""

from collections.abc import Mapping
from importlib import import_module
from inspect import signature
from threading import Lock
from typing import Callable, Dict, List, Optional, Tuple, Union

from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings
from fairlib.core.config_schemas import AppSettings, ModelSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import exact_isinstance, exception_text, type_name

AdapterFactory = Callable[..., object]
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

_CAPTURE_KEY = "capture_rendered_prompt"
_OPTIONS_KEY = "options"
_TIMEOUT_KEY = "timeout"
_RETRIES_KEY = "max_retries"


def _takes(factory: AdapterFactory, key: str) -> bool:
    """Whether a factory's own signature takes a row's key."""
    try:
        signature(factory).bind_partial(**{key: True})
    except TypeError:
        return False
    return True


class ModelManager:
    """Resolve configured model aliases into cached MAL adapters.

    Typical use:

        manager = ModelManager()  # or ModelManager(app_settings)
        for alias in manager.list_models():
            ...
        chat = manager.get_model()                    # settings.default_model
        chat = manager.get_model("my_alias")           # AbstractChatModel

    The manager does not talk to providers itself. Every adapter constructor
    takes the same shape: model_name, optional timeout, optional options
    under the neutral generation names in fairlib.core.generation_options,
    plus api_key when the settings row's provider has one set. An
    AbstractModelAdapter takes no options, timeout or max_retries, which its
    ChatModel holds. Adapters own their own spellings and refusals. The manager
    binds those kwargs against the constructor so typos fail before construction,
    then calls the factory. Successful instances stay in _models for the life of the
    manager; later get_model calls return the same object.
    """

    def __init__(self, app_settings: AppSettings = settings) -> None:
        self.settings = app_settings
        self._models: Dict[str, AbstractChatModel] = {}
        self._model_lock = Lock()
        self._model_locks: Dict[str, Lock] = {}

    def list_models(self) -> List[str]:
        """Return configured model aliases in settings insertion order.

        This is the inventory view: aliases present in settings, whether or
        not an adapter has been constructed yet.
        """
        return list(self.settings.models)

    def get_model(self, model_id: Optional[str] = None) -> AbstractChatModel:
        """Return the cached adapter configured for model_id.

        Args:
            model_id: Alias key from settings.models. None resolves to
                settings.default_model.

        Returns:
            The cached adapter instance for that alias.

        Raises:
            ConfigurationError: Unknown alias (or a dangling default_model),
                adapter does not implement AbstractChatModel, unsupported
                provider, or invalid/mismatched constructor kwargs.
        """
        from_default = model_id is None
        if from_default:
            model_id = self.settings.default_model
        if model_id not in self.settings.models:
            if from_default:
                raise ConfigurationError(
                    f"default_model {model_id!r} is not configured."
                )
            raise ConfigurationError(f"Model {model_id!r} is not configured.")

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
                    built = self._build_model(model_id, self.settings.models[model_id])
                    # Failed interface check leaves nothing cached.
                    if not isinstance(built, AbstractChatModel):
                        raise ConfigurationError(
                            f"Model {model_id!r} does not implement AbstractChatModel."
                        )
                    model = built
                    with self._model_lock:
                        self._models[model_id] = model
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
        """Translate one model setting into shared adapter constructor kwargs.

        They carry model_name, optional timeout, and options under the neutral
        generation names, for _build_model to hand on. Explicit entries under the
        row's kwargs win via setdefault for model_name, timeout, and an options mapping.
        A flat spelling of the same generation slot in kwargs is not an
        override: the adapter refuses the contradictory row. api_key is only
        passed when set so the adapter's own environment lookup still
        applies. Adapters own provider spellings and refusals; this method
        names no provider.
        """
        kwargs = dict(config.kwargs)
        kwargs.setdefault("model_name", config.model_name)
        # None is its own "no deadline".
        kwargs.setdefault(_TIMEOUT_KEY, self.settings.llm.timeout)
        configured = kwargs.pop("options", None)
        if configured is not None and not isinstance(configured, Mapping):
            raise ConfigurationError("Model 'options' must be a mapping or null.")
        options = dict(configured or {})
        if config.temperature is not None:
            options.setdefault("temperature", config.temperature)
        if config.max_tokens is not None:
            options.setdefault("max_tokens", config.max_tokens)
        kwargs["options"] = options
        api_key = getattr(
            self.settings.api_keys, f"{config.provider.lower()}_api_key", None
        )
        if api_key:
            kwargs.setdefault("api_key", api_key)
        return kwargs

    def _build_model(self, model_id: str, config: ModelSettings) -> object:
        """Construct one adapter, wrapped when it needs a ChatModel; the caller caches it.

        A row's capture_rendered_prompt reaches the factory when its signature takes
        it, and the ChatModel around any AbstractModelAdapter it builds. A factory
        that does not take it is refused like any other unknown key, unless it is an
        AbstractModelAdapter class, whose ChatModel reads the key.

        A row's options, timeout and max_retries reach one owner. The ChatModel around
        a built AbstractModelAdapter holds them, the timeout and max_retries falling
        back to settings.llm, so an AbstractModelAdapter class is built without them. A
        function shows what it builds only by building it, so it takes options and
        timeout exactly when it builds something else, which holds them itself, and
        max_retries reaches it only when the row states it, refused like any other
        unknown key when it does not take it. A function that breaks this is refused
        once it has built: one handed any of them that builds an AbstractModelAdapter,
        and one without options or timeout that builds anything else.
        """
        provider = config.provider.lower()
        factory = self._resolve_factory(provider)
        try:
            kwargs = self._adapter_kwargs(config)
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exc}"
            ) from exc
        capture = kwargs.get(_CAPTURE_KEY, False)
        options = kwargs[_OPTIONS_KEY]
        timeout = kwargs[_TIMEOUT_KEY]
        max_retries = kwargs.get(_RETRIES_KEY, self.settings.llm.max_retries)
        if isinstance(factory, type):
            if issubclass(factory, AbstractModelAdapter):
                del kwargs[_OPTIONS_KEY], kwargs[_TIMEOUT_KEY]
                kwargs.pop(_RETRIES_KEY, None)
                if not _takes(factory, _CAPTURE_KEY):
                    kwargs.pop(_CAPTURE_KEY, None)
        else:
            if not _takes(factory, _OPTIONS_KEY):
                del kwargs[_OPTIONS_KEY]
            if not _takes(factory, _TIMEOUT_KEY):
                del kwargs[_TIMEOUT_KEY]
        try:
            # Refuse a typo in the settings row before any client, socket, or
            # model weight is created.
            signature(factory).bind(**kwargs)
        except TypeError as exc:
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exception_text(exc)}"
            ) from exc
        try:
            built = factory(**kwargs)
            if exact_isinstance(built, AbstractModelAdapter):
                handed = [
                    key
                    for key in (_OPTIONS_KEY, _TIMEOUT_KEY, _RETRIES_KEY)
                    if key in kwargs
                ]
                if handed:
                    raise ConfigurationError(
                        f"the factory was handed {', '.join(handed)} and built an "
                        "AbstractModelAdapter, whose ChatModel holds what the row "
                        "states; a factory that builds an adapter takes no options, "
                        "timeout or max_retries."
                    )
                return ChatModel(
                    built,
                    options=options,
                    capture_rendered_prompt=capture,
                    timeout=timeout,
                    max_retries=max_retries,
                )
            if _OPTIONS_KEY not in kwargs or _TIMEOUT_KEY not in kwargs:
                raise ConfigurationError(
                    "the factory takes no options or no timeout and built a "
                    f"{type_name(built)}, which holds them itself; a factory that "
                    "builds anything but an AbstractModelAdapter takes both."
                )
            return built
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exc}"
            ) from exc
