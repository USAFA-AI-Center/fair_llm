# <NOT_REVIEWED>
"""Settings-driven registry that builds a ChatModel for each configured alias.

ModelManager is the registry: application code asks for a configured alias
and receives a ready ChatModel, without importing provider modules or
knowing how each adapter is constructed.

Configuration lives in AppSettings.models (and related api_keys / llm fields).
Each alias maps to a ModelSettings row with a provider name, model name, and
optional kwargs. A provider name is one the manager was given in providers, else
a shipped one, whose adapter stack is imported only when a row names it.

The ChatModel is built on first get_model for an alias, then cached. The map lock
and the cache belong to this manager instance; share one manager to share models.
Each alias also has its own lock so concurrent first lookups for different aliases
do not serialize, while a double-checked pattern prevents duplicate construction for
the same alias. A ConfigurationError raised while reading the row, binding the
factory's signature, running the factory or building the ChatModel names the alias in
its message. A raw exception from a factory becomes one. Any other FairlibError, a
subclass of ConfigurationError included, keeps its type and gains one note naming the
alias and the provider, and an ImportError passes, since a missing extra must say what
to install.
"""

from collections.abc import Mapping
from importlib import import_module
from inspect import Signature
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

from fairlib.core.chat_model import ChatModel, checked_construction
from fairlib.core.config import settings
from fairlib.core.config_schemas import AppSettings, ModelSettings
from fairlib.core.construction import checked_binding, constructed, named_signature
from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import canonical_option_names
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import exact_isinstance, exception_text, type_name

_PROVIDERS: Dict[str, Tuple[str, str]] = {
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
_FACTORY_RULE = (
    "a provider's factory is called with the row's model_name and kwargs by keyword, "
    "and a ChatModel holds options, timeout and max_retries, so they never reach it"
)


def _checked_providers(
    providers: object,
) -> Dict[str, Callable[..., AbstractModelAdapter]]:
    """Return providers under lowercased names, or refuse a bad entry, naming it."""
    if providers is None:
        return {}
    if not exact_isinstance(providers, Mapping):
        raise ConfigurationError(
            f"ModelManager providers must be a mapping; got {type_name(providers)}."
        )
    checked: Dict[str, Callable[..., AbstractModelAdapter]] = {}
    entries = canonical_option_names(providers, "ModelManager providers")
    for name, factory in entries.items():
        if not name:
            raise ConfigurationError(
                f"ModelManager providers give the empty name {name!r} to a "
                f"{type_name(factory)}."
            )
        if not callable(factory):
            raise ConfigurationError(
                f"ModelManager providers entry {name!r} must be an "
                "AbstractModelAdapter class or a function building one; "
                f"got {type_name(factory)}."
            )
        lowered = name.lower()
        if lowered in checked:
            raise ConfigurationError(
                f"ModelManager providers name {lowered!r} twice; names are compared "
                "lowercased."
            )
        checked[lowered] = cast(Callable[..., AbstractModelAdapter], factory)
    return checked


def _takes(accepted: Signature, key: str) -> bool:
    """Whether a factory's signature takes a row's key."""
    try:
        accepted.bind_partial(**{key: True})
    except TypeError:
        return False
    return True


class ModelManager:
    """Resolve configured model aliases into cached ChatModels.

    Typical use:

        manager = ModelManager()  # or ModelManager(app_settings)
        for alias in manager.list_models():
            ...
        chat = manager.get_model()                    # settings.default_model
        chat = manager.get_model("my_alias")          # a ChatModel

    A custom adapter is named in a row through providers, a map from a provider name
    to an AbstractModelAdapter class or a function building one:

        manager = ModelManager(providers={"mine": MyAdapter})
        chat = manager.get_model("alias")             # the row says provider: mine

    A name is compared lowercased, and a name given wins over a shipped one.

    The manager does not talk to providers itself. A factory is called with the row's
    model_name and kwargs by keyword, plus api_key when the settings row's provider
    has one set, and what it builds must be an AbstractModelAdapter. The manager binds
    those kwargs against its signature so typos fail before construction. options,
    timeout and max_retries go to the ChatModel around it, never the factory, the
    timeout and retries falling back to settings.llm. capture_rendered_prompt goes to
    the ChatModel and to a factory whose signature takes it. A successful ChatModel
    stays for the life of the manager; later get_model calls return the same object.

    Args:
        app_settings: The settings whose models section holds the rows.
        providers: Provider names a row may name beyond the shipped ones.

    Raises:
        ConfigurationError: When providers is not a mapping, or a key in it is not a
            non-empty str, two keys differ only by case, or a value is not callable.
    """

    def __init__(
        self,
        app_settings: AppSettings = settings,
        *,
        providers: Optional[Mapping[str, Callable[..., AbstractModelAdapter]]] = None,
    ) -> None:
        self.settings = app_settings
        self._providers = _checked_providers(providers)
        self._models: Dict[str, ChatModel] = {}
        self._model_lock = Lock()
        self._model_locks: Dict[str, Lock] = {}

    def list_models(self) -> List[str]:
        """Return configured model aliases in settings insertion order.

        This is the inventory view: aliases present in settings, whether or
        not a model has been constructed yet.
        """
        return list(self.settings.models)

    def get_model(self, model_id: Optional[str] = None) -> ChatModel:
        """Return the cached ChatModel configured for model_id.

        Args:
            model_id: Alias key from settings.models. None resolves to
                settings.default_model.

        Returns:
            The cached ChatModel for that alias.

        Raises:
            ConfigurationError: Unknown alias (or a dangling default_model),
                unsupported provider, invalid row, a factory that builds no
                AbstractModelAdapter, or a raw exception from a factory.
            FairlibError: Any other raised while building, with a note naming the alias.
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
                    # A failed build leaves nothing cached.
                    model = self._build_model(model_id, self.settings.models[model_id])
                    with self._model_lock:
                        self._models[model_id] = model
        return model

    def _resolve_factory(
        self, provider: str, building: str
    ) -> Callable[..., AbstractModelAdapter]:
        """Return the factory of a lowercased provider name, a given one first."""
        given = self._providers.get(provider)
        if given is not None:
            return given
        shipped = _PROVIDERS.get(provider)
        if shipped is None:
            raise ConfigurationError(
                f"Unsupported model provider {provider!r}; a custom adapter is named "
                "through ModelManager(providers=...)."
            )
        return constructed(
            lambda: getattr(import_module(shipped[0]), shipped[1]), building
        )

    def _chat_model_keys(
        self, config: ModelSettings, kwargs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Take what a ChatModel holds out of a row's kwargs, refused when it is bad.

        Explicit entries under the row's kwargs win. A flat spelling of a generation
        slot in kwargs is not an override: it stays for the factory, which refuses the
        contradictory row. This method names no provider.
        """
        # None is its own "no deadline".
        timeout = kwargs.pop(_TIMEOUT_KEY, self.settings.llm.timeout)
        max_retries = kwargs.pop(_RETRIES_KEY, self.settings.llm.max_retries)
        capture = kwargs.get(_CAPTURE_KEY, False)
        options, _ = checked_construction(
            "ChatModel", kwargs.pop(_OPTIONS_KEY, None), capture, timeout, max_retries
        )
        if config.temperature is not None:
            options.setdefault("temperature", config.temperature)
        if config.max_tokens is not None:
            options.setdefault("max_tokens", config.max_tokens)
        return {
            _OPTIONS_KEY: options,
            _CAPTURE_KEY: capture,
            _TIMEOUT_KEY: timeout,
            _RETRIES_KEY: max_retries,
        }

    def _chat_model(self, model_id: str, config: ModelSettings) -> ChatModel:
        """Build one row: refuse what needs no adapter, run the factory, wrap the result.

        What needs the adapter to refuse, such as an option it does not carry, is
        refused by the ChatModel once the factory has built it.
        """
        provider = config.provider.lower()
        kwargs = dict(config.kwargs)
        kwargs.setdefault("model_name", config.model_name)
        held = self._chat_model_keys(config, kwargs)
        building = f"Building model {model_id!r} with provider {provider!r}"
        factory = self._resolve_factory(provider, building)
        # Only when set, so the adapter's own environment lookup still applies.
        api_key = getattr(self.settings.api_keys, f"{provider}_api_key", None)
        if api_key:
            kwargs.setdefault("api_key", api_key)
        what = f"the adapter of provider {provider!r}"
        accepted = named_signature(factory, what)
        if _CAPTURE_KEY in kwargs and not _takes(accepted, _CAPTURE_KEY):
            del kwargs[_CAPTURE_KEY]
        # Refuse a typo in the settings row before any client, socket, or model weight
        # is created.
        checked_binding(accepted, what, _FACTORY_RULE, **kwargs)
        built = constructed(lambda: factory(**kwargs), building)
        if not exact_isinstance(built, AbstractModelAdapter):
            raise ConfigurationError(
                f"The factory of provider {provider!r} built a value of type "
                f"{type_name(built)}, not an AbstractModelAdapter; the manager puts "
                "the ChatModel around the adapter it builds."
            )
        return constructed(lambda: ChatModel(built, **held), building)

    def _build_model(self, model_id: str, config: ModelSettings) -> ChatModel:
        """One row's ChatModel, which the caller caches; a failure names the alias."""
        try:
            return self._chat_model(model_id, config)
        except ConfigurationError as exc:
            if type(exc) is not ConfigurationError:
                raise
            raise ConfigurationError(
                f"Invalid configuration for model {model_id!r}: {exception_text(exc)}"
            ) from exc
