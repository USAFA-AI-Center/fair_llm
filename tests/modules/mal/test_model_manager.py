# tests/modules/mal/test_model_manager.py
import contextlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from inspect import Signature
from threading import Event
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.config_schemas import (
    APIKeys,
    AppSettings,
    LLMSettings,
    ModelSettings,
)
from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
)
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.message import Message
from fairlib.core.model_events import ModelRequest
from fairlib.core.optional_deps import MissingExtraError
from fairlib.modules.mal import model_manager as manager_module
from fairlib.modules.mal.model_manager import ModelManager
from tests.fake_adapter import fake_capabilities
from tests.modules.mal.adapter_access import adapter_of

_SHIPPED_PROVIDERS = (
    "openai",
    "anthropic",
    "gemini",
    "ollama",
    "huggingface",
    "hf",
    "local",
    "load_balancer",
    "loadbalancer",
)


def _settings(
    models: Dict[str, ModelSettings],
    llm_timeout: Optional[int] = 120,
    default_model: Optional[str] = None,
    **api_keys: Any,
) -> AppSettings:
    """Unvalidated settings, so a row may hold what a loaded file would refuse."""
    if default_model is None and models:
        default_model = next(iter(models))
    return AppSettings.model_construct(
        models=models,
        default_model=default_model,
        api_keys=APIKeys(**api_keys),
        llm=LLMSettings.model_construct(timeout=llm_timeout, max_retries=0),
    )


def _carrying_adapter():
    return ScriptedAdapter(
        [], capabilities=fake_capabilities(generation_options=GENERATION_OPTION_NAMES)
    )


def _recording_factory(calls):
    def build(**kwargs):
        calls.append(kwargs)
        return _carrying_adapter()

    return build


def _held_options(model):
    return model.describe_config().adapter_kwargs.get("options", {})


def test_lists_configured_models_and_caches_by_id():
    calls = []
    manager = ModelManager(
        _settings(
            {
                "local_a": ModelSettings(provider="ollama", model_name="qwen:7b"),
                "local_b": ModelSettings(provider="ollama", model_name="llama3"),
            }
        ),
        providers={"ollama": _recording_factory(calls)},
    )

    assert manager.list_models() == ["local_a", "local_b"]
    assert manager.get_model("local_a") is manager.get_model("local_a")
    assert len(calls) == 1


def test_get_model_none_resolves_default_and_caches():
    calls = []
    manager = ModelManager(
        _settings(
            {
                "tutor": ModelSettings(provider="ollama", model_name="qwen:7b"),
                "student": ModelSettings(provider="ollama", model_name="llama3"),
            },
            default_model="tutor",
        ),
        providers={"ollama": _recording_factory(calls)},
    )

    assert manager.get_model() is manager.get_model("tutor")
    assert manager.get_model() is manager.get_model()
    assert len(calls) == 1


def test_get_model_none_dangling_default_names_default_model():
    manager = ModelManager(
        _settings(
            {"tutor": ModelSettings(provider="ollama", model_name="qwen:7b")},
            default_model="nope",
        ),
        providers={"ollama": _recording_factory([])},
    )

    with pytest.raises(
        ConfigurationError, match=r"default_model 'nope' is not configured"
    ):
        manager.get_model()


def test_concurrent_first_access_builds_one_adapter():
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        time.sleep(0.05)
        return ScriptedAdapter([])

    manager = ModelManager(
        _settings({"local": ModelSettings(provider="ollama", model_name="qwen:7b")}),
        providers={"ollama": build},
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        models = list(pool.map(lambda _: manager.get_model("local"), range(2)))

    assert models[0] is models[1]
    assert len(calls) == 1


def test_independent_aliases_build_concurrently():
    entered = {"a": Event(), "b": Event()}
    release = Event()

    def build(**kwargs):
        entered[kwargs["model_name"]].set()
        assert release.wait(2)
        return ScriptedAdapter([])

    manager = ModelManager(
        _settings(
            {
                name: ModelSettings(provider="ollama", model_name=name)
                for name in entered
            }
        ),
        providers={"ollama": build},
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(manager.get_model, name) for name in entered]
        assert all(event.wait(1) for event in entered.values())
        release.set()
        assert all(future.result() is not None for future in futures)


def test_production_registry_maps_every_supported_provider():
    assert manager_module._PROVIDERS == {
        "openai": ("fairlib.modules.mal.openai_adapter", "OpenAIAdapter"),
        "anthropic": ("fairlib.modules.mal.anthropic_adapter", "AnthropicAdapter"),
        "gemini": ("fairlib.modules.mal.gemini_adapter", "GeminiAdapter"),
        "ollama": ("fairlib.modules.mal.local_llama_adapter", "OllamaAdapter"),
        "huggingface": (
            "fairlib.modules.mal.huggingface_adapter",
            "HuggingFaceAdapter",
        ),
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


@pytest.mark.parametrize("provider", _SHIPPED_PROVIDERS)
def test_derived_kwargs_bind_to_production_adapter_signatures(provider):
    """A row needs only its model name and key, and manager_ip on a load balancer."""
    config = ModelSettings(
        provider=provider,
        model_name="model",
        kwargs={"manager_ip": "model-host"}
        if provider in {"load_balancer", "loadbalancer"}
        else {},
    )
    manager = ModelManager(
        _settings(
            {"chosen": config},
            openai_api_key="key",
            anthropic_api_key="key",
            gemini_api_key="key",
        )
    )

    with _huggingface_load_mocked():
        assert isinstance(manager.get_model("chosen"), ChatModel)


def test_a_given_provider_builds_with_the_row_and_its_chat_model_holds_the_rest():
    calls = []
    manager = ModelManager(
        _settings(
            {
                "plugin": ModelSettings(
                    provider="plugin",
                    model_name="acme-1",
                    temperature=0.1,
                )
            }
        ),
        providers={"plugin": _recording_factory(calls)},
    )

    model = manager.get_model("plugin")

    assert calls == [{"model_name": "acme-1"}]
    assert _guard_of(model) == (120.0, 0)
    assert _held_options(model) == {"temperature": 0.1}


def test_importing_manager_does_not_import_provider_stacks():
    command = (
        "import sys; import fairlib.modules.mal.model_manager; "
        "assert not ({'torch', 'transformers'} & sys.modules.keys())"
    )
    subprocess.run([sys.executable, "-c", command], check=True)


@pytest.mark.parametrize(
    ("provider", "api_keys", "expected"),
    [
        (
            "openai",
            {"openai_api_key": "openai-key"},
            {
                "model_name": "model",
                "api_key": "openai-key",
            },
        ),
        (
            "anthropic",
            {"anthropic_api_key": "anthropic-key"},
            {
                "model_name": "model",
                "api_key": "anthropic-key",
            },
        ),
        (
            "gemini",
            {"gemini_api_key": "gemini-key"},
            {
                "model_name": "model",
                "api_key": "gemini-key",
            },
        ),
        (
            "ollama",
            {},
            {
                "model_name": "model",
                "host": "http://model-host:11434",
            },
        ),
        (
            "huggingface",
            {},
            {
                "model_name": "model",
                "quantized": True,
            },
        ),
        (
            "load_balancer",
            {},
            {
                "model_name": "model",
                "manager_ip": "model-host",
            },
        ),
    ],
)
def test_builds_each_provider_with_entry_kwargs(provider, api_keys, expected):
    calls = []
    provider_kwargs = {
        "openai": {"timeout": 3},
        "anthropic": {"timeout": 3},
        "gemini": {"timeout": 3},
        "ollama": {"host": "http://model-host:11434"},
        "huggingface": {"quantized": True},
        "load_balancer": {"manager_ip": "model-host"},
    }
    manager = ModelManager(
        _settings(
            {
                "chosen": ModelSettings(
                    provider=provider,
                    model_name="model",
                    temperature=0.2,
                    max_tokens=64,
                    kwargs=provider_kwargs[provider],
                )
            },
            **api_keys,
        ),
        providers={provider: _recording_factory(calls)},
    )

    model = manager.get_model("chosen")

    assert calls == [expected]
    assert _held_options(model) == {"temperature": 0.2, "max_tokens": 64}


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        (
            "hf",
            {
                "model_name": "model",
            },
        ),
        (
            "local",
            {
                "model_name": "model",
            },
        ),
        (
            "loadbalancer",
            {
                "model_name": "model",
                "manager_ip": "model-host",
            },
        ),
    ],
)
def test_builds_provider_aliases_with_canonical_kwargs(provider, expected):
    calls = []
    kwargs = {"manager_ip": "model-host"} if provider == "loadbalancer" else {}
    manager = ModelManager(
        _settings(
            {
                "chosen": ModelSettings(
                    provider=provider,
                    model_name="model",
                    temperature=0.2,
                    max_tokens=64,
                    kwargs=kwargs,
                )
            }
        ),
        providers={provider: _recording_factory(calls)},
    )

    model = manager.get_model("chosen")

    assert calls == [expected]
    assert _held_options(model) == {"temperature": 0.2, "max_tokens": 64}


def test_global_llm_timeout_reaches_the_chat_model():
    calls = []
    manager = ModelManager(
        _settings(
            {"local": ModelSettings(provider="ollama", model_name="model")},
            llm_timeout=17,
        ),
        providers={"ollama": _recording_factory(calls)},
    )

    assert _guard_of(manager.get_model("local"))[0] == 17.0
    assert "timeout" not in calls[0]


def test_explicit_adapter_kwargs_override_derived_defaults():
    calls = []
    manager = ModelManager(
        _settings(
            {
                "local": ModelSettings(
                    provider="ollama",
                    model_name="configured",
                    kwargs={
                        "model_name": "override",
                        "options": {"temperature": 0.1, "top_p": 0.5},
                    },
                )
            }
        ),
        providers={"ollama": _recording_factory(calls)},
    )

    model = manager.get_model("local")

    assert calls == [{"model_name": "override"}]
    assert _held_options(model) == {"temperature": 0.1, "top_p": 0.5}


def test_null_adapter_options_normalize_to_empty_mapping():
    calls = []
    manager = ModelManager(
        _settings(
            {
                "local": ModelSettings(
                    provider="ollama",
                    model_name="model",
                    kwargs={"options": None},
                )
            }
        ),
        providers={"ollama": _recording_factory(calls)},
    )

    assert _held_options(manager.get_model("local")) == {}
    assert calls == [{"model_name": "model"}]


def test_field_and_flat_kwarg_same_slot_refused_by_alias():
    """A row that states one generation slot twice is refused with the alias."""
    manager = ModelManager(
        _settings(
            {
                "chosen": ModelSettings(
                    provider="huggingface",
                    model_name="tinyllama",
                    temperature=0.3,
                    kwargs={"temperature": 0.5, "verbose": False},
                )
            }
        )
    )

    with pytest.raises(
        ConfigurationError, match="chosen.*unexpected keyword.*temperature"
    ):
        manager.get_model("chosen")


def test_unset_packaged_api_keys_are_not_forwarded():
    """Null settings keys must leave api_key unset so adapters can use env vars."""
    calls = []
    manager = ModelManager(
        _settings(
            {
                "openai_gpt4": ModelSettings(
                    provider="openai",
                    model_name="gpt-4o",
                )
            }
        ),
        providers={"openai": _recording_factory(calls)},
    )

    manager.get_model("openai_gpt4")

    assert "api_key" not in calls[0]


def test_an_ollama_row_builds_with_the_think_option():
    row = ModelSettings(
        provider="ollama", model_name="qwen3:14b", kwargs={"options": {"think": False}}
    )
    model = ModelManager(_settings({"tutor": row})).get_model("tutor")
    assert _held_options(model) == {"think": False}


@pytest.mark.parametrize("options", [7, "abc", []])
def test_rejects_non_mapping_adapter_options(options):
    manager = ModelManager(
        _settings(
            {
                "local": ModelSettings(
                    provider="ollama",
                    model_name="model",
                    kwargs={"options": options},
                )
            }
        )
    )

    with pytest.raises(ConfigurationError, match="local.*options.*mapping"):
        manager.get_model("local")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"apiKey": "x"}, "options.apiKey"),
        ({"client_secret": "x"}, "options.client_secret"),
        ({"aws_secret_access_key": "x"}, "options.aws_secret_access_key"),
        ({"basic_auth": "x"}, "options.basic_auth"),
        ({"hmac_key": "x"}, "options.hmac_key"),
        ({"signing_key": "x"}, "options.signing_key"),
        ({"stop": ["END"]}, None),
        (
            {
                "response_format": {
                    "json_schema": {"properties": {"api_key": {"type": "string"}}}
                }
            },
            None,
        ),
    ],
)
def test_credential_option_path_spellings(options, expected):
    from fairlib.core._option_values import credential_option_path

    assert credential_option_path(options) == expected


@pytest.mark.parametrize(
    "options",
    [
        {"api_key": "secret"},
        {"apiKey": "secret"},
        {"apikey": "secret"},
        {"secret_key": "secret"},
        {"private_key": "secret"},
        {"passwd": "secret"},
        {"auth": "secret"},
        {"client_secret": "secret"},
        {"clientSecret": "secret"},
        {"aws_secret_access_key": "secret"},
        {"api_secret": "secret"},
        {"signing_secret": "secret"},
        {"proxy_auth": "secret"},
        {"bearer": "secret"},
        {"hmac_key": "secret"},
        {"signing_key": "secret"},
        {"\uff41\uff50\uff49\uff3f\uff4b\uff45\uff59": "secret"},  # fullwidth api_key
        {"extra_headers": {"Authorization": "Bearer secret"}},
        {"nested": [{"auth-token": "secret"}]},
    ],
)
def test_rejects_credentials_in_nested_adapter_options(options):
    manager = ModelManager(
        _settings(
            {
                "remote": ModelSettings(
                    provider="openai",
                    model_name="model",
                    kwargs={"options": options},
                )
            },
            openai_api_key="configured-separately",
        )
    )

    with pytest.raises(ConfigurationError, match="remote.*credential"):
        manager.get_model("remote")


def test_rejects_unknown_model_id_and_provider():
    manager = ModelManager(
        _settings({"bad": ModelSettings(provider="unknown", model_name="model")})
    )

    with pytest.raises(ConfigurationError, match="not configured"):
        manager.get_model("missing")
    with pytest.raises(ConfigurationError, match="Unsupported model provider"):
        manager.get_model("bad")


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            ModelSettings(
                provider="ollama",
                model_name="model",
                kwargs={"hsot": "http://localhost:11434"},
            ),
            "hsot",
        ),
        (
            ModelSettings(provider="load_balancer", model_name="model"),
            "manager_ip",
        ),
    ],
)
def test_rejects_adapter_kwargs_that_do_not_bind(config, message):
    manager = ModelManager(_settings({"chosen": config}))

    with pytest.raises(ConfigurationError, match=rf"chosen.*{message}"):
        manager.get_model("chosen")


@pytest.mark.parametrize("provider", _SHIPPED_PROVIDERS)
def test_rejects_misspelled_kwarg_for_every_production_adapter(provider):
    kwargs: Dict[str, Any] = {"temperture": 0.2}
    if provider in {"load_balancer", "loadbalancer"}:
        kwargs["manager_ip"] = "model-host"
    manager = ModelManager(
        _settings(
            {
                "chosen": ModelSettings(
                    provider=provider,
                    model_name="model",
                    kwargs=kwargs,
                )
            }
        )
    )

    with pytest.raises(ConfigurationError, match="chosen.*temperture"):
        manager.get_model("chosen")


def test_load_balancer_narrowed_options_exclude_derived_defaults():
    config = ModelSettings(
        provider="load_balancer",
        model_name="mistralai/Mistral-7B-Instruct-v0.3",
        kwargs={"manager_ip": "10.0.0.1", "generation_options": ["top_p"]},
    )
    manager = ModelManager(_settings({"lb_narrow": config}))

    model = manager.get_model("lb_narrow")

    assert model.get_model_capabilities().generation_options == frozenset({"top_p"})
    prepared = adapter_of(model).prepare(
        ModelRequest((Message.user("hi"),)), stream=False
    )
    assert set(prepared.payload["request"]) == {"model", "messages"}


def test_load_balancer_narrowed_options_refuse_explicit_temperature():
    config = ModelSettings(
        provider="load_balancer",
        model_name="mistralai/Mistral-7B-Instruct-v0.3",
        temperature=0.2,
        kwargs={"manager_ip": "10.0.0.1", "generation_options": ["top_p"]},
    )
    manager = ModelManager(_settings({"lb_narrow_contradiction": config}))

    with pytest.raises(
        ConfigurationError,
        match="lb_narrow_contradiction.*does not carry the generation option",
    ):
        manager.get_model("lb_narrow_contradiction")


@contextlib.contextmanager
def _huggingface_load_mocked():
    """Stands in for the weights, so a HuggingFace row builds with no download."""
    module = "fairlib.modules.mal.huggingface_adapter"
    with contextlib.ExitStack() as stack:
        tok_cls = stack.enter_context(patch(f"{module}.AutoTokenizer"))
        stack.enter_context(patch(f"{module}.AutoModelForCausalLM"))
        torch = stack.enter_context(patch(f"{module}.torch"))
        stack.enter_context(patch(f"{module}.TORCH_INSTALLED", True))
        stack.enter_context(patch(f"{module}.TRANSFORMERS_INSTALLED", True))
        stack.enter_context(patch(f"{module}.BitsAndBytesConfig"))
        torch.float16 = "float16"
        tok_cls.from_pretrained.return_value = MagicMock()
        yield


@pytest.mark.parametrize("provider", ["huggingface", "load_balancer"])
def test_rejects_credentials_in_hf_and_lb_nested_options(provider):
    kwargs: dict = {
        "options": {"temperature": {"authorization": "Bearer secret"}},
    }
    if provider == "huggingface":
        kwargs["verbose"] = False
    else:
        kwargs["manager_ip"] = "10.0.0.1"
    manager = ModelManager(
        _settings(
            {
                "alias": ModelSettings(
                    provider=provider,
                    model_name="model",
                    kwargs=kwargs,
                )
            }
        )
    )

    with pytest.raises(ConfigurationError, match="alias.*credential"):
        manager.get_model("alias")


def test_rejects_non_str_option_keys_through_manager_as_configuration_error():
    manager = ModelManager(
        _settings(
            {
                "hfx": ModelSettings(
                    provider="huggingface",
                    model_name="tinyllama",
                    kwargs={"options": {5: 1, "bogus": 1}, "verbose": False},
                )
            }
        )
    )

    with pytest.raises(ConfigurationError, match="hfx.*keys must be str"):
        manager.get_model("hfx")


def test_load_balancer_explicit_unsupported_kwarg_stays_rejected():
    config = ModelSettings(
        provider="load_balancer",
        model_name="model",
        kwargs={
            "manager_ip": "model-host",
            "generation_options": ["top_p"],
            "frequency_penalty": 1.0,
        },
    )
    manager = ModelManager(_settings({"lb_narrow": config}))

    with pytest.raises(ConfigurationError, match="lb_narrow.*frequency_penalty"):
        manager.get_model("lb_narrow")


def test_load_balancer_non_iterable_generation_options_is_typed():
    config = ModelSettings(
        provider="load_balancer",
        model_name="model",
        kwargs={"manager_ip": "model-host", "generation_options": 7},
    )
    manager = ModelManager(_settings({"lb_bad": config}))

    with pytest.raises(
        ConfigurationError, match="lb_bad.*generation_options.*iterable"
    ):
        manager.get_model("lb_bad")


def test_load_balancer_hostile_generation_options_failure_is_typed():
    class HostileOptions:
        def __iter__(self):
            raise RuntimeError("do not escape")

    config = ModelSettings(
        provider="load_balancer",
        model_name="model",
        kwargs={
            "manager_ip": "model-host",
            "generation_options": HostileOptions(),
        },
    )
    manager = ModelManager(_settings({"lb_bad": config}))

    with pytest.raises(ConfigurationError, match="lb_bad.*generation_options"):
        manager.get_model("lb_bad")


def test_every_evaluation_route_builds_with_its_options(monkeypatch):
    """Each grid route builds through ModelManager with its options accepted.

    The adapters' heavy clients are mocked; construction still runs each
    adapter's option rule on the route's options, so a provider name a route
    passes that its adapter does not declare fails here, not in the grid.
    """
    from fairlib.evaluation.composition import load_routes

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    routes = load_routes()
    manager = ModelManager(routes)
    built = {}
    described = {}
    with contextlib.ExitStack() as stack:
        stack.enter_context(_huggingface_load_mocked())
        genai = pytest.importorskip("google.genai")
        stack.enter_context(patch("fairlib.modules.mal.gemini_adapter.genai", genai))
        stack.enter_context(patch.object(genai, "Client", MagicMock()))
        for name in manager.list_models():
            model = manager.get_model(name)
            built[name] = type(model).__name__
            described[name] = model.describe_config()
    for name in ("hf-qwen25-14b", "hf-qwen25-7b", "hf-gemma3-12b"):
        assert described[name].adapter_kwargs["do_sample"] is False
        assert described[name].adapter_kwargs["capture_rendered_prompt"] is True
    assert built == {
        "hf-qwen25-14b": "ChatModel",
        "hf-qwen25-7b": "ChatModel",
        "hf-gemma3-12b": "ChatModel",
        "ollama-qwen25-14b": "ChatModel",
        "ollama-llama31-8b": "ChatModel",
        "gemini-flash": "ChatModel",
    }


def _guard_of(model):
    """The timeout and max_retries a built ChatModel states."""
    held = model.describe_config().adapter_kwargs
    return held.get("timeout"), held.get("max_retries", 0)


class TestTheGuardOfARow:
    """A row's timeout and max_retries reach the ChatModel around a built adapter."""

    def _manager(self, factory, llm_timeout=17, llm_retries=3, **row):
        settings = _settings(
            {"row": ModelSettings(provider="scripted", model_name="m", kwargs=row)},
            llm_timeout=llm_timeout,
        )
        settings.llm.max_retries = llm_retries
        return ModelManager(settings, providers={"scripted": factory})

    class _Built(ScriptedAdapter):
        def __init__(self, model_name):
            super().__init__(["built"])

    def test_the_settings_are_the_default(self):
        model = self._manager(self._Built).get_model("row")
        assert _guard_of(model) == (17.0, 3)

    def test_a_row_wins(self):
        manager = self._manager(self._Built, timeout=5, max_retries=1)
        assert _guard_of(manager.get_model("row")) == (5.0, 1)

    def test_a_row_can_turn_each_off(self):
        manager = self._manager(self._Built, timeout=None, max_retries=0)
        assert _guard_of(manager.get_model("row")) == (None, 0)

    def test_a_shipped_adapter_is_built_without_them(self):
        """The load rig's row: the adapter takes the address, and ChatModel the guard."""
        row = ModelSettings(
            provider="load_balancer",
            model_name="m",
            kwargs={
                "manager_ip": "127.0.0.1",
                "port": 8000,
                "timeout": 120,
                "max_retries": 1,
            },
        )
        model = ModelManager(_settings({"lb": row})).get_model("lb")
        assert type(model) is ChatModel
        assert _guard_of(model) == (120.0, 1)

    def test_a_function_taking_max_retries_a_row_does_not_state_builds_an_adapter(self):
        """It was handed nothing, and the model takes settings.llm.max_retries."""

        def factory(model_name, max_retries=9):
            return ScriptedAdapter(["built"])

        model = self._manager(factory).get_model("row")
        assert _guard_of(model) == (17.0, 3)

    def test_a_function_that_takes_neither_builds_an_adapter_under_them(self):
        def factory(model_name):
            return ScriptedAdapter(["built"])

        model = self._manager(factory).get_model("row")
        assert _guard_of(model) == (17.0, 3)

    def test_a_function_that_does_not_take_a_stated_max_retries_builds_under_it(self):
        def factory(model_name):
            return ScriptedAdapter(["built"])

        model = self._manager(factory, max_retries=2).get_model("row")
        assert _guard_of(model) == (17.0, 2)


def test_a_null_llm_timeout_leaves_the_chat_model_with_no_deadline():
    manager = ModelManager(
        _settings(
            {"m": ModelSettings(provider="scripted", model_name="x")}, llm_timeout=None
        ),
        providers={"scripted": _recording_factory([])},
    )
    assert _guard_of(manager.get_model("m"))[0] is None


def test_an_unbindable_configuration_message_holds_no_raw_exception_text():
    class _Unrenderable(TypeError):
        def __str__(self) -> str:
            raise RuntimeError("a message that cannot be rendered")

    class _Signature(Signature):
        def bind(self, *args, **kwargs):
            raise _Unrenderable()

    def factory(model_name):
        return _carrying_adapter()

    factory.__signature__ = _Signature()  # pyright: ignore[reportFunctionMemberAccess]
    manager = ModelManager(
        _settings({"local": ModelSettings(provider="ollama", model_name="qwen:7b")}),
        providers={"ollama": factory},
    )
    with pytest.raises(ConfigurationError) as caught:
        manager.get_model("local")
    assert "<unrenderable" in str(caught.value)


class _Named(ScriptedAdapter):
    """An adapter class a row can name: it takes the row's model_name."""

    def __init__(self, model_name):
        super().__init__(["built"])
        self.model_name = model_name


def _row_settings(
    provider: str = "mine", llm_timeout: int = 17, llm_retries: int = 3, **row: Any
) -> AppSettings:
    settings = _settings(
        {"row": ModelSettings(provider=provider, model_name="m", **row)},
        llm_timeout=llm_timeout,
    )
    settings.llm.max_retries = llm_retries
    return settings


class TestProviders:
    """A provider name an adopter gives the manager, for a row to name."""

    def test_a_row_names_an_adapter_class(self):
        manager = ModelManager(_row_settings(), providers={"mine": _Named})
        model = manager.get_model("row")
        assert type(model) is ChatModel
        assert type(adapter_of(model)) is _Named
        assert adapter_of(model).model_name == "m"

    def test_a_row_names_a_function_building_one(self):
        manager = ModelManager(
            _row_settings(), providers={"mine": lambda model_name: _Named(model_name)}
        )
        assert type(adapter_of(manager.get_model("row"))) is _Named

    def test_a_name_is_compared_lowercased(self):
        manager = ModelManager(
            _row_settings(provider="MiNe"), providers={"mINe": _Named}
        )
        assert type(adapter_of(manager.get_model("row"))) is _Named

    def test_a_name_given_wins_over_a_shipped_one(self):
        manager = ModelManager(
            _row_settings(provider="ollama"), providers={"Ollama": _Named}
        )
        assert type(adapter_of(manager.get_model("row"))) is _Named

    def test_a_shipped_name_still_builds_beside_them(self):
        settings = _row_settings(provider="load_balancer", kwargs={"manager_ip": "h"})
        manager = ModelManager(settings, providers={"mine": _Named})
        assert type(adapter_of(manager.get_model("row"))).__name__ == (
            "LoadBalancerAdapter"
        )

    def test_a_name_nobody_gave_is_refused_naming_the_alias(self):
        manager = ModelManager(
            _row_settings(provider="yours"), providers={"mine": _Named}
        )
        with pytest.raises(ConfigurationError, match="row.*Unsupported.*yours"):
            manager.get_model("row")

    def test_the_map_given_is_read_once_at_construction(self):
        given = {"mine": _Named}
        manager = ModelManager(_row_settings(), providers=given)
        given.clear()
        assert type(adapter_of(manager.get_model("row"))) is _Named

    @pytest.mark.parametrize(
        ("providers", "named"),
        [
            ({7: _Named}, "int"),
            ({"": _Named}, "''"),
            ({"mine": 3}, "'mine'.*int"),
            ({"mine": None}, "'mine'.*NoneType"),
            ({"Mine": _Named, "mine": _Named}, "mine"),
            (["mine"], "list"),
        ],
    )
    def test_a_bad_entry_is_refused_at_construction(self, providers, named):
        with pytest.raises(ConfigurationError, match=f"providers.*{named}"):
            ModelManager(_row_settings(), providers=providers)

    def test_a_key_claiming_to_be_a_str_is_refused(self):
        class _Claims:
            @property
            def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
                return str

        with pytest.raises(ConfigurationError, match="providers.*_Claims"):
            ModelManager(
                _row_settings(),
                providers={_Claims(): _Named},  # pyright: ignore[reportArgumentType]
            )

    def test_a_map_whose_reading_raises_is_refused(self):
        class _Hostile(dict):
            def items(self):
                raise RuntimeError("do not escape")

        with pytest.raises(ConfigurationError, match="providers.*do not escape"):
            ModelManager(_row_settings(), providers=_Hostile())


class TestOnePath:
    """What a factory builds is an adapter, and the manager returns the ChatModel."""

    def test_a_factory_building_a_chat_model_is_refused(self):
        def factory(model_name):
            return ChatModel(ScriptedAdapter(["x"]))

        manager = ModelManager(_row_settings(), providers={"mine": factory})  # pyright: ignore[reportArgumentType]
        with pytest.raises(
            ConfigurationError, match="row.*built a value of type ChatModel"
        ):
            manager.get_model("row")

    def test_a_factory_building_anything_else_is_refused_each_time(self):
        calls = []

        def factory(model_name):
            calls.append(model_name)
            return object()

        manager = ModelManager(_row_settings(), providers={"mine": factory})  # pyright: ignore[reportArgumentType]
        for _ in range(2):
            with pytest.raises(
                ConfigurationError, match="row.*built a value of type object"
            ):
                manager.get_model("row")
        assert calls == ["m", "m"]

    def test_an_object_claiming_to_be_an_adapter_is_refused(self):
        class _Claims:
            @property
            def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
                return AbstractModelAdapter

        manager = ModelManager(
            _row_settings(),
            providers={"mine": lambda model_name: _Claims()},  # pyright: ignore[reportArgumentType]
        )
        with pytest.raises(
            ConfigurationError, match="row.*built a value of type _Claims"
        ):
            manager.get_model("row")

    def test_settings_llm_reaches_the_chat_model_around_a_function(self):
        manager = ModelManager(
            _row_settings(), providers={"mine": lambda model_name: _Named(model_name)}
        )
        assert _guard_of(manager.get_model("row")) == (17.0, 3)

    def test_the_held_keys_never_reach_the_factory(self):
        seen = []

        class _Carries(_Named):
            def get_model_capabilities(self):
                return fake_capabilities(generation_options=frozenset({"temperature"}))

        def factory(**kwargs):
            seen.append(kwargs)
            return _Carries(kwargs["model_name"])

        row = {
            "temperature": 0.2,
            "kwargs": {"options": {}, "timeout": 5, "max_retries": 1, "extra": 9},
        }
        manager = ModelManager(_row_settings(**row), providers={"mine": factory})
        model = manager.get_model("row")
        assert seen == [{"model_name": "m", "extra": 9}]
        assert _guard_of(model) == (5.0, 1)
        assert model.describe_config().adapter_kwargs["options"] == {"temperature": 0.2}

    @pytest.mark.parametrize(
        ("key", "factory"),
        [
            ("options", lambda model_name, options: pytest.fail("it ran")),
            ("timeout", lambda model_name, timeout: pytest.fail("it ran")),
            ("max_retries", lambda model_name, max_retries: pytest.fail("it ran")),
            (
                "capture_rendered_prompt",
                lambda model_name, capture_rendered_prompt: pytest.fail("it ran"),
            ),
        ],
    )
    def test_a_factory_requiring_a_held_key_is_refused_unbuilt_saying_why(
        self, key, factory
    ):
        manager = ModelManager(_row_settings(), providers={"mine": factory})
        with pytest.raises(ConfigurationError, match=f"row.*{key}") as caught:
            manager.get_model("row")
        assert "a ChatModel holds options, capture_rendered_prompt" in str(caught.value)

    def test_a_class_that_takes_options_is_built_without_them(self):
        class _TakesOptions(_Named):
            def __init__(self, model_name, options=None):
                super().__init__(model_name)
                self.held = options

            def get_model_capabilities(self):
                return fake_capabilities(generation_options=frozenset({"stop"}))

        row: Dict[str, Any] = {"kwargs": {"options": {"stop": ["END"]}}}
        manager = ModelManager(_row_settings(**row), providers={"mine": _TakesOptions})
        model = manager.get_model("row")
        assert adapter_of(model).held is None
        assert _held_options(model) == {"stop": ["END"]}

    def test_a_row_without_capture_leaves_it_off(self):
        manager = ModelManager(_row_settings(), providers={"mine": _Named})
        assert manager.get_model("row").capture_rendered_prompt is False

    def test_a_typo_beside_capture_is_refused_unbuilt(self):
        built = []

        def factory(model_name):
            built.append(model_name)
            return _Named(model_name)

        row: Dict[str, Any] = {
            "kwargs": {"capture_rendered_prompt": True, "temprature": 1}
        }
        manager = ModelManager(_row_settings(**row), providers={"mine": factory})
        with pytest.raises(ConfigurationError, match="row.*temprature"):
            manager.get_model("row")
        assert built == []

    def test_capture_reaches_the_chat_model_and_never_a_factory_that_names_it(self):
        taken = []

        def factory(model_name, capture_rendered_prompt=False):
            taken.append(capture_rendered_prompt)
            return _Named(model_name)

        row: Dict[str, Any] = {"kwargs": {"capture_rendered_prompt": True}}
        manager = ModelManager(_row_settings(**row), providers={"mine": factory})
        assert manager.get_model("row").capture_rendered_prompt is True
        assert taken == [False]

    def test_capture_never_reaches_a_factory_that_takes_any_keyword(self):
        taken = []

        def factory(model_name, **rest):
            taken.append(rest)
            return _Named(model_name)

        row: Dict[str, Any] = {"kwargs": {"capture_rendered_prompt": True}}
        manager = ModelManager(_row_settings(**row), providers={"mine": factory})
        assert manager.get_model("row").capture_rendered_prompt is True
        assert taken == [{}]

    def test_capture_reaches_the_chat_model_around_a_function_that_does_not_take_it(
        self,
    ):
        row: Dict[str, Any] = {"kwargs": {"capture_rendered_prompt": True}}
        manager = ModelManager(
            _row_settings(**row),
            providers={"mine": lambda model_name: _Named(model_name)},
        )
        assert manager.get_model("row").capture_rendered_prompt is True


class TestRefusedBeforeTheBuild:
    """What a ChatModel refuses without its adapter is refused with nothing built."""

    @pytest.mark.parametrize(
        ("row", "named"),
        [
            ({"capture_rendered_prompt": "yes"}, "capture_rendered_prompt"),
            ({"options": 7}, "options.*mapping"),
            ({"options": {5: 1}}, "keys must be str"),
            ({"options": {"api_key": "k"}}, "credential"),
            ({"options": {"response_schema": {}}}, "per-call"),
            ({"timeout": 0}, "timeout"),
            ({"timeout": "soon"}, "timeout"),
            ({"max_retries": -1}, "max_retries"),
            ({"max_retries": True}, "max_retries"),
        ],
    )
    def test_a_bad_row_never_reaches_the_factory(self, row, named):
        built = []

        def factory(**kwargs):
            built.append(kwargs)
            return _Named("m")

        manager = ModelManager(_row_settings(kwargs=row), providers={"mine": factory})
        with pytest.raises(ConfigurationError, match=f"row.*{named}"):
            manager.get_model("row")
        assert built == []

    def test_a_bad_setting_of_the_llm_section_never_reaches_the_factory(self):
        built = []

        def factory(**kwargs):
            built.append(kwargs)
            return _Named("m")

        manager = ModelManager(
            _row_settings(llm_timeout=-1), providers={"mine": factory}
        )
        with pytest.raises(ConfigurationError, match="row.*timeout"):
            manager.get_model("row")
        assert built == []

    def test_an_option_the_adapter_does_not_carry_is_refused_once_it_is_built(self):
        built = []

        def factory(model_name):
            built.append(model_name)
            return _Named(model_name)

        row: Dict[str, Any] = {"kwargs": {"options": {"bogus": 1}}}
        manager = ModelManager(_row_settings(**row), providers={"mine": factory})
        with pytest.raises(ConfigurationError, match="row.*bogus"):
            manager.get_model("row")
        assert built == ["m"]
        with pytest.raises(ConfigurationError, match="row.*bogus"):
            manager.get_model("row")
        assert built == ["m", "m"]

    def test_a_huggingface_row_refused_for_its_options_imports_no_weights(self):
        row = ModelSettings(
            provider="huggingface",
            model_name="never-downloaded",
            kwargs={"options": {"api_key": "k"}},
        )
        with patch(
            "fairlib.modules.mal.huggingface_adapter.HuggingFaceAdapter.__init__",
            return_value=None,
        ) as loads:
            with pytest.raises(ConfigurationError, match="alias.*credential"):
                ModelManager(_settings({"alias": row})).get_model("alias")
        loads.assert_not_called()


class _NarrowConfigurationError(ConfigurationError):
    """A subclass the manager must not flatten into its base."""


class TestAFailureOfAFactory:
    """Nothing raw comes out of a factory: a failure is typed, naming the alias."""

    @staticmethod
    def _failing(failure):
        def factory(model_name):
            raise failure

        return ModelManager(_row_settings(), providers={"mine": factory})

    def test_a_raw_exception_is_a_configuration_error(self):
        failure = ValueError("the row is wrong")
        with pytest.raises(ConfigurationError) as caught:
            self._failing(failure).get_model("row")
        assert type(caught.value) is ConfigurationError
        assert caught.value.__cause__ is not None
        assert caught.value.__cause__.__cause__ is failure
        assert "'row'" in str(caught.value)
        assert "ValueError" in str(caught.value)
        assert "the row is wrong" in str(caught.value)

    def test_a_raw_type_error_inside_a_factory_is_told_from_one_that_cannot_bind(self):
        with pytest.raises(ConfigurationError, match="row.*TypeError.*inside"):
            self._failing(TypeError("inside")).get_model("row")

    def test_an_exception_that_cannot_render_itself_is_typed(self):
        class _Unrenderable(Exception):
            def __str__(self):
                raise RuntimeError("no text")

        with pytest.raises(ConfigurationError, match="row.*_Unrenderable"):
            self._failing(_Unrenderable()).get_model("row")

    def test_a_configuration_error_gets_the_alias(self):
        with pytest.raises(ConfigurationError, match="row.*the factory says so"):
            self._failing(ConfigurationError("the factory says so")).get_model("row")

    @pytest.mark.parametrize(
        "failure",
        [
            _NarrowConfigurationError("a subclass stays itself"),
            AdapterError("any other fairlib error"),
        ],
    )
    def test_a_fairlib_error_keeps_its_type_and_gains_one_note_naming_the_row(
        self, failure
    ):
        with pytest.raises(type(failure)) as caught:
            self._failing(failure).get_model("row")
        assert caught.value is failure
        assert caught.value.__notes__ == [
            "Building model 'row' with provider 'mine' raised this."
        ]

    def test_a_fairlib_error_from_the_chat_model_around_it_names_the_alias_too(self):
        failure = AdapterError("its declaration needs the provider")

        class _Declares(_Named):
            def get_model_capabilities(self):
                raise failure

        row: Dict[str, Any] = {"kwargs": {"options": {"temperature": 0.2}}}
        manager = ModelManager(_row_settings(**row), providers={"mine": _Declares})
        with pytest.raises(AdapterError) as caught:
            manager.get_model("row")
        assert caught.value is failure
        assert caught.value.__notes__ == [
            "Building model 'row' with provider 'mine' raised this."
        ]

    def test_a_fairlib_error_importing_a_shipped_adapter_names_the_alias_too(self):
        failure = AdapterError("its import needs the provider")
        row = ModelSettings(provider="openai", model_name="m")
        with patch(
            "fairlib.modules.mal.model_manager.import_module", side_effect=failure
        ):
            with pytest.raises(AdapterError) as caught:
                ModelManager(_settings({"row": row})).get_model("row")
        assert caught.value is failure
        assert caught.value.__notes__ == [
            "Building model 'row' with provider 'openai' raised this."
        ]

    @pytest.mark.parametrize(
        "failure",
        [
            ImportError("pip install the-extra"),
            MissingExtraError("install it", extra="the-extra", package="the-package"),
        ],
    )
    def test_an_import_error_says_what_to_install(self, failure):
        with pytest.raises(ImportError) as caught:
            self._failing(failure).get_model("row")
        assert caught.value is failure

    def test_a_failure_leaves_nothing_cached(self):
        calls = []

        def factory(model_name):
            calls.append(model_name)
            raise ValueError("x")

        manager = ModelManager(_row_settings(), providers={"mine": factory})
        for _ in range(2):
            with pytest.raises(ConfigurationError):
                manager.get_model("row")
        assert calls == ["m", "m"]

    def test_a_row_key_named_like_the_binding_arguments_is_only_a_row_key(self):
        row: Dict[str, Any] = {"kwargs": {"what": 1, "rule": 2, "accepted": 3}}
        manager = ModelManager(_row_settings(**row), providers={"mine": _Named})
        with pytest.raises(ConfigurationError, match="row.*unexpected keyword"):
            manager.get_model("row")

    def test_a_callable_with_no_readable_signature_is_refused(self):
        manager = ModelManager(_row_settings(), providers={"mine": dict})  # pyright: ignore[reportArgumentType]
        with pytest.raises(ConfigurationError, match="row.*signature"):
            manager.get_model("row")

    def test_a_signature_that_raises_is_refused(self):
        class _Hostile:
            @property
            def __signature__(self):
                raise RuntimeError("do not escape")

            def __call__(self, model_name):
                return _Named(model_name)

        manager = ModelManager(_row_settings(), providers={"mine": _Hostile()})
        with pytest.raises(ConfigurationError, match="row.*signature.*do not escape"):
            manager.get_model("row")
