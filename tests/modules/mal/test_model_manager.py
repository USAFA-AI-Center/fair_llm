# <NOT_REVIEWED>
import contextlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from inspect import signature
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.config_schemas import APIKeys, ModelSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.message import Message
from fairlib.core.model_events import ModelRequest
from fairlib.modules.mal import model_manager as manager_module
from fairlib.modules.mal.model_manager import ModelManager
from tests.modules.mal.adapter_access import adapter_of


def _settings(models, llm_timeout=120, default_model=None, **api_keys):
    if default_model is None and models:
        default_model = next(iter(models))
    return SimpleNamespace(
        models=models,
        default_model=default_model,
        api_keys=APIKeys(**api_keys),
        llm=SimpleNamespace(timeout=llm_timeout, max_retries=0),
    )


def _recording_factory(calls):
    def build(**kwargs):
        calls.append(kwargs)
        return MagicMock(spec=AbstractChatModel)

    return build


def test_lists_configured_models_and_caches_by_id(monkeypatch):
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", _recording_factory(calls))
    manager = ModelManager(
        _settings(
            {
                "local_a": ModelSettings(provider="ollama", model_name="qwen:7b"),
                "local_b": ModelSettings(provider="ollama", model_name="llama3"),
            }
        )
    )

    assert manager.list_models() == ["local_a", "local_b"]
    assert manager.get_model("local_a") is manager.get_model("local_a")
    assert len(calls) == 1


def test_get_model_none_resolves_default_and_caches(monkeypatch):
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", _recording_factory(calls))
    manager = ModelManager(
        _settings(
            {
                "tutor": ModelSettings(provider="ollama", model_name="qwen:7b"),
                "student": ModelSettings(provider="ollama", model_name="llama3"),
            },
            default_model="tutor",
        )
    )

    assert manager.get_model() is manager.get_model("tutor")
    assert manager.get_model() is manager.get_model()
    assert len(calls) == 1


def test_get_model_none_dangling_default_names_default_model(monkeypatch):
    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", _recording_factory([]))
    manager = ModelManager(
        _settings(
            {"tutor": ModelSettings(provider="ollama", model_name="qwen:7b")},
            default_model="nope",
        )
    )

    with pytest.raises(
        ConfigurationError, match=r"default_model 'nope' is not configured"
    ):
        manager.get_model()


def test_concurrent_first_access_builds_one_adapter(monkeypatch):
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        time.sleep(0.05)
        return MagicMock(spec=AbstractChatModel)

    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", build)
    manager = ModelManager(
        _settings({"local": ModelSettings(provider="ollama", model_name="qwen:7b")})
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        models = list(pool.map(lambda _: manager.get_model("local"), range(2)))

    assert models[0] is models[1]
    assert len(calls) == 1


def test_independent_aliases_build_concurrently(monkeypatch):
    entered = {"a": Event(), "b": Event()}
    release = Event()

    def build(**kwargs):
        entered[kwargs["model_name"]].set()
        assert release.wait(2)
        return MagicMock(spec=AbstractChatModel)

    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", build)
    manager = ModelManager(
        _settings(
            {
                name: ModelSettings(provider="ollama", model_name=name)
                for name in entered
            }
        )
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


@pytest.mark.parametrize("provider", manager_module._PROVIDERS)
def test_derived_kwargs_bind_to_production_adapter_signatures(provider):
    config = ModelSettings(
        provider=provider,
        model_name="model",
        kwargs={"manager_ip": "model-host"}
        if provider in {"load_balancer", "loadbalancer"}
        else {},
    )
    manager = ModelManager(_settings({"chosen": config}))

    factory = manager._resolve_factory(provider)
    kwargs = manager._adapter_kwargs(config)

    assert {"model_name", "timeout", "options"} <= set(kwargs)
    if issubclass(factory, AbstractModelAdapter):
        # A row's options and timeout reach the ChatModel around an adapter, never the
        # adapter.
        del kwargs["options"], kwargs["timeout"]
    signature(factory).bind(**kwargs)


def test_unlisted_provider_builds_with_shared_constructor_shape(monkeypatch):
    calls = []

    def plugin_factory(*, model_name, timeout=None, options=None, **kwargs):
        calls.append(
            {
                "model_name": model_name,
                "timeout": timeout,
                "options": options,
                **kwargs,
            }
        )
        return MagicMock(spec=AbstractChatModel)

    monkeypatch.setitem(manager_module._PROVIDERS, "plugin", plugin_factory)
    manager = ModelManager(
        _settings(
            {
                "plugin": ModelSettings(
                    provider="plugin",
                    model_name="acme-1",
                    temperature=0.1,
                )
            }
        )
    )

    manager.get_model("plugin")

    assert calls == [
        {
            "model_name": "acme-1",
            "timeout": 120,
            "options": {"temperature": 0.1},
        }
    ]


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
                "timeout": 3,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "anthropic",
            {"anthropic_api_key": "anthropic-key"},
            {
                "model_name": "model",
                "api_key": "anthropic-key",
                "timeout": 3,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "gemini",
            {"gemini_api_key": "gemini-key"},
            {
                "model_name": "model",
                "api_key": "gemini-key",
                "timeout": 3,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "ollama",
            {},
            {
                "model_name": "model",
                "host": "http://model-host:11434",
                "timeout": 120,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "huggingface",
            {},
            {
                "model_name": "model",
                "quantized": True,
                "timeout": 120,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "load_balancer",
            {},
            {
                "model_name": "model",
                "manager_ip": "model-host",
                "timeout": 120,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
    ],
)
def test_builds_each_provider_with_entry_kwargs(
    monkeypatch, provider, api_keys, expected
):
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, provider, _recording_factory(calls))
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
        )
    )

    manager.get_model("chosen")

    assert calls == [expected]


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        (
            "hf",
            {
                "model_name": "model",
                "timeout": 120,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "local",
            {
                "model_name": "model",
                "timeout": 120,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "loadbalancer",
            {
                "model_name": "model",
                "manager_ip": "model-host",
                "timeout": 120,
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
    ],
)
def test_builds_provider_aliases_with_canonical_kwargs(monkeypatch, provider, expected):
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, provider, _recording_factory(calls))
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
        )
    )

    manager.get_model("chosen")

    assert calls == [expected]


def test_global_llm_timeout_is_forwarded(monkeypatch):
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", _recording_factory(calls))
    manager = ModelManager(
        _settings(
            {"local": ModelSettings(provider="ollama", model_name="model")},
            llm_timeout=17,
        )
    )

    manager.get_model("local")

    assert calls[0]["timeout"] == 17


def test_explicit_adapter_kwargs_override_derived_defaults(monkeypatch):
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", _recording_factory(calls))
    manager = ModelManager(
        _settings(
            {
                "local": ModelSettings(
                    provider="ollama",
                    model_name="configured",
                    kwargs={
                        "model_name": "override",
                        "options": {"temperature": 0.1, "num_predict": 10},
                    },
                )
            }
        )
    )

    manager.get_model("local")

    assert calls == [
        {
            "model_name": "override",
            "timeout": 120,
            "options": {
                "temperature": 0.1,
                "num_predict": 10,
            },
        }
    ]


def test_null_adapter_options_normalize_to_empty_mapping(monkeypatch):
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", _recording_factory(calls))
    manager = ModelManager(
        _settings(
            {
                "local": ModelSettings(
                    provider="ollama",
                    model_name="model",
                    kwargs={"options": None},
                )
            }
        )
    )

    manager.get_model("local")

    assert calls[0]["options"] == {}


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


def test_unset_packaged_api_keys_are_not_forwarded(monkeypatch):
    """Null settings keys must leave api_key unset so adapters can use env vars."""
    calls = []
    monkeypatch.setitem(manager_module._PROVIDERS, "openai", _recording_factory(calls))
    manager = ModelManager(
        _settings(
            {
                "openai_gpt4": ModelSettings(
                    provider="openai",
                    model_name="gpt-4o",
                )
            }
        )
    )

    manager.get_model("openai_gpt4")

    assert "api_key" not in calls[0]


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
    from fairlib.core._model_gates import _credential_option_path

    assert _credential_option_path(options) == expected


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


@pytest.mark.parametrize("provider", manager_module._PROVIDERS)
def test_rejects_misspelled_kwarg_for_every_production_adapter(provider):
    kwargs = {"temperture": 0.2}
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
        stack.enter_context(patch(f"{module}.pipeline"))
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

    with _huggingface_load_mocked():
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


def test_rejects_a_model_that_is_not_a_chat_model(monkeypatch):
    calls = []

    def build(**_kwargs):
        calls.append(None)
        return object()

    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", build)
    manager = ModelManager(
        _settings({"local": ModelSettings(provider="ollama", model_name="model")})
    )

    with pytest.raises(ConfigurationError, match="does not implement"):
        manager.get_model("local")
    with pytest.raises(ConfigurationError, match="does not implement"):
        manager.get_model("local")

    assert len(calls) == 2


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
            model._checked_call_options({})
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

    def _manager(self, monkeypatch, factory, llm_timeout=17, llm_retries=3, **row):
        monkeypatch.setitem(manager_module._PROVIDERS, "scripted", factory)
        settings = _settings(
            {"row": ModelSettings(provider="scripted", model_name="m", kwargs=row)},
            llm_timeout=llm_timeout,
        )
        settings.llm.max_retries = llm_retries
        return ModelManager(settings)

    class _Built(ScriptedAdapter):
        def __init__(self, model_name):
            super().__init__(["built"])

    def test_the_settings_are_the_default(self, monkeypatch):
        model = self._manager(monkeypatch, self._Built).get_model("row")
        assert _guard_of(model) == (17.0, 3)

    def test_a_row_wins(self, monkeypatch):
        manager = self._manager(monkeypatch, self._Built, timeout=5, max_retries=1)
        assert _guard_of(manager.get_model("row")) == (5.0, 1)

    def test_a_row_can_turn_each_off(self, monkeypatch):
        manager = self._manager(monkeypatch, self._Built, timeout=None, max_retries=0)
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

    def test_a_function_that_takes_a_timeout_and_builds_an_adapter_is_refused(
        self, monkeypatch
    ):
        """The ChatModel holds the deadline, so handing it over would apply it twice."""

        def factory(model_name, timeout):
            return ScriptedAdapter(["built"])

        manager = self._manager(monkeypatch, factory)
        with pytest.raises(ConfigurationError, match="timeout.*ChatModel holds"):
            manager.get_model("row")

    def test_a_function_handed_a_stated_max_retries_that_builds_an_adapter_is_refused(
        self, monkeypatch
    ):
        def factory(model_name, max_retries):
            return ScriptedAdapter(["built"])

        manager = self._manager(monkeypatch, factory, max_retries=2)
        with pytest.raises(ConfigurationError, match="max_retries.*ChatModel holds"):
            manager.get_model("row")

    def test_a_refusal_names_all_a_function_was_handed(self, monkeypatch):
        def factory(model_name, options, timeout, max_retries):
            return ScriptedAdapter(["built"])

        manager = self._manager(monkeypatch, factory, max_retries=2)
        with pytest.raises(
            ConfigurationError, match="options, timeout, max_retries.*ChatModel holds"
        ):
            manager.get_model("row")

    def test_a_refused_function_leaves_nothing_cached(self, monkeypatch):
        def factory(model_name, timeout):
            return ScriptedAdapter(["built"])

        manager = self._manager(monkeypatch, factory)
        with pytest.raises(ConfigurationError):
            manager.get_model("row")
        assert manager._models == {}

    def test_a_function_taking_max_retries_a_row_does_not_state_builds_an_adapter(
        self, monkeypatch
    ):
        """It was handed nothing, and the model takes settings.llm.max_retries."""

        def factory(model_name, max_retries=9):
            return ScriptedAdapter(["built"])

        model = self._manager(monkeypatch, factory).get_model("row")
        assert _guard_of(model) == (17.0, 3)

    def test_a_function_that_takes_neither_builds_an_adapter_under_them(
        self, monkeypatch
    ):
        def factory(model_name):
            return ScriptedAdapter(["built"])

        model = self._manager(monkeypatch, factory).get_model("row")
        assert _guard_of(model) == (17.0, 3)

    def test_a_function_that_does_not_take_a_stated_max_retries_is_refused(
        self, monkeypatch
    ):
        def factory(model_name):
            return ScriptedAdapter(["built"])

        manager = self._manager(monkeypatch, factory, max_retries=2)
        with pytest.raises(ConfigurationError, match="max_retries"):
            manager.get_model("row")

    def test_a_function_that_builds_a_chat_model_sees_retries_a_row_states(
        self, monkeypatch
    ):
        calls = []
        manager = self._manager(monkeypatch, _recording_factory(calls), max_retries=2)
        manager.get_model("row")
        assert (calls[0]["timeout"], calls[0]["max_retries"]) == (17, 2)

    def test_a_function_that_builds_a_chat_model_takes_a_timeout(self, monkeypatch):
        def factory(model_name, options):
            return MagicMock(spec=AbstractChatModel)

        with pytest.raises(ConfigurationError, match="no timeout"):
            self._manager(monkeypatch, factory).get_model("row")


def test_the_adapter_kwargs_always_carry_the_timeout_slot():
    manager = ModelManager(
        _settings(
            {"m": ModelSettings(provider="ollama", model_name="x")}, llm_timeout=None
        )
    )
    kwargs = manager._adapter_kwargs(manager.settings.models["m"])
    assert "timeout" in kwargs
    assert kwargs["timeout"] is None


def test_an_unbindable_configuration_message_holds_no_raw_exception_text(monkeypatch):
    class _Unrenderable(TypeError):
        def __str__(self) -> str:
            raise RuntimeError("a message that cannot be rendered")

    class _Signature:
        def bind_partial(self, **kwargs):
            return None

        def bind(self, **kwargs):
            raise _Unrenderable()

    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", _recording_factory([]))
    monkeypatch.setattr(manager_module, "signature", lambda factory: _Signature())
    manager = ModelManager(
        _settings({"local": ModelSettings(provider="ollama", model_name="qwen:7b")})
    )
    with pytest.raises(ConfigurationError) as caught:
        manager.get_model("local")
    assert "<unrenderable" in str(caught.value)
