from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fairlib.core.config_schemas import APIKeys, ModelSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.modules.mal import model_manager as manager_module
from fairlib.modules.mal.model_manager import ModelManager


def _settings(models, **api_keys):
    return SimpleNamespace(models=models, api_keys=APIKeys(**api_keys))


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


@pytest.mark.parametrize(
    ("provider", "api_keys", "expected"),
    [
        (
            "openai",
            {"openai_api_key": "openai-key"},
            {"model_name": "model", "api_key": "openai-key", "timeout": 3},
        ),
        (
            "anthropic",
            {"anthropic_api_key": "anthropic-key"},
            {"model_name": "model", "api_key": "anthropic-key", "timeout": 3},
        ),
        (
            "ollama",
            {},
            {
                "model_name": "model",
                "host": "http://model-host:11434",
                "options": {"temperature": 0.2, "max_tokens": 64},
            },
        ),
        (
            "huggingface",
            {},
            {
                "model_name": "model",
                "quantized": True,
                "temperature": 0.2,
                "max_new_tokens": 64,
            },
        ),
        (
            "load_balancer",
            {},
            {
                "model": "model",
                "manager_ip": "model-host",
                "temperature": 0.2,
                "max_tokens": 64,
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
            "options": {
                "temperature": 0.1,
                "num_predict": 10,
                "max_tokens": 2000,
            },
        }
    ]


def test_rejects_unknown_model_id_type_and_provider():
    manager = ModelManager(
        _settings({"bad": ModelSettings(provider="unknown", model_name="model")})
    )

    with pytest.raises(ConfigurationError, match="not configured"):
        manager.get_model("missing")
    with pytest.raises(ConfigurationError, match="Unknown model type"):
        manager.get_model("bad", "embedding")
    with pytest.raises(ConfigurationError, match="Unsupported model provider"):
        manager.get_model("bad")


def test_rejects_model_that_does_not_implement_requested_interface(monkeypatch):
    monkeypatch.setitem(manager_module._PROVIDERS, "ollama", lambda **_kwargs: object())
    manager = ModelManager(
        _settings({"local": ModelSettings(provider="ollama", model_name="model")})
    )

    with pytest.raises(ConfigurationError, match="does not implement"):
        manager.get_model("local")
