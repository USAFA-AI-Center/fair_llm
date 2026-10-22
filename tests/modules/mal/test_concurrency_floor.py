# <NOT_REVIEWED>
"""Each shipped adapter declares the concurrency floor its client side guarantees."""

import pytest


def _huggingface():
    from tests.modules.mal.test_huggingface_adapter import _make_adapter

    adapter, _ = _make_adapter()
    return adapter


def _openai():
    pytest.importorskip("openai")
    from tests.modules.mal.test_openai_adapter import _make_adapter

    return _make_adapter()[0]


def _anthropic():
    pytest.importorskip("anthropic")
    from tests.modules.mal.test_anthropic_adapter import _make_adapter

    return _make_adapter()[0]


def _gemini():
    pytest.importorskip("google.genai")
    from tests.modules.mal.test_gemini_adapter import _make_adapter

    return _make_adapter()[0]


def _ollama():
    pytest.importorskip("httpx")
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    return OllamaAdapter(model_name="llama3")


def _load_balancer():
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
    from tests.modules.mal.lb_transport import json_response, patched_transport

    with patched_transport() as transport:
        transport.get.return_value = json_response({"supported_models": ["m"]})
        return LoadBalancerAdapter(
            manager_ip="10.0.0.1", model="m", preload_model=False, verbose=False
        )


@pytest.mark.parametrize(
    ("build", "floor"),
    [
        # One generation runs at a time per instance.
        (_huggingface, 1),
        # The SDK clients' connection pools.
        (_openai, 1000),
        (_anthropic, 1000),
        # The synchronous calls' connection pool.
        (_gemini, 100),
        # The adapter builds its clients with no connection cap.
        (_ollama, None),
        # The manager admits and queues; its clients carry no connection cap.
        (_load_balancer, None),
    ],
    ids=["huggingface", "openai", "anthropic", "gemini", "ollama", "load_balancer"],
)
def test_the_adapter_declares_its_concurrency_floor(build, floor):
    adapter = build()
    assert adapter.get_model_capabilities().guaranteed_concurrent_calls == floor
