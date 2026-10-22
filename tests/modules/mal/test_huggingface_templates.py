# <NOT_REVIEWED>
"""The chat templates of the cached local models, read offline on the CPU.

HuggingFaceAdapter decides tool_results at load by rendering a paired tool
turn through the tokenizer's own template, and refuses with a typed error a
conversation the template refuses. These tests run the real templates of
the models this host caches; a model whose tokenizer is not cached skips.
"""

from __future__ import annotations

import pytest

transformers = pytest.importorskip("transformers")
huggingface_hub = pytest.importorskip("huggingface_hub")

from fairlib.modules.mal.huggingface_adapter import (  # noqa: E402
    _renders_paired_tool_turn,
)


def _tokenizer(repo: str):
    cached = huggingface_hub.try_to_load_from_cache(repo, "tokenizer_config.json")
    if not isinstance(cached, str):
        pytest.skip(f"{repo} tokenizer is not cached on this host")
    try:
        return transformers.AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except Exception as exc:  # noqa: BLE001 - an unloadable cache is a skip
        pytest.skip(f"{repo} tokenizer does not load offline: {type(exc).__name__}")


@pytest.mark.parametrize(
    ("repo", "expected"),
    [
        ("Qwen/Qwen2.5-7B-Instruct", True),
        ("Qwen/Qwen2.5-14B-Instruct", True),
        ("mistralai/Ministral-8B-Instruct-2410", True),
        ("Qwen/Qwen3-Coder-30B-A3B-Instruct", True),
        ("google/gemma-3-12b-it", False),
    ],
)
def test_the_paired_probe_decides_tool_results(repo, expected):
    assert _renders_paired_tool_turn(_tokenizer(repo)) is expected


_PORTABLE = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "A1"},
    {"role": "user", "content": "Observation: 5\n\nContinue."},
]
_LATE_SYSTEM = [
    {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "A1"},
    {"role": "system", "content": "Observation: 5"},
]


@pytest.mark.parametrize(
    "repo", ["google/gemma-3-12b-it", "mistralai/Ministral-8B-Instruct-2410"]
)
def test_a_strict_template_refuses_a_late_system_turn_and_renders_the_portable_shape(
    repo,
):
    tokenizer = _tokenizer(repo)
    with pytest.raises(Exception):
        tokenizer.apply_chat_template(
            _LATE_SYSTEM, tokenize=False, add_generation_prompt=True
        )
    rendered = tokenizer.apply_chat_template(
        _PORTABLE, tokenize=False, add_generation_prompt=True
    )
    assert rendered.index("U1") < rendered.index("A1") < rendered.index("Continue.")


def test_a_refusing_template_reaches_the_caller_as_a_configuration_error():
    from unittest.mock import MagicMock

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.message import Message
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    adapter = object.__new__(HuggingFaceAdapter)
    adapter.tokenizer = _tokenizer("google/gemma-3-12b-it")
    adapter.model_name = "google/gemma-3-12b-it"
    adapter.model = MagicMock()
    adapter.enable_streaming = False
    adapter._do_sample = False
    # Two user turns in a row pass the role check; the strict template
    # refuses them, and the refusal is typed with the template's message.
    with pytest.raises(ConfigurationError, match="roles must alternate"):
        adapter._format_prompt(
            [Message(role="user", content="a"), Message(role="user", content="b")]
        )
