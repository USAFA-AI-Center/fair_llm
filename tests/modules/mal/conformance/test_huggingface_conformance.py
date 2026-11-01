# <NOT_REVIEWED>
# test_huggingface_conformance.py

"""The HuggingFaceAdapter through the model adapter suite, on a fake model and tokenizer.

Only the loading names are replaced; torch, the worker thread and the async streamer
are the real ones, so a stream runs the path a local model runs.
"""

import asyncio
import json
import time
from typing import Any, Dict, Iterator, List, Mapping
from unittest.mock import patch

import pytest

pytest.importorskip("transformers", reason="transformers not installed")
torch = pytest.importorskip("torch", reason="torch not installed")

from fairlib.conformance import check_conformance
from fairlib.conformance.model_adapters import ModelAdapterCase, ModelScenario
from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

_MODULE = "fairlib.modules.mal.huggingface_adapter"
_TOKEN = "hf-conformance-token"
_CONTROL_TEXTS = frozenset({"<|im_start|>", "<|im_end|>"})
_END_ID = 99
# The longest a hung generation holds its thread when nothing ever stops it, so a
# defect fails its row and leaves no thread behind.
_HANG_SECONDS = 30.0
# What a local model gives when its device is held elsewhere for the moment: the
# device may be free when the call goes out again.
_DEVICE_BUSY = "CUDA error: CUDA-capable device(s) is/are busy or unavailable"


class _Encoded(dict):
    """What a tokenizer call gives: the model's keywords, and a move to its device."""

    def to(self, device: Any) -> "_Encoded":
        return self


class _Tokenizer:
    """A templated tokenizer: its template shows every field of every turn as JSON."""

    chat_template = "{{ '<|im_start|>' }}{{ content }}{{ '<|im_end|>' }}"
    all_special_tokens = sorted(_CONTROL_TEXTS)
    added_tokens_decoder: Dict[int, Any] = {}
    clean_up_tokenization_spaces = False
    eos_token_id = _END_ID

    def apply_chat_template(
        self, messages: List[Mapping[str, Any]], **_keywords: Any
    ) -> str:
        return json.dumps(messages)

    def encode(self, text: str, **_keywords: Any) -> List[str]:
        return text.split()

    def __call__(self, text: str, **_keywords: Any) -> _Encoded:
        length = len(self.encode(text))
        return _Encoded(
            input_ids=torch.ones((1, length), dtype=torch.long), _prompt=text
        )


def _reply_text(prompt: str) -> str:
    """A reply that names the last turn, so a reply crossing to another call shows."""
    return f"ready: {json.loads(prompt)[-1]['content']}"


def _observe(criteria: Any, prompt_length: int, generated: int, last_id: int) -> None:
    """Run each stopping criterion once on the finished ids, as generate does per step."""
    ids = torch.full((1, prompt_length + generated), last_id, dtype=torch.long)
    for criterion in criteria:
        criterion(ids, None)


class _Model:
    """A fake model: its generate streams text through the real async streamer."""

    device = "cpu"

    def __init__(self, scenario: ModelScenario) -> None:
        self.scenario = scenario
        self._hung = False

    def run_scenario(self, criteria: Any) -> None:
        """Fail or hang as the scenario says: the first call only hangs, a later one replies."""
        if self.scenario is ModelScenario.TRANSIENT_FAILURE:
            raise RuntimeError(_DEVICE_BUSY)
        if self.scenario is ModelScenario.HANGS and not self._hung:
            self._hung = True
            ends = time.monotonic() + _HANG_SECONDS
            while time.monotonic() < ends:
                if any(criterion(None, None) for criterion in criteria):
                    return
                time.sleep(0.001)

    def named_parameters(self) -> Iterator[Any]:
        return iter(())

    def generate(
        self, input_ids: Any, _prompt: str, streamer: Any, **keywords: Any
    ) -> None:
        self.run_scenario(keywords["stopping_criteria"])
        text = _reply_text(_prompt)
        streamer.on_finalized_text(text[:3])
        streamer.on_finalized_text(text[3:])
        _observe(keywords["stopping_criteria"], input_ids.shape[-1], 2, _END_ID)
        streamer.end()


class _Pipeline:
    """A fake text-generation pipeline, one whole reply per call."""

    def __init__(self, model: _Model, tokenizer: _Tokenizer) -> None:
        self.model = model
        self._tokenizer = tokenizer

    def __call__(self, prompt: str, **keywords: Any) -> List[Dict[str, str]]:
        scenario = self.model.scenario
        self.model.run_scenario(keywords["stopping_criteria"])
        if scenario is ModelScenario.CONTEXT_OVERFLOW:
            # A prompt past what the GPU holds ends here: a local model has no
            # provider to word the refusal, and the recovery is the same.
            raise RuntimeError("CUDA out of memory: tried to allocate 40 GiB")
        length = len(self._tokenizer.encode(prompt))
        if scenario is ModelScenario.CUT_OFF:
            config = keywords.get("generation_config")
            budget = (
                keywords["max_new_tokens"] if config is None else config.max_new_tokens
            )
            _observe(keywords["stopping_criteria"], length, budget, 7)
            return [{"generated_text": "cut"}]
        _observe(keywords["stopping_criteria"], length, 2, _END_ID)
        return [{"generated_text": _reply_text(prompt)}]


def _make(scenario: ModelScenario, do_sample: bool = True) -> HuggingFaceAdapter:
    tokenizer = _Tokenizer()
    model = _Model(scenario)
    with (
        patch(f"{_MODULE}.AutoTokenizer") as tokenizer_class,
        patch(f"{_MODULE}.AutoModelForCausalLM") as model_class,
        patch(f"{_MODULE}.pipeline", return_value=_Pipeline(model, tokenizer)),
    ):
        tokenizer_class.from_pretrained.return_value = tokenizer
        model_class.from_pretrained.return_value = model
        return HuggingFaceAdapter(
            "fake/conformance",
            auth_token=_TOKEN,
            do_sample=do_sample,
            verbose=False,
        )


def _report(do_sample: bool) -> Any:
    case = ModelAdapterCase(
        make=lambda scenario: _make(scenario, do_sample),
        credential=_TOKEN,
        expected_control_texts=_CONTROL_TEXTS,
        cannot_happen=frozenset(
            {
                # The token is read when the model loads, and a call sends it nowhere.
                ModelScenario.AUTH_FAILURE,
                # A model in this process bills nothing, for a whole reply or a stream.
                ModelScenario.BILLED_REFUSAL,
                ModelScenario.BILLED_STREAM_FAILURE,
            }
        ),
    )
    return asyncio.run(asyncio.wait_for(check_conformance(case), 120))


@pytest.mark.parametrize("do_sample", [True, False], ids=["sampling", "greedy"])
def test_huggingface_adapter_conforms(do_sample: bool) -> None:
    report = _report(do_sample)
    assert report.ok, report.render()
    assert report.subject == "HuggingFaceAdapter", report.render()
    (cancelled,) = [f for f in report.findings if f.check == "cancelled_generate_stops"]
    assert "the next call answered" in cancelled.detail, report.render()
