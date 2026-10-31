# <NOT_REVIEWED>
# test_huggingface_conformance.py

"""The HuggingFaceAdapter through the shared chat-model conformance suite.

All heavy dependencies are mocked at the transformers boundary, the same
way the adapter's own unit tests construct it. The case runs on the v4
astream path (the checked generation runs off the loop and yields one
complete Message), the adapter's documented behavior when no async streamer
exists; the v5 async streamer path stays covered by the adapter's own test
file.
"""

import asyncio
import contextlib
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("transformers", reason="transformers not installed")

from fairlib.conformance import (
    ChatModelConformanceCase,
    CheckStatus,
    acheck_chat_model_conformance,
)
from fairlib.core.message import (
    MediaBlock,
    Message,
    TextBlock,
)
from fairlib.modules.mal.huggingface_adapter import GRAMMAR_INSTALLED

_MODULE = "fairlib.modules.mal.huggingface_adapter"
_REPLY = "Hello from the model"


class _RecordingCompiler:
    """A real grammar compiler over a minimal real vocabulary, recording each schema.

    The tokenizer double has no vocabulary the grammar backend can read, so
    the case gives the adapter a compiler over printable ASCII; the schema
    text it compiles is the request's evidence that the schema was carried.
    """

    def __init__(self) -> None:
        import xgrammar

        vocab = [chr(code) for code in range(32, 127)] + ["<eos>"]
        info = xgrammar.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
        self._compiler = xgrammar.GrammarCompiler(info)
        self.last = None

    def compile_json_schema(self, text, **kwargs):
        self.last = text
        return self._compiler.compile_json_schema(text, **kwargs)


@pytest.mark.parametrize("do_sample", [True, False], ids=["sampling", "greedy"])
def test_huggingface_adapter_conforms(do_sample):
    with contextlib.ExitStack() as stack:
        mock_tok_cls = stack.enter_context(patch(f"{_MODULE}.AutoTokenizer"))
        stack.enter_context(patch(f"{_MODULE}.AutoModelForCausalLM"))
        mock_pipeline = stack.enter_context(patch(f"{_MODULE}.pipeline"))
        mock_torch = stack.enter_context(patch(f"{_MODULE}.torch"))
        stack.enter_context(patch(f"{_MODULE}.TORCH_INSTALLED", True))
        stack.enter_context(patch(f"{_MODULE}.TRANSFORMERS_INSTALLED", True))
        stack.enter_context(patch(f"{_MODULE}.BitsAndBytesConfig"))
        stack.enter_context(patch(f"{_MODULE}.TRANSFORMERS_V5", False))
        mock_streamer_cls = stack.enter_context(
            patch(f"{_MODULE}.TextIteratorStreamer")
        )
        mock_thread_cls = stack.enter_context(patch(f"{_MODULE}.Thread"))

        mock_torch.float16 = "float16"
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<formatted_prompt>"
        # The tokenizer's own vocabulary, as a Qwen-style tokenizer states it.
        tokenizer.all_special_tokens = ["<|im_start|>", "<|im_end|>"]
        tokenizer.added_tokens_decoder = {}
        tokenizer.chat_template = "{{ '<|im_start|>' }}{{ content }}{{ '<|im_end|>' }}"
        tokenizer.encode.side_effect = lambda text, **kwargs: list(text.split())
        mock_inputs = MagicMock()
        mock_inputs.to.return_value = {"input_ids": MagicMock()}
        tokenizer.return_value = mock_inputs
        mock_tok_cls.from_pretrained.return_value = tokenizer

        class _Ids:
            """Generated ids as a stopping criterion reads them: prompt plus two."""

            shape = (1, 5)

            def __getitem__(self, index):
                return [7, 7, 7, 7, 7]

        def _observe(criteria) -> None:
            # A real generate calls every stopping criterion after each step;
            # one call with the final ids is what the adapter's observer reads.
            # Only the length observer runs: a stop-string criterion needs a
            # real tokenizer's vocabulary, which this double does not have.
            for criterion in criteria or ():
                if type(criterion).__name__ == "_GeneratedLength":
                    criterion(input_ids=_Ids())

        held: dict = {"gate": None}

        @contextlib.contextmanager
        def install_gate(gate):
            # Every generation waits in the gate while it is installed.
            held["gate"] = gate
            try:
                yield
            finally:
                held["gate"] = None

        def _reply(kwargs):
            _observe(kwargs.get("stopping_criteria"))
            return [{"generated_text": _REPLY}]

        def _generate(*args, **kwargs):
            gate = held["gate"]
            if gate is None:
                return _reply(kwargs)
            with gate.hold():
                return _reply(kwargs)

        generator = MagicMock()
        generator.side_effect = _generate
        mock_pipeline.return_value = generator

        streamer = MagicMock()
        streamer.__iter__ = MagicMock(return_value=iter([_REPLY[:5], _REPLY[5:], ""]))
        mock_streamer_cls.return_value = streamer
        # Plain truthiness treats a bare MagicMock as alive; pin False so
        # _join_stream_worker does not record a stuck worker after stream().
        mock_thread = MagicMock()
        mock_thread.is_alive.return_value = False

        def _thread(*args, **kwargs):
            _observe(kwargs.get("kwargs", {}).get("stopping_criteria"))
            return mock_thread

        mock_thread_cls.side_effect = _thread

        from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

        # A greedy adapter declares the output budget alone, so the option
        # check sees the sampling names refused typed rather than dropped.
        adapter = HuggingFaceAdapter(verbose=False, do_sample=do_sample)
        compiler = _RecordingCompiler() if GRAMMAR_INSTALLED else None
        if compiler is not None:
            adapter._grammar_compiler = lambda: compiler

        def recorded_request() -> object:
            # The prompt and the generation call are two halves of one
            # request here: the template call carries the messages, the
            # generator call carries the budget and the sampling options.
            call = tokenizer.apply_chat_template.call_args
            prompt = (
                call.args[0] if call and call.args else call.kwargs if call else None
            )
            return {
                "prompt": prompt,
                "generation": generator.call_args,
                "grammar": compiler.last if compiler is not None else None,
            }

        @contextlib.contextmanager
        def failure_mode():
            generator.side_effect = RuntimeError("CUDA out of memory")
            try:
                yield
            finally:
                generator.side_effect = _generate

        def construction_stop_case(stop: str) -> ChatModelConformanceCase:
            # The stop= constructor keyword is the construction stop; the
            # adapter built with it shares the mocked generator, so the same
            # hook records its requests.
            built = HuggingFaceAdapter(verbose=False, do_sample=do_sample, stop=[stop])
            if compiler is not None:
                built._grammar_compiler = lambda: compiler
            return ChatModelConformanceCase(
                model=built, recorded_request=recorded_request
            )

        case = ChatModelConformanceCase(
            model=adapter,
            recorded_request=recorded_request,
            failure_mode=failure_mode,
            vision_sample=Message(
                role="user",
                content=(
                    TextBlock("what is in this image?"),
                    MediaBlock("image/png", b"\xff\xd8\xffconformance-frame"),
                ),
            ),
            timeout_seconds=10,
            construction_stop_case=construction_stop_case,
            expected_control_texts=frozenset({"<|im_start|>", "<|im_end|>"}),
            concurrency_gate=install_gate,
        )
        report = asyncio.run(asyncio.wait_for(acheck_chat_model_conformance(case), 60))
        assert not report.failures, report.render()
        # The case gives no billed_failure_mode hook: a local transport has no
        # billed reply to answer with.
        assert [f.check for f in report.not_observed] == [
            "billed_failure_accounting"
        ], report.render()
        schema = next(
            f for f in report.findings if f.check == "response_schema_handling"
        )
        assert schema.status is CheckStatus.PASSED, report.render()
        assert ("carries response_schema" in schema.detail) is GRAMMAR_INSTALLED
        off_loop = next(
            f for f in report.findings if f.check == "ainvoke_budget_steps_off_loop"
        )
        assert off_loop.status is CheckStatus.PASSED, report.render()
        merge = next(f for f in report.findings if f.check == "construction_stop_merge")
        assert merge.status is CheckStatus.PASSED, report.render()
        inert = next(
            f for f in report.findings if f.check == "control_token_text_inert"
        )
        assert inert.status is CheckStatus.PASSED, report.render()
        concurrent = next(f for f in report.findings if f.check == "concurrent_calls")
        assert concurrent.status is CheckStatus.PASSED, report.render()
        # One generation at a time: the declared floor of 1 is the target.
        assert "1 in flight together" in concurrent.detail, report.render()
