# <NOT_REVIEWED>
"""
Run the chat-model conformance suite over a real adapter and a broken twin.

Overview:
    The demo loads one local Hugging Face model, records what each call sends
    to it, and prints the suite's report. The suite never reads a transport
    itself; it asks the case for the request each call sent, so the demo's
    hooks on the adapter's tokenizer and generation pipeline are the
    case-owned recording the suite asks for. It then wraps the same model in
    SystemDroppingTwin, which silently drops system turns and does not
    forward the event bus, and prints that report too.

Teaches:
    - check_chat_model_conformance: checks a model against the
        AbstractChatModel contract and returns a report; it never raises
    - ChatModelConformanceCase: the model under test plus the hooks
        (recorded_request, failure_mode) the suite observes it through;
        the case owns them and builds them for its own transport

You will see:
    Two reports. The real adapter passes. The twin's header counts its
    failures, every one real: the system-turn checks (system_message_delivery
    among them) for the dropped turns, the event checks for the bus it does
    not forward, construction because settings cannot build a wrapper, and
    response_schema_handling because it forwards the capabilities that
    declare response_schema but not the schema dialect behind them. A
    skipped line is never a pass: a live model is not deterministic, so
    content comparisons report skipped.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/conformance/demo_chat_model_conformance.py
"""

import contextlib
import os
from typing import Any, AsyncIterator, Iterator, List

from fairlib import (
    AbstractChatModel,
    ChatModelConformanceCase,
    HuggingFaceAdapter,
    Message,
    ModelCapabilities,
    ModelDescription,
    check_chat_model_conformance,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


class SystemDroppingTwin(AbstractChatModel):
    """The same model behind a wrapper that quietly drops system turns.

    One adapter diverging like this is why the suite checks delivery: the
    agent's role definition simply stops arriving, and nothing raises. The
    twin also leaves bind_event_bus at the base behavior, so the bus lands
    on the twin while the wrapped model keeps emitting on its own; the
    suite reports that on every check that counts the events a call
    publishes, model_capability_gating among them, whose denial event never
    reaches the twin's bus.
    """

    def __init__(self, inner: AbstractChatModel) -> None:
        self._inner = inner

    def _filtered(self, messages: List[Message]) -> List[Message]:
        return [m for m in messages if m.role != "system"]

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self._inner.invoke(self._filtered(messages), **kwargs)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return await self._inner.ainvoke(self._filtered(messages), **kwargs)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        return self._inner.stream(self._filtered(messages), **kwargs)

    def astream(self, messages: List[Message], **kwargs: Any) -> AsyncIterator[Message]:
        return self._inner.astream(self._filtered(messages), **kwargs)

    def get_model_capabilities(self) -> ModelCapabilities:
        return self._inner.get_model_capabilities()

    def describe_config(self) -> ModelDescription:
        return self._inner.describe_config()

    def estimate_token_count(self, text: str) -> int:
        return self._inner.estimate_token_count(text)

    def control_token_texts(self) -> frozenset[str]:
        return self._inner.control_token_texts()


def build_case(
    model: AbstractChatModel, adapter: HuggingFaceAdapter, label: str
) -> ChatModelConformanceCase:
    """A full case over a live model: every hook set, determinism declared off.

    The suite asks the case for the transport-level request of the latest
    call, however the case's transport records it, and for a context under
    which that transport fails. These hooks are that case-owned recording
    and failure, built for a local Hugging Face transport by wrapping the
    adapter's tokenizer and generation pipeline; a case over another
    transport records at its own wire.

    On this adapter one request has two halves: the chat template call
    carries the messages, and the generation pipeline call carries the
    output budget, the sampling options and the grammar a response_schema
    compiles to. The recorded-request hook returns both, so the suite sees
    everything the adapter sends. The failure hook swaps the generation
    pipeline for one that fails the way a real out-of-memory does.
    """
    prompts: list = []
    generations: list = []
    templated = adapter.tokenizer.apply_chat_template
    pipeline = adapter.generator

    def recording_template(conversation, *args: Any, **kwargs: Any):
        prompts.append(conversation)
        return templated(conversation, *args, **kwargs)

    def recording_generator(*args: Any, **kwargs: Any):
        # A response_schema reaches generate compiled into a grammar logits
        # processor, and the processor's repr does not show it, so the record
        # also keeps the grammar text each processor holds the reply to.
        grammars = []
        for processor in kwargs.get("logits_processor") or []:
            for compiled in getattr(processor, "compiled_grammars", []):
                grammars.append(str(compiled.grammar))
        generations.append({"options": kwargs, "grammars": grammars})
        return pipeline(*args, **kwargs)

    # The case installs its recording on the transport it was built for;
    # the suite reads only what recorded_request returns.
    adapter.tokenizer.apply_chat_template = recording_template
    adapter.generator = recording_generator

    def recorded_request() -> object:
        if not prompts:
            return None
        return {
            "prompt": prompts[-1],
            "generation": generations[-1] if generations else None,
        }

    def out_of_memory(*args: Any, **kwargs: Any):
        # The exception type a real exhausted GPU raises, so the adapter's
        # classification is exercised against the genuine failure shape.
        import torch

        raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated for the demo)")

    @contextlib.contextmanager
    def failure_mode():
        healthy = adapter.generator
        adapter.generator = out_of_memory
        try:
            yield
        finally:
            adapter.generator = healthy

    return ChatModelConformanceCase(
        model=model,
        recorded_request=recorded_request,
        failure_mode=failure_mode,
        deterministic=False,
        label=label,
    )


def run_suite(case: ChatModelConformanceCase) -> None:
    report = check_chat_model_conformance(case)
    print(report.render())
    if report.skipped:
        print(
            "(skipped means the suite could not observe that property on this "
            "transport; a skipped line is never a pass)"
        )
    print()


def main() -> None:
    print("=" * 70)
    print("FAIR-LLM: Chat-Model Conformance Suite Demo")
    print("=" * 70)
    print(f"\nLoading {MODEL_NAME}...")
    adapter = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 32, "do_sample": False}
    )
    print("\n--- The real adapter ---")
    run_suite(build_case(adapter, adapter, label=f"{MODEL_NAME} (real adapter)"))
    print("--- The same model behind a twin that drops system turns ---")
    run_suite(
        build_case(
            SystemDroppingTwin(adapter),
            adapter,
            label=f"{MODEL_NAME} (system-dropping twin)",
        )
    )


if __name__ == "__main__":
    main()
