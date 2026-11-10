# <NOT_REVIEWED>
# demos/conformance/demo_chat_model_conformance.py
"""
Prove a local adapter with the model adapter suite, then probe its real model.

Overview:
    The demo loads one local Hugging Face model. The suite needs failures on
    demand, which a live model cannot produce, so it runs on copies of the
    adapter whose generation is the demo's stand-ins: the real tokenizer and
    chat template render every prompt the rows read, and only the replies are
    scripted. The stand-in replaces the model only a HuggingFaceAdapter
    holds, so it is written for this adapter alone. The same suite then runs
    on a twin, a copy whose prepare drop_system_turns replaces, so system
    turns are dropped. Last, probe_live_adapter makes three real calls on the
    model, which is all that runs on it.

Teaches:
    - ModelAdapterCase: make wires an adapter for each ModelScenario, here a
        stand-in for generation under the real tokenizer; cannot_happen states
        what a local model has no such thing as
    - check_conformance: the suite's one entry; it checks an adapter against
        AbstractModelAdapter and returns a report, and it never raises
    - probe_live_adapter: one reply, one stream and one call cut at max_tokens=1
        on the real transport; no part of the suite, and it spends what they cost
    - ConformanceReport and ConformanceFinding: the report is typed data; the
        demo prints its findings and reads report.failures

You will see:
    Three reports, each saying what it ran on. The suite on the stand-ins has no
    failed row: it speaks for the adapter's code around the model and for the
    real template, not for the model's replies. The twin fails system_carried,
    printed again under its report with the row's detail. Each of the probe's
    three rows gives a detail of what it observed on the loaded model's replies.
    A not-observed line is never a pass.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/conformance/demo_chat_model_conformance.py
"""

import asyncio
import copy
import dataclasses
import os
import time
from typing import Any, Callable

from fairlib import (
    AbstractModelAdapter,
    ConformanceReport,
    DegradedResponse,
    HuggingFaceAdapter,
    ModelAdapterCase,
    ModelRequest,
    ModelScenario,
    PreparedRequest,
    check_conformance,
    probe_live_adapter,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# What a stand-in generates: this text, counted as this many tokens.
STAND_IN_REPLY = "A stand-in reply."
STAND_IN_TOKENS = 2


def drop_system_turns(adapter: HuggingFaceAdapter) -> HuggingFaceAdapter:
    """Replace prepare on the given copy so it drops system turns; return that copy.

    The suite reads the payload because this defect raises nothing: the agent's
    role definition simply stops arriving.
    """
    prepare = adapter.prepare

    def without_system_turns(request: ModelRequest, *, stream: bool) -> PreparedRequest:
        kept = tuple(m for m in request.messages if m.role != "system")
        return prepare(dataclasses.replace(request, messages=kept), stream=stream)

    adapter.prepare = without_system_turns
    return adapter


def finish_generation(
    criteria: Any, input_ids: Any, generated: int, last_id: int
) -> None:
    """Run each stopping criterion on the finished ids, as generate does per step.

    The adapter reads a reply's token count and why it ended from these calls.
    """
    ids = input_ids.new_full((1, input_ids.shape[-1] + generated), last_id)
    for criterion in criteria:
        criterion(ids, None)


class StandInModel:
    """Stands in for the model's generate, as one scenario says.

    A whole reply returns its ids for the adapter to decode with the real
    tokenizer; a stream feeds the adapter's real streamer.
    """

    device = "cpu"

    def __init__(self, scenario: ModelScenario, tokenizer: Any) -> None:
        self._scenario = scenario
        self._tokenizer = tokenizer
        self._hung = False

    def generate(
        self,
        input_ids: Any,
        stopping_criteria: Any,
        streamer: Any = None,
        **keywords: Any,
    ) -> Any:
        if streamer is not None:
            streamer.on_finalized_text(STAND_IN_REPLY[:6])
            streamer.on_finalized_text(STAND_IN_REPLY[6:])
            end_id = self._tokenizer.eos_token_id
            finish_generation(stopping_criteria, input_ids, STAND_IN_TOKENS, end_id)
            streamer.end()
            return input_ids
        text = self.whole_reply(input_ids, stopping_criteria, keywords)
        reply = self._tokenizer(text, add_special_tokens=False)["input_ids"]
        return input_ids.new_tensor([input_ids[0].tolist() + reply])

    def whole_reply(self, input_ids: Any, criteria: Any, keywords: Any) -> str:
        """The text of a whole reply, or the failure the scenario raises."""
        if self._scenario is ModelScenario.CONTEXT_OVERFLOW:
            # The exception type a real exhausted GPU raises, so the adapter's
            # classification is exercised against the genuine failure shape.
            import torch

            raise torch.cuda.OutOfMemoryError("CUDA out of memory (stand-in)")
        if self._scenario is ModelScenario.TRANSIENT_FAILURE:
            # What may pass when sent again on a local model: its device is held
            # elsewhere for the moment, which the adapter raises as this same failure.
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.SERVER_ERROR,
                "the device is busy (stand-in)",
                provider="huggingface",
            )
        if self._scenario is ModelScenario.HANGS and not self._hung:
            # The first call hangs until the cancelled call's stop criterion ends
            # it, and a later call answers.
            self._hung = True
            while not any(criterion(None, None) for criterion in criteria):
                time.sleep(0.001)
            return STAND_IN_REPLY
        end_id = self._tokenizer.eos_token_id
        if self._scenario is ModelScenario.CUT_OFF:
            budget = keywords["generation_config"].max_new_tokens
            finish_generation(criteria, input_ids, budget, end_id + 1)
            return "cut"
        finish_generation(criteria, input_ids, STAND_IN_TOKENS, end_id)
        return STAND_IN_REPLY


def stand_in_adapter(
    real: HuggingFaceAdapter, scenario: ModelScenario
) -> HuggingFaceAdapter:
    """A copy of the real adapter that holds its tokenizer and scripts its generation."""
    stand_in = copy.copy(real)
    stand_in.model = StandInModel(scenario, real.tokenizer)
    return stand_in


def build_case(
    make: Callable[[ModelScenario], AbstractModelAdapter],
    control_texts: frozenset[str],
    name: str,
) -> ModelAdapterCase:
    return ModelAdapterCase(
        make=make,
        name=name,
        expected_control_texts=control_texts,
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


def print_report(report: ConformanceReport) -> None:
    """Print a report from its typed findings, one line per check."""
    print(
        f"{report.subject}: {len(report.findings)} checks, "
        f"{len(report.failures)} failed, {len(report.not_observed)} not observed"
    )
    for finding in report.findings:
        print(f"  {finding.render()}")
    print()


async def main() -> None:
    print("=" * 70)
    print("FAIR-LLM: Model Adapter Conformance Demo")
    print("=" * 70)
    print(f"\nLoading {MODEL_NAME}...")
    real = HuggingFaceAdapter(MODEL_NAME, do_sample=False)
    control_texts = frozenset(real.tokenizer.all_special_tokens)

    print("\n--- The suite: the real tokenizer and template, stand-in generation ---")
    case = build_case(
        lambda scenario: stand_in_adapter(real, scenario),
        control_texts,
        name=f"{MODEL_NAME} (stand-in generation)",
    )
    print_report(await check_conformance(case))

    print("--- The same suite on a twin that drops system turns ---")
    case = build_case(
        lambda scenario: drop_system_turns(stand_in_adapter(real, scenario)),
        control_texts,
        name=f"{MODEL_NAME} (system-dropping twin, stand-in generation)",
    )
    report = await check_conformance(case)
    print_report(report)
    for finding in report.failures:
        print(f"The twin fails {finding.check}: {finding.detail}\n")

    print("--- The probe: three real calls on the loaded model ---")
    print_report(await probe_live_adapter(real))


if __name__ == "__main__":
    asyncio.run(main())
