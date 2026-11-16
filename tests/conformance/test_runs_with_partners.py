# tests/conformance/test_runs_with_partners.py
"""Every conformance suite ends with its subject inside a real SimpleAgent run.

Each case holds a minimal partner. The last row of its suite runs alone here:
it passes, and it fails once SimpleAgent.arun refuses to run, which proves the
row runs the agent rather than reading the subject on its own.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace
from typing import Any, Optional, Sequence, Tuple

import pytest

from fairlib.conformance import (
    ActionVerifierCase,
    AgentBuilderCase,
    AgentCase,
    AuthorizerCase,
    CheckerCase,
    ChunkerCase,
    CommunicatorCase,
    CompactorCase,
    ContextProviderCase,
    CostLedgerCase,
    CrossEncoderScorerCase,
    DurableExecutorCase,
    EmbedderCase,
    GroundedContextBuilderCase,
    InputChannelCase,
    InputScreenCase,
    JobStoreCase,
    LongTermMemoryCase,
    ModelAdapterCase,
    PerceptionCase,
    PlannerCase,
    PostToolHookCase,
    PreModelHookCase,
    PricingCase,
    RetrieverCase,
    SessionStoreCase,
    SourceLookupCase,
    StreamFilterCase,
    TextExtractorCase,
    ToolCase,
    ToolSourceCase,
    ValidatorCase,
    VectorStoreCase,
    WorkspaceCase,
)
from fairlib.conformance._entry import _SUITES
from fairlib.conformance._report import CheckStatus, ConformanceFinding
from fairlib.conformance._runner import ConformanceCase, run_suite
from fairlib.conformance.partners import (
    MinimalAgent,
    MinimalAuthorizer,
    MinimalCommunicator,
    MinimalCompactor,
    MinimalContextProvider,
    MinimalCostLedger,
    MinimalDurableExecutor,
    MinimalEmbedder,
    MinimalInputChannel,
    MinimalJobStore,
    MinimalLongTermMemory,
    MinimalNativePlanner,
    MinimalPlanner,
    MinimalRetriever,
    MinimalScorer,
    MinimalSessionStore,
    MinimalStreamFilter,
    MinimalTool,
    MinimalToolSource,
    MinimalVectorStore,
    MinimalWorkspace,
    ScriptedAdapter,
    minimal_action_verifier,
    minimal_agent_builder,
    minimal_checker,
    minimal_chunker,
    minimal_grounded_context_builder,
    minimal_input_screen,
    minimal_perception,
    minimal_post_tool_hook,
    minimal_pre_model_hook,
    minimal_pricing,
    minimal_source_lookup,
    minimal_text_extractor,
    minimal_validator,
)
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.message import Message
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import TranscriptView
from fairlib.core.session_records import Compaction, LogRecord
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.agent.simple_agent import SimpleAgent

_CASES = [
    AgentCase(
        make=lambda: MinimalAgent(pause_on="Ask first."),
        goal="Say hello.",
        pause_goal="Ask first.",
    ),
    PlannerCase(make=MinimalPlanner),
    PlannerCase(make=MinimalNativePlanner),
    StreamFilterCase(make=MinimalStreamFilter, reply="ANSWER\nHello.", answer="Hello."),
    ModelAdapterCase(make=ScriptedAdapter),
    CompactorCase(make=MinimalCompactor),
    ContextProviderCase(make=MinimalContextProvider),
    DurableExecutorCase(make=MinimalDurableExecutor),
    SessionStoreCase(make=MinimalSessionStore),
    ToolCase(make=MinimalTool, example_input={"input": "hi"}, expected_fragment="hi"),
    ToolSourceCase(make=lambda: MinimalToolSource((MinimalTool(),))),
    AuthorizerCase(make=MinimalAuthorizer),
    InputChannelCase(make=MinimalInputChannel),
    WorkspaceCase(make=MinimalWorkspace),
    ActionVerifierCase(make=lambda: minimal_action_verifier),
    ValidatorCase(make=lambda: minimal_validator),
    InputScreenCase(make=lambda: minimal_input_screen),
    PerceptionCase(make=lambda: minimal_perception),
    PreModelHookCase(make=lambda: minimal_pre_model_hook),
    PostToolHookCase(make=lambda: minimal_post_tool_hook),
    CheckerCase(make=lambda: minimal_checker),
    AgentBuilderCase(make=lambda: minimal_agent_builder),
    SourceLookupCase(make=lambda: minimal_source_lookup, found="minimal://found"),
    GroundedContextBuilderCase(make=lambda: minimal_grounded_context_builder),
    ChunkerCase(make=lambda: minimal_chunker),
    TextExtractorCase(make=lambda: minimal_text_extractor, sample=b"t", suffix=".txt"),
    PricingCase(make=lambda: minimal_pricing),
    CostLedgerCase(make=MinimalCostLedger),
    JobStoreCase(make=MinimalJobStore),
    CommunicatorCase(make=MinimalCommunicator),
    LongTermMemoryCase(make=MinimalLongTermMemory),
    VectorStoreCase(make=MinimalVectorStore),
    EmbedderCase(make=MinimalEmbedder),
    RetrieverCase(make=MinimalRetriever),
    CrossEncoderScorerCase(make=MinimalScorer),
]


class _FailsOnALongView(MinimalCompactor):
    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        if len(view.groups) > 2:
            raise ConfigurationError("The planted compactor fails.")
        return await super().compact(view)


class _LosesTheAnswer(MinimalSessionStore):
    async def read(self, session_id: str, *, start: int = 0) -> Tuple[LogRecord, ...]:
        return (await super().read(session_id, start=start))[:-1]


class _FailsInARun(MinimalTool):
    async def acall(self, tool_input: Any, context: ToolCallContext) -> ToolOutput:
        raise ToolInvocationError("The planted tool fails.", tool_name=self.name)


class _RecallMisses(MinimalLongTermMemory):
    async def recall(self, query: str, top_k: int = 5) -> Sequence[Message]:
        return []


# One subject per seam family that keeps every other row but breaks in a run.
_PLANTS = [
    CompactorCase(make=_FailsOnALongView),
    SessionStoreCase(make=_LosesTheAnswer),
    ToolCase(make=_FailsInARun, example_input={"input": "hi"}),
    LongTermMemoryCase(make=_RecallMisses),
]


def _name(case: ConformanceCase) -> str:
    return type(case).__name__


def _last_row(case: ConformanceCase) -> ConformanceFinding:
    suite = _SUITES[type(case)]
    assert suite.checks[-1].name == "runs_with_partners", suite.interface
    report = asyncio.run(run_suite(replace(suite, checks=suite.checks[-1:]), case))
    (finding,) = report.findings
    return finding


@pytest.mark.parametrize("case", _CASES, ids=_name)
def test_the_last_row_runs_the_subject_with_minimal_partners(
    case: ConformanceCase,
) -> None:
    finding = _last_row(case)
    assert finding.status is CheckStatus.PASSED, finding.render()


@pytest.mark.parametrize("case", _CASES, ids=_name)
def test_every_row_of_a_suite_says_what_it_observed(case: ConformanceCase) -> None:
    report = asyncio.run(run_suite(_SUITES[type(case)], case))
    assert [f.render() for f in report.findings if not f.detail] == []


def test_every_suite_has_a_case_here() -> None:
    assert {type(case) for case in _CASES} == set(_SUITES)


@pytest.mark.parametrize("case", _PLANTS, ids=_name)
def test_the_last_row_fails_a_subject_that_breaks_in_a_run(
    case: ConformanceCase,
) -> None:
    finding = _last_row(case)
    assert finding.status is CheckStatus.FAILED, finding.render()


@pytest.mark.parametrize("case", _CASES, ids=_name)
def test_the_last_row_fails_when_the_agent_does_not_run(
    case: ConformanceCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuses(self: SimpleAgent, *args: Any, **kwargs: Any) -> str:
        raise ConfigurationError("The planted agent does not run.")

    monkeypatch.setattr(SimpleAgent, "arun", refuses)
    finding = _last_row(case)
    assert finding.status is CheckStatus.FAILED, finding.render()
    assert "The planted agent does not run." in finding.detail


@pytest.mark.parametrize(
    ("models", "status"),
    [((), CheckStatus.NOT_OBSERVED), (("scripted",), CheckStatus.PASSED)],
)
def test_a_tool_case_whose_manager_denies_the_run_model_is_not_observed(
    models: tuple, status: CheckStatus
) -> None:
    bag = CapabilityBag.from_grants(tools=[MinimalTool().name], models=models)
    case = ToolCase(
        make=MinimalTool,
        example_input={"input": "hi"},
        expected_fragment="hi",
        security_manager=SecurityManager(MinimalWorkspace(), capability_bag=bag),
    )
    finding = _last_row(case)
    assert finding.status is status, finding.render()


_PLANTED = "The planted subject fails."


def _raises(member: Any) -> Any:
    async def refuses(*args: Any, **kwargs: Any) -> Any:
        raise ConfigurationError(_PLANTED)

    def refuses_now(*args: Any, **kwargs: Any) -> Any:
        raise ConfigurationError(_PLANTED)

    return refuses if inspect.iscoroutinefunction(member) else refuses_now


def _planted(case: ConformanceCase) -> ConformanceCase:
    """The case whose subject raises from its last row's member, or from each method when none is named."""
    suite = _SUITES[type(case)]
    _, _, member = suite.checks[-1].duty.partition(".")

    async def make(*args: Any) -> Any:
        subject = case.make(*args)
        subject = await subject if inspect.isawaitable(subject) else subject
        if inspect.isfunction(subject):
            return _raises(subject)
        if member:
            held = (member,)
        else:
            assert suite.subject_type is not None
            held = suite.subject_type.__abstractmethods__
        for name in held:
            if inspect.isfunction(getattr(type(subject), name)):
                setattr(subject, name, _raises(getattr(subject, name)))
        return subject

    return replace(case, make=make)


# A raise from an authorizer or a channel is an answer the run settles as a
# denial, so those rows pass it; their witness counts the one call they ask.
_A_RAISE_IS_AN_ANSWER = (AuthorizerCase, InputChannelCase)


@pytest.mark.parametrize(
    "case",
    [case for case in _CASES if not isinstance(case, _A_RAISE_IS_AN_ANSWER)],
    ids=_name,
)
def test_the_last_row_fails_when_its_subject_raises(case: ConformanceCase) -> None:
    finding = _last_row(_planted(case))
    assert finding.status is CheckStatus.FAILED, finding.render()


def test_the_durable_executor_row_fails_when_the_agent_never_calls_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = SimpleAgent.__init__

    def drops(self: SimpleAgent, *args: Any, durable_executor: Any = None, **kw: Any):
        built(self, *args, **kw)

    monkeypatch.setattr(SimpleAgent, "__init__", drops)
    finding = _last_row(DurableExecutorCase(make=MinimalDurableExecutor))
    assert finding.status is CheckStatus.FAILED, finding.render()
