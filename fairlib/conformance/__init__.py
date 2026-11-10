# <NOT_REVIEWED>
# fairlib/conformance/__init__.py
"""Conformance suites shipped with fairlib.

A conformance suite is a fixed set of named checks written against a
fairlib contract, run over a concrete implementation, and reported as data.
check_conformance is the one entry: an author declares a case for their
implementation, such as AgentCase, VectorStoreCase or ToolCase, and
awaits the report. fairlib runs each over everything it ships.
"""

from fairlib.conformance._entry import check_conformance
from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
)
from fairlib.conformance._runner import ConformanceCase
from fairlib.conformance.agents import AgentCase
from fairlib.conformance.authorizers import AuthorizerCase
from fairlib.conformance.callables import (
    ActionVerifierCase,
    AgentBuilderCase,
    CheckerCase,
    ChunkerCase,
    GroundedContextBuilderCase,
    InputScreenCase,
    PerceptionCase,
    PostToolHookCase,
    PreModelHookCase,
    PricingCase,
    SourceLookupCase,
    TextExtractorCase,
    ValidatorCase,
)
from fairlib.conformance.communicators import CommunicatorCase
from fairlib.conformance.compactors import CompactorCase
from fairlib.conformance.context_providers import ContextProviderCase
from fairlib.conformance.cost_ledgers import CostLedgerCase
from fairlib.conformance.durable_executors import DurableExecutorCase
from fairlib.conformance.embedders import EmbedderCase
from fairlib.conformance.input_channels import InputChannelCase
from fairlib.conformance.job_stores import JobStoreCase
from fairlib.conformance.long_term_memories import LongTermMemoryCase
from fairlib.conformance.model_adapters import (
    ConcurrencyGate,
    ModelAdapterCase,
    ModelScenario,
    probe_live_adapter,
)
from fairlib.conformance.planners import PlannerCase
from fairlib.conformance.retrievers import CrossEncoderScorerCase, RetrieverCase
from fairlib.conformance.session_stores import SessionStoreCase
from fairlib.conformance.stream_filters import StreamFilterCase
from fairlib.conformance.tool_sources import ToolSourceCase
from fairlib.conformance.tools import ToolCase
from fairlib.conformance.vector_stores import VectorStoreCase
from fairlib.conformance.workspaces import WorkspaceCase

__all__ = [
    "ActionVerifierCase",
    "AgentBuilderCase",
    "AgentCase",
    "AuthorizerCase",
    "CheckerCase",
    "CheckStatus",
    "ChunkerCase",
    "CommunicatorCase",
    "CompactorCase",
    "ConcurrencyGate",
    "ConformanceCase",
    "ConformanceFinding",
    "ConformanceReport",
    "ContextProviderCase",
    "CostLedgerCase",
    "CrossEncoderScorerCase",
    "DurableExecutorCase",
    "EmbedderCase",
    "GroundedContextBuilderCase",
    "InputChannelCase",
    "InputScreenCase",
    "PerceptionCase",
    "PostToolHookCase",
    "PreModelHookCase",
    "JobStoreCase",
    "LongTermMemoryCase",
    "ModelAdapterCase",
    "ModelScenario",
    "PlannerCase",
    "PricingCase",
    "RetrieverCase",
    "SessionStoreCase",
    "SourceLookupCase",
    "StreamFilterCase",
    "TextExtractorCase",
    "ToolCase",
    "ToolSourceCase",
    "ValidatorCase",
    "VectorStoreCase",
    "WorkspaceCase",
    "check_conformance",
    "probe_live_adapter",
]
