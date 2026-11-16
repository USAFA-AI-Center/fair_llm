# <REVIEWED_APPROVED>
# fairlib/conformance/_entry.py
"""The one entry to conformance: a case goes in, a report comes out."""

from __future__ import annotations

from typing import Dict

from fairlib.conformance._report import ConformanceReport
from fairlib.conformance._runner import ConformanceCase, Suite, run_suite
from fairlib.conformance.agents import SUITE as _AGENTS
from fairlib.conformance.agents import AgentCase
from fairlib.conformance.authorizers import SUITE as _AUTHORIZERS
from fairlib.conformance.authorizers import AuthorizerCase
from fairlib.conformance.callables import ACTION_VERIFIER_SUITE as _ACTION_VERIFIERS
from fairlib.conformance.callables import AGENT_BUILDER_SUITE as _AGENT_BUILDERS
from fairlib.conformance.callables import CHECKER_SUITE as _CHECKERS
from fairlib.conformance.callables import CHUNKER_SUITE as _CHUNKERS
from fairlib.conformance.callables import (
    GROUNDED_CONTEXT_BUILDER_SUITE as _GROUNDED_CONTEXT_BUILDERS,
)
from fairlib.conformance.callables import INPUT_SCREEN_SUITE as _INPUT_SCREENS
from fairlib.conformance.callables import PERCEPTION_SUITE as _PERCEPTIONS
from fairlib.conformance.callables import POST_TOOL_HOOK_SUITE as _POST_TOOL_HOOKS
from fairlib.conformance.callables import PRE_MODEL_HOOK_SUITE as _PRE_MODEL_HOOKS
from fairlib.conformance.callables import PRICING_SUITE as _PRICINGS
from fairlib.conformance.callables import SOURCE_LOOKUP_SUITE as _SOURCE_LOOKUPS
from fairlib.conformance.callables import TEXT_EXTRACTOR_SUITE as _TEXT_EXTRACTORS
from fairlib.conformance.callables import VALIDATOR_SUITE as _VALIDATORS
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
from fairlib.conformance.communicators import SUITE as _COMMUNICATORS
from fairlib.conformance.communicators import CommunicatorCase
from fairlib.conformance.compactors import SUITE as _COMPACTORS
from fairlib.conformance.compactors import CompactorCase
from fairlib.conformance.context_providers import SUITE as _CONTEXT_PROVIDERS
from fairlib.conformance.context_providers import ContextProviderCase
from fairlib.conformance.cost_ledgers import SUITE as _COST_LEDGERS
from fairlib.conformance.cost_ledgers import CostLedgerCase
from fairlib.conformance.durable_executors import SUITE as _DURABLE_EXECUTORS
from fairlib.conformance.durable_executors import DurableExecutorCase
from fairlib.conformance.embedders import SUITE as _EMBEDDERS
from fairlib.conformance.embedders import EmbedderCase
from fairlib.conformance.input_channels import SUITE as _INPUT_CHANNELS
from fairlib.conformance.input_channels import InputChannelCase
from fairlib.conformance.job_stores import SUITE as _JOB_STORES
from fairlib.conformance.job_stores import JobStoreCase
from fairlib.conformance.long_term_memories import SUITE as _LONG_TERM_MEMORIES
from fairlib.conformance.long_term_memories import LongTermMemoryCase
from fairlib.conformance.model_adapters import SUITE as _MODEL_ADAPTERS
from fairlib.conformance.model_adapters import ModelAdapterCase
from fairlib.conformance.planners import SUITE as _PLANNERS
from fairlib.conformance.planners import PlannerCase
from fairlib.conformance.retrievers import RETRIEVER_SUITE as _RETRIEVERS
from fairlib.conformance.retrievers import SCORER_SUITE as _SCORERS
from fairlib.conformance.retrievers import CrossEncoderScorerCase, RetrieverCase
from fairlib.conformance.session_stores import SUITE as _SESSION_STORES
from fairlib.conformance.session_stores import SessionStoreCase
from fairlib.conformance.stream_filters import SUITE as _STREAM_FILTERS
from fairlib.conformance.stream_filters import StreamFilterCase
from fairlib.conformance.tool_sources import SUITE as _TOOL_SOURCES
from fairlib.conformance.tool_sources import ToolSourceCase
from fairlib.conformance.tools import SUITE as _TOOLS
from fairlib.conformance.tools import ToolCase
from fairlib.conformance.vector_stores import SUITE as _VECTOR_STORES
from fairlib.conformance.vector_stores import VectorStoreCase
from fairlib.conformance.workspaces import SUITE as _WORKSPACES
from fairlib.conformance.workspaces import WorkspaceCase
from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import type_name

_SUITES: Dict[type, Suite] = {
    ActionVerifierCase: _ACTION_VERIFIERS,
    AgentBuilderCase: _AGENT_BUILDERS,
    AgentCase: _AGENTS,
    AuthorizerCase: _AUTHORIZERS,
    CheckerCase: _CHECKERS,
    ChunkerCase: _CHUNKERS,
    CommunicatorCase: _COMMUNICATORS,
    CompactorCase: _COMPACTORS,
    ContextProviderCase: _CONTEXT_PROVIDERS,
    CostLedgerCase: _COST_LEDGERS,
    CrossEncoderScorerCase: _SCORERS,
    DurableExecutorCase: _DURABLE_EXECUTORS,
    EmbedderCase: _EMBEDDERS,
    GroundedContextBuilderCase: _GROUNDED_CONTEXT_BUILDERS,
    InputChannelCase: _INPUT_CHANNELS,
    InputScreenCase: _INPUT_SCREENS,
    JobStoreCase: _JOB_STORES,
    LongTermMemoryCase: _LONG_TERM_MEMORIES,
    ModelAdapterCase: _MODEL_ADAPTERS,
    PerceptionCase: _PERCEPTIONS,
    PostToolHookCase: _POST_TOOL_HOOKS,
    PreModelHookCase: _PRE_MODEL_HOOKS,
    PlannerCase: _PLANNERS,
    PricingCase: _PRICINGS,
    RetrieverCase: _RETRIEVERS,
    SessionStoreCase: _SESSION_STORES,
    SourceLookupCase: _SOURCE_LOOKUPS,
    StreamFilterCase: _STREAM_FILTERS,
    TextExtractorCase: _TEXT_EXTRACTORS,
    ToolCase: _TOOLS,
    ToolSourceCase: _TOOL_SOURCES,
    ValidatorCase: _VALIDATORS,
    VectorStoreCase: _VECTOR_STORES,
    WorkspaceCase: _WORKSPACES,
}


async def check_conformance(case: ConformanceCase) -> ConformanceReport:
    """Run the suite the case's type names and return its report.

    A check never raises: its verdict is a finding, and only the caller's
    own interrupts (KeyboardInterrupt, SystemExit, a cancellation of this
    task) propagate. A sync caller writes asyncio.run(check_conformance(case)).

    Raises:
        ConfigurationError: when no suite answers the case's type.
    """
    for kind in type(case).__mro__:
        suite = _SUITES.get(kind)
        if suite is not None:
            return await run_suite(suite, case)
    known = ", ".join(sorted(kind.__name__ for kind in _SUITES))
    raise ConfigurationError(
        f"check_conformance has no suite for a {type_name(case)}; "
        f"the case types it runs are {known}."
    )


__all__ = ["check_conformance"]
