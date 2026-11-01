# <NOT_REVIEWED>
"""Conformance suites shipped with fairlib.

A conformance suite is a fixed set of named checks written against a
fairlib contract, run over a concrete implementation, and reported as data.
check_conformance is the one entry: an author declares a case for their
implementation, such as VectorStoreCase or EmbedderCase, and awaits
the report. The tool suite in fairlib.conformance.tools and the chat-model
suite in fairlib.conformance.chat_models keep entries of their own for now.
fairlib runs each over everything it ships.
"""

from fairlib.conformance._entry import check_conformance
from fairlib.conformance._report import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
)
from fairlib.conformance._runner import ConformanceCase
from fairlib.conformance.callables import (
    ActionVerifierCase,
    AgentBuilderCase,
    CheckerCase,
    ChunkerCase,
    GroundedContextBuilderCase,
    SourceLookupCase,
    TextExtractorCase,
    ValidatorCase,
)
from fairlib.conformance.chat_models import (
    ChatModelConformanceCase,
    acheck_chat_model_conformance,
    check_chat_model_conformance,
    default_sample_messages,
)
from fairlib.conformance.communicators import CommunicatorCase
from fairlib.conformance.embedders import EmbedderCase
from fairlib.conformance.model_adapters import (
    ConcurrencyGate,
    ModelAdapterCase,
    ModelScenario,
    probe_live_adapter,
)
from fairlib.conformance.retrievers import CrossEncoderScorerCase, RetrieverCase
from fairlib.conformance.security_managers import SecurityManagerCase
from fairlib.conformance.tool_sources import ToolSourceCase
from fairlib.conformance.tools import (
    ToolConformanceCase,
    acheck_tool_conformance,
    check_tool_conformance,
)
from fairlib.conformance.vector_stores import VectorStoreCase

__all__ = [
    "ActionVerifierCase",
    "AgentBuilderCase",
    "ChatModelConformanceCase",
    "CheckerCase",
    "CheckStatus",
    "ChunkerCase",
    "CommunicatorCase",
    "ConcurrencyGate",
    "ConformanceCase",
    "ConformanceFinding",
    "ConformanceReport",
    "CrossEncoderScorerCase",
    "EmbedderCase",
    "GroundedContextBuilderCase",
    "ModelAdapterCase",
    "ModelScenario",
    "RetrieverCase",
    "SecurityManagerCase",
    "SourceLookupCase",
    "TextExtractorCase",
    "ToolConformanceCase",
    "ToolSourceCase",
    "ValidatorCase",
    "VectorStoreCase",
    "acheck_chat_model_conformance",
    "acheck_tool_conformance",
    "check_chat_model_conformance",
    "check_conformance",
    "check_tool_conformance",
    "default_sample_messages",
    "probe_live_adapter",
]
