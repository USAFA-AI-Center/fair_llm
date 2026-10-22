# <NOT_REVIEWED>
"""Conformance suites shipped with fairlib.

A conformance suite is a fixed set of named checks written against a
fairlib contract, run over a concrete implementation, and reported as data.
The tool suite in fairlib.conformance.tools proves that a tool honors the
AbstractTool contract; the chat-model suite in
fairlib.conformance.chat_models proves that an adapter honors the
AbstractChatModel contract; the vector-store suite in
fairlib.conformance.vector_stores proves that a store answers the
metadata_filter vocabulary of AbstractVectorStore; the security-manager
suite in fairlib.conformance.security_managers proves that a manager honors
the AbstractSecurityManager contract. fairlib runs each over
everything it ships, and an author runs one over their own implementation
by declaring a case.
"""

from fairlib.conformance._bounded import CallDeadlineError
from fairlib.conformance.chat_models import (
    CHAT_MODEL_CHECKS,
    ChatModelConformanceCase,
    ConcurrencyGate,
    acheck_chat_model_conformance,
    check_chat_model_conformance,
    default_sample_messages,
)
from fairlib.conformance.security_managers import (
    SECURITY_MANAGER_CHECKS,
    SecurityManagerConformanceCase,
    check_security_manager_conformance,
)
from fairlib.conformance.tools import (
    TOOL_CHECKS,
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
    ResetHookError,
    ToolConformanceCase,
    acheck_tool_conformance,
    check_tool_conformance,
)
from fairlib.conformance.vector_stores import (
    VECTOR_STORE_CHECKS,
    VectorStoreConformanceCase,
    check_vector_store_conformance,
)

__all__ = [
    "CHAT_MODEL_CHECKS",
    "SECURITY_MANAGER_CHECKS",
    "TOOL_CHECKS",
    "VECTOR_STORE_CHECKS",
    "CallDeadlineError",
    "ChatModelConformanceCase",
    "CheckStatus",
    "ConcurrencyGate",
    "ConformanceFinding",
    "ConformanceReport",
    "ResetHookError",
    "SecurityManagerConformanceCase",
    "ToolConformanceCase",
    "VectorStoreConformanceCase",
    "acheck_chat_model_conformance",
    "acheck_tool_conformance",
    "check_chat_model_conformance",
    "check_security_manager_conformance",
    "check_tool_conformance",
    "check_vector_store_conformance",
    "default_sample_messages",
]
