# <NOT_REVIEWED>
# tests/test_public_api.py
"""Guards for the fairlib top-level API surface.

Downstream consumers import public symbols from the fairlib package
root, so symbols promoted to the root are locked here: each must
resolve through the lazy loader and be listed in __all__.
"""

import pytest

import fairlib

PROMOTED_NAMES = [
    "TextResult",
    "MediaResult",
    "WorkerSummaryResult",
    "FailedCall",
    "ToolOutput",
    "StringInput",
    "CapabilityBag",
    "ModelManager",
    "load_agent",
    "save_agent_config",
    "DocumentProcessor",
    "AbstractCommunicator",
    "InMemoryCommunicator",
    "CrossEncoderRerankingRetriever",
    "settings_overlay",
    "AbstractJobStore",
    "WorkQueue",
    "JobConflict",
    "JobRecord",
    "JobStatus",
    "FileJobStore",
    "JobRunner",
    "PythonRunResult",
    "CodeTestReport",
    "GradeResult",
    "require_reached_level",
    "TaskSpec",
    "CheckContext",
    "CheckResult",
    "AgentBuilder",
    "Checker",
    "SourceLookup",
    "GroundedContextBuilder",
    "numbered_sources",
    "escape_grounding_delimiters",
    "Validator",
    "InputScreen",
    "Perception",
    "default_input_screen",
    "Authorizer",
    "InputChannel",
    "AbstractDurableExecutor",
    "InputRequired",
    "Unavailable",
    "CallResume",
    "Allow",
    "Deny",
    "Ask",
    "Decision",
    "AuthorizationRequest",
    "Taint",
    "AuthorizationDeniedError",
    "AuthorizationEvent",
    "ObservationWithheldEvent",
    "ActionVerifierCase",
    "ValidatorCase",
    "InputScreenCase",
    "PerceptionCase",
    "PreModelHookCase",
    "PostToolHookCase",
    "PreModelHook",
    "PostToolHook",
    "LifecycleHooks",
    "HookVeto",
    "ObservationRewrite",
    "CheckerCase",
    "ChunkerCase",
    "TextExtractorCase",
    "AgentBuilderCase",
    "AgentCase",
    "AuthorizerCase",
    "InputChannelCase",
    "DurableExecutorCase",
    "SourceLookupCase",
    "GroundedContextBuilderCase",
    "CommunicatorCase",
    "CostLedgerCase",
    "JobStoreCase",
    "PricingCase",
    "arun_cell",
    "CellResult",
    "TaskResult",
    "write_report",
    "MCPPromptArgument",
    "MCPPromptSpec",
    "MCPResourceSpec",
    "Chunker",
    "TextExtractor",
    "fixed_size_chunks",
    "GrantKind",
    "AppSettings",
    "DEFAULT_SHELL_EXECUTABLES",
    "ModelNeeds",
    "ContextProvider",
    "ContextProviderCase",
    "ContextContributedEvent",
    "ContextProviderError",
    "with_context",
    "AbstractLongTermMemory",
    "LongTermMemoryCase",
    "VectorLongTermMemory",
    "RecallContextProvider",
    "RememberTool",
    "RecallTool",
]


@pytest.mark.parametrize("name", PROMOTED_NAMES)
def test_promoted_name_resolves_from_root(name):
    assert getattr(fairlib, name) is not None


@pytest.mark.parametrize("name", PROMOTED_NAMES)
def test_promoted_name_listed_in_all(name):
    assert name in fairlib.__all__


def test_every_public_name_resolves_from_root():
    # The whole advertised surface, not just the latest promotions: every
    # name in __all__ must resolve through the lazy loader.
    for name in fairlib.__all__:
        assert getattr(fairlib, name) is not None, name


def test_all_has_no_duplicates():
    assert len(fairlib.__all__) == len(set(fairlib.__all__))


def test_the_orchestration_group_is_exported_from_the_root():
    """The job store ABC, the queue over it, its record types and the runner."""
    from fairlib.conformance.partners import MinimalJobStore

    assert issubclass(MinimalJobStore, fairlib.AbstractJobStore)
    assert issubclass(fairlib.FileJobStore, fairlib.AbstractJobStore)
    assert fairlib.WorkQueue(MinimalJobStore())
    assert issubclass(fairlib.JobConflict, fairlib.FairlibError)
    assert fairlib.JobRecord(job_id="j", payload={}).status is fairlib.JobStatus.PENDING
    assert callable(fairlib.JobRunner)
    assert callable(fairlib.settings_overlay)


def test_the_code_and_grading_results_are_exported_from_the_root():
    """A subscriber reads a tool's typed output against the root's own classes."""
    from fairlib.modules.action.tools.code_execution_tool import CodeTestReport
    from fairlib.modules.action.tools.grading_tool import GradeResult
    from fairlib.modules.action.tools.run_python_tool import PythonRunResult

    assert fairlib.PythonRunResult is PythonRunResult
    assert fairlib.CodeTestReport is CodeTestReport
    assert fairlib.GradeResult is GradeResult
    assert fairlib.RunPythonTool.output_schema is fairlib.PythonRunResult
    assert fairlib.CodeExecutionTool.output_schema is fairlib.CodeTestReport
    assert fairlib.GradeCodeFromRubricTool.output_schema is fairlib.GradeResult


def test_the_evaluation_names_are_exported_from_the_root():
    """Each evaluation name at the root is the object its module defines."""
    from fairlib.core.interfaces import evaluation as interface
    from fairlib.core.types import TaskSpec
    from fairlib.evaluation import report, runner

    assert fairlib.TaskSpec is TaskSpec
    assert fairlib.AgentBuilder is interface.AgentBuilder
    assert fairlib.Checker is interface.Checker
    assert fairlib.arun_cell is runner.arun_cell
    assert fairlib.CellResult is runner.CellResult
    assert fairlib.TaskResult is runner.TaskResult
    assert fairlib.write_report is report.write_report


def test_the_executor_settings_mcp_and_chunking_types_are_exported_from_the_root():
    """Each name at the root is the object its core module defines."""
    from fairlib.core import config_schemas, mcp_specs, tool_executor
    from fairlib.core.interfaces import chunking, extraction

    assert fairlib.ToolExecutor is tool_executor.ToolExecutor
    assert fairlib.AppSettings is config_schemas.AppSettings
    assert type(fairlib.settings) is fairlib.AppSettings
    assert fairlib.MCPPromptArgument is mcp_specs.MCPPromptArgument
    assert fairlib.MCPPromptSpec is mcp_specs.MCPPromptSpec
    assert fairlib.MCPResourceSpec is mcp_specs.MCPResourceSpec
    assert fairlib.Chunker is chunking.Chunker
    assert fairlib.TextExtractor is extraction.TextExtractor


def test_the_public_types_an_adopter_passes_are_defined_in_core():
    """The MCP server's specs are core types, not module internals."""
    for name in ("MCPPromptArgument", "MCPPromptSpec", "MCPResourceSpec"):
        assert getattr(fairlib, name).__module__ == "fairlib.core.mcp_specs", name
