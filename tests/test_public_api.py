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
    "WorkerSummaryResult",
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
    "RE_GROUND_MARKER_KEY",
    "SUMMARY_MARKER_KEY",
    "WORKER_SUMMARY_MARKER_KEY",
    "AbstractWorkQueue",
    "JobRecord",
    "JobStatus",
    "FileWorkQueue",
    "CheckpointWorkRunner",
    "PythonRunResult",
    "CodeTestReport",
    "GradeResult",
    "require_reached_level",
    "TaskSpec",
    "AbstractEvaluationComposition",
    "arun_cell",
    "CellResult",
    "TaskResult",
    "write_report",
    "AbstractToolExecutor",
    "MCPPromptArgument",
    "MCPPromptSpec",
    "MCPResourceSpec",
    "ChunkingStrategy",
    "GrantKind",
    "AppSettings",
    "DEFAULT_SHELL_EXECUTABLES",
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


def test_the_marker_keys_are_the_framework_values():
    """The exported marker keys are the ones the framework writes."""
    from fairlib.core.message import RE_GROUND_MARKER_KEY, SUMMARY_MARKER_KEY
    from fairlib.modules.agent.worker_tool import WORKER_SUMMARY_MARKER_KEY

    assert fairlib.RE_GROUND_MARKER_KEY is RE_GROUND_MARKER_KEY
    assert fairlib.SUMMARY_MARKER_KEY is SUMMARY_MARKER_KEY
    assert fairlib.WORKER_SUMMARY_MARKER_KEY is WORKER_SUMMARY_MARKER_KEY


def test_the_orchestration_group_is_exported_from_the_root():
    """The queue ABC, its record types and the shipped queue and runner."""
    assert issubclass(fairlib.FileWorkQueue, fairlib.AbstractWorkQueue)
    assert fairlib.JobRecord(job_id="j", payload={}).status is fairlib.JobStatus.PENDING
    assert callable(fairlib.CheckpointWorkRunner)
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
    assert (
        fairlib.AbstractEvaluationComposition is interface.AbstractEvaluationComposition
    )
    assert fairlib.arun_cell is runner.arun_cell
    assert fairlib.CellResult is runner.CellResult
    assert fairlib.TaskResult is runner.TaskResult
    assert fairlib.write_report is report.write_report


def test_the_executor_settings_mcp_and_chunking_types_are_exported_from_the_root():
    """Each name at the root is the object its core module defines."""
    from fairlib.core import config_schemas, mcp_specs
    from fairlib.core.interfaces import chunking, executor

    assert fairlib.AbstractToolExecutor is executor.AbstractToolExecutor
    assert issubclass(fairlib.ToolExecutor, fairlib.AbstractToolExecutor)
    assert fairlib.AppSettings is config_schemas.AppSettings
    assert type(fairlib.settings) is fairlib.AppSettings
    assert fairlib.MCPPromptArgument is mcp_specs.MCPPromptArgument
    assert fairlib.MCPPromptSpec is mcp_specs.MCPPromptSpec
    assert fairlib.MCPResourceSpec is mcp_specs.MCPResourceSpec
    assert fairlib.ChunkingStrategy is chunking.ChunkingStrategy


def test_the_public_types_an_adopter_passes_are_defined_in_core():
    """The MCP server's specs and the chunking protocol are core types, not module internals."""
    for name in ("MCPPromptArgument", "MCPPromptSpec", "MCPResourceSpec"):
        assert getattr(fairlib, name).__module__ == "fairlib.core.mcp_specs", name
    assert fairlib.ChunkingStrategy.__module__ == "fairlib.core.interfaces.chunking"
