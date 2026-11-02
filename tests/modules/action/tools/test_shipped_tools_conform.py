# <NOT_REVIEWED>
"""Every tool fairlib ships passes the tool conformance suite.

One ToolConformanceCase per shipped tool, with fakes for every collaborator
behind a core interface (chat model, retriever, security manager, worker
agent, MCP client) so no network, model, or GPU is needed. A guard test
fails when a new AbstractTool subclass appears in fairlib without a case
here.
"""

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import MagicMock

import pytest

import fairlib.core.config as config_mod
from fairlib.conformance import ToolConformanceCase, check_tool_conformance
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Message
from fairlib.core.model_events import ModelRequest
from fairlib.core.types import Document, StringInput
from fairlib.modules.action.tools.advanced_calculus_tool import (
    AdvancedCalculusTool,
    CalculusInput,
)
from fairlib.modules.action.tools.builtin_tools.edit_file import (
    EditFileInput,
    EditFileTool,
)
from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobInput, GlobTool
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput, GrepTool
from fairlib.modules.action.tools.builtin_tools.list_dir import (
    ListDirInput,
    ListDirTool,
)
from fairlib.modules.action.tools.builtin_tools.read_file import (
    ReadFileInput,
    ReadFileTool,
)
from fairlib.modules.action.tools.builtin_tools.replace_file import (
    ReplaceFileInput,
    ReplaceFileTool,
)
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    CalculatorInput,
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.builtin_tools.shell_tool import (
    ShellInput,
    ShellTool,
)
from fairlib.modules.action.tools.builtin_tools.write_file import (
    WriteFileInput,
    WriteFileTool,
)
from fairlib.modules.action.tools.code_execution_tool import (
    CodeExecutionInput,
    CodeExecutionTool,
)
from fairlib.modules.action.tools.grading_tool import (
    GradeCodeFromRubricTool,
    GradeCodeInput,
    GradeEssayFromRubricTool,
    GradeEssayInput,
)
from fairlib.modules.action.tools.rag_tool import RAGQueryInput, RAGQueryTool
from fairlib.modules.action.tools.run_python_tool import RunPythonInput, RunPythonTool
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from fairlib.modules.security.sandbox_selftest import (
    SelftestTool,
    _ExecSelftestTool,
    _InputSelftestTool,
)
from tests.fake_adapter import FakeAdapter
from tests.modules.conftest import _HOST_SUPPORT

_GRADE_JSON = json.dumps(
    {
        "graded_criteria": [
            {
                "criterion": "clarity",
                "score": 4,
                "max_score": 5,
                "justification": "clear",
            }
        ],
        "overall_feedback": "solid",
        "final_score": 4,
    }
)


# Real collaborators cost time: a model call, an embedding search, a sandbox
# run. The fakes sleep past the loop check's budget so a tool that calls
# them on the event loop is caught, not certified.
_COLLABORATOR_SECONDS = 0.08


class _RemoteAdapter(FakeAdapter):
    """A fake whose transport declares a host, as a remote provider's does."""

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return (("grader.example.com", 443),)


def _fake_llm(reply: str, *, remote: bool = True) -> ChatModel:
    """A model over a fake adapter: one canned reply, no provider, at a model call's cost.

    remote says whether its transport declares a host; a local model declares none.
    """

    async def answer(request: ModelRequest) -> str:
        await asyncio.sleep(_COLLABORATOR_SECONDS)
        # A submission marked EXPLODE gets an unparseable reply every time.
        if any("EXPLODE" in m.text for m in request.messages):
            return "this is not the JSON you asked for"
        return reply

    return ChatModel((_RemoteAdapter if remote else FakeAdapter)(answer))


# The shell's case sets this ceiling and asks for more on its failing input,
# which the tool refuses in its isolated child.
_SHELL_MAX_TIMEOUT = 5


def _shell_manager(root: Path) -> BasicSecurityManager:
    """A manager that reaches the isolated level and grants the shell its root."""
    bag = CapabilityBag.from_grants(tools=["shell.exec"], path_prefixes=[str(root)])
    return BasicSecurityManager().with_capability_bag(bag)


class FakeRetriever(AbstractRetriever):
    """A retriever double returning one fixed document, at a real retriever's cost."""

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        await asyncio.sleep(_COLLABORATOR_SECONDS)
        if query == "explode":
            raise ConnectionError("vector store unreachable")
        return [
            Document(
                "The frost limit for pier work is 2 degrees C.", {"source": "manual"}
            )
        ]


class EchoWorker(AbstractAgent):
    """A worker agent double that answers with its input."""

    async def arun(self, user_input) -> str:
        text = user_input.text if isinstance(user_input, Message) else user_input
        if "explode" in text:
            return 42  # type: ignore[return-value]
        return f"worker says: {text}"


def _mcp_adapter() -> MCPToolAdapter:
    client = MagicMock()

    async def call_tool(name, arguments):
        if arguments.get("query") == "explode":
            raise ConnectionError("server gone")
        return "mcp says hello to the conformance suite"

    client.call_tool = call_tool
    definition = {
        "name": "greet",
        "description": "Greet the caller from a remote MCP server.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Who to greet"}},
            "required": ["query"],
        },
    }
    return MCPToolAdapter(client, definition, name_prefix="mcp_")


_FILE_TEXT = "hello world from the conformance suite\nsecond line to edit\nthird line\n"


def _restore_file(root):
    (root / "a.txt").write_text(_FILE_TEXT)


def _file_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    _restore_file(root)
    return root


def _code_root(tmp_path):
    """A case folder holding a submission, its tests and a script that prints."""
    root = tmp_path / "code"
    root.mkdir(exist_ok=True)
    (root / "solution.py").write_text("def add(a, b):\n    return a + b\n")
    (root / "test_solution.py").write_text(
        "from solution import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
    )
    (root / "main.py").write_text(
        "from solution import add\n\nprint('conformance suite output', add(1, 2))\n"
    )
    return root


def _grading_root(tmp):
    """A case folder holding a rubric, both submissions and their reviews."""
    root = tmp / "grading"
    root.mkdir(exist_ok=True)
    for name, text in {
        "rubric.md": "clarity 5",
        "essay.txt": "An essay.",
        "explode.txt": "EXPLODE",
        "content.md": "fine",
        "style.md": "fine",
        "facts.md": "none",
        "solution.py": "print(1)",
        "tests.txt": "all passed",
        "static.md": "clean",
        "logic.md": "sound",
    }.items():
        (root / name).write_text(text)
    return root


def _rag_case(tmp) -> ToolConformanceCase:
    # The tool numbers sources per run; the suite starts a run before every
    # behavioral call, so identical queries render identically.
    tool = RAGQueryTool(FakeRetriever(), top_k=1)
    return ToolConformanceCase(
        tool,
        RAGQueryInput(query="frost limit for pier work"),
        "frost limit",
        failing_input=RAGQueryInput(query="explode"),
    )


def _grade_essay_case(tmp: Path, *, remote: bool) -> ToolConformanceCase:
    return ToolConformanceCase(
        GradeEssayFromRubricTool(
            _fake_llm(_GRADE_JSON, remote=remote), _grading_root(tmp)
        ),
        GradeEssayInput(
            rubric_file="rubric.md",
            essay_file="essay.txt",
            content_feedback_file="content.md",
            style_feedback_file="style.md",
            fact_check_results_file="facts.md",
        ),
        "final_score",
        failing_input=GradeEssayInput(
            rubric_file="rubric.md",
            essay_file="explode.txt",
            content_feedback_file="content.md",
            style_feedback_file="style.md",
            fact_check_results_file="facts.md",
        ),
    )


def _grade_code_case(tmp: Path, *, remote: bool) -> ToolConformanceCase:
    return ToolConformanceCase(
        GradeCodeFromRubricTool(
            _fake_llm(_GRADE_JSON, remote=remote), _grading_root(tmp)
        ),
        GradeCodeInput(
            rubric_file="rubric.md",
            code_file="solution.py",
            test_results_file="tests.txt",
            static_analysis_file="static.md",
            logic_review_file="logic.md",
        ),
        "final_score",
        failing_input=GradeCodeInput(
            rubric_file="rubric.md",
            code_file="solution.py",
            test_results_file="tests.txt",
            static_analysis_file="static.md",
            logic_review_file="not_written_yet.md",
        ),
    )


CASES: Dict[str, Callable] = {
    "read_file": lambda tmp: ToolConformanceCase(
        ReadFileTool(_file_root(tmp)),
        ReadFileInput(path="a.txt"),
        "hello world",
        failing_input=ReadFileInput(path="missing.txt"),
        watched_root=tmp / "root",
    ),
    "grep": lambda tmp: ToolConformanceCase(
        GrepTool(_file_root(tmp)),
        GrepInput(pattern="hello", path="."),
        "a.txt",
        failing_input=GrepInput(pattern="hello", path="../.."),
        watched_root=tmp / "root",
    ),
    "glob": lambda tmp: ToolConformanceCase(
        GlobTool(_file_root(tmp)),
        GlobInput(pattern="*.txt"),
        "a.txt",
        failing_input=GlobInput(pattern="**/*.md,**/*.txt"),
        watched_root=tmp / "root",
    ),
    "list_dir": lambda tmp: ToolConformanceCase(
        ListDirTool(_file_root(tmp)),
        ListDirInput(path="."),
        "a.txt",
        failing_input=ListDirInput(path="../.."),
        watched_root=tmp / "root",
    ),
    "write_file": lambda tmp: ToolConformanceCase(
        WriteFileTool(_file_root(tmp)),
        WriteFileInput(path="out.txt", content="x" * 200),
        "out.txt",
        failing_input=WriteFileInput(path="a.txt", content="would overwrite"),
        reset=lambda: (tmp / "root" / "out.txt").unlink(missing_ok=True),
    ),
    "edit_file": lambda tmp: ToolConformanceCase(
        EditFileTool(_file_root(tmp)),
        EditFileInput(path="a.txt", old_string="second line", new_string="edited line"),
        "a.txt",
        failing_input=EditFileInput(
            path="a.txt", old_string="absent text", new_string="x"
        ),
        reset=lambda: _restore_file(tmp / "root"),
    ),
    "replace_file": lambda tmp: ToolConformanceCase(
        ReplaceFileTool(_file_root(tmp)),
        ReplaceFileInput(path="a.txt", content="replaced line\n" * 20),
        "a.txt",
        failing_input=ReplaceFileInput(path="missing.txt", content="x"),
        reset=lambda: _restore_file(tmp / "root"),
    ),
    "shell": lambda tmp: ToolConformanceCase(
        ShellTool(_file_root(tmp)),
        ShellInput(
            command="echo conformance suite output line " * 2,
            timeout=_SHELL_MAX_TIMEOUT,
        ),
        "conformance suite",
        failing_input=ShellInput(
            command="echo over the ceiling", timeout=_SHELL_MAX_TIMEOUT + 1
        ),
        security_manager=_shell_manager(_file_root(tmp)),
    ),
    "safe_calculator": lambda tmp: ToolConformanceCase(
        SafeCalculatorTool(),
        CalculatorInput(expression="20 + 3 * (4 - 1)"),
        "29",
        failing_input=CalculatorInput(expression="2 ** 3"),
    ),
    "advanced_calculus": lambda tmp: ToolConformanceCase(
        AdvancedCalculusTool(),
        CalculusInput(operation="derivative", expression="x**2 + sin(x)", variable="x"),
        "2*x + cos(x)",
        failing_input=CalculusInput(
            operation="derivative", expression="limit(x, x, 0)", variable="x"
        ),
    ),
    "sandbox_selftest": lambda tmp: ToolConformanceCase(
        SelftestTool(),
        StringInput(input="echo:conformance suite output"),
        "conformance suite output",
        failing_input=StringInput(input="raise_tool:asked to fail"),
    ),
    "exec_selftest": lambda tmp: ToolConformanceCase(
        _ExecSelftestTool(),
        StringInput(input="echo:conformance suite output"),
        "conformance suite output",
        failing_input=StringInput(input="raise_tool:asked to fail"),
    ),
    "input_selftest": lambda tmp: ToolConformanceCase(
        _InputSelftestTool(),
        _InputSelftestTool().input_schema(f="conformance suite output"),
        "conformance suite output",
        failing_input=_InputSelftestTool().input_schema(f="selftest:fail"),
    ),
    "code_execution": lambda tmp: ToolConformanceCase(
        CodeExecutionTool(_code_root(tmp), wall_seconds=60),
        CodeExecutionInput(test_file="test_solution.py"),
        "passed",
        failing_input=CodeExecutionInput(test_file="test_missing.py"),
        security_manager=BasicSecurityManager(),
    ),
    "run_python": lambda tmp: ToolConformanceCase(
        RunPythonTool(_code_root(tmp), wall_seconds=60),
        RunPythonInput(file="main.py"),
        "conformance suite output 3",
        failing_input=RunPythonInput(file="missing.py"),
        security_manager=BasicSecurityManager(),
    ),
    "grade_essay": lambda tmp: _grade_essay_case(tmp, remote=True),
    "grade_essay_local": lambda tmp: _grade_essay_case(tmp, remote=False),
    "grade_code": lambda tmp: _grade_code_case(tmp, remote=True),
    "grade_code_local": lambda tmp: _grade_code_case(tmp, remote=False),
    "rag_query": _rag_case,
    "worker_agent": lambda tmp: ToolConformanceCase(
        WorkerAgentTool(
            EchoWorker(), name="helper", description="Delegate a subtask to a helper."
        ),
        None,
        "worker says",
    ),
    "mcp_adapter": lambda tmp: ToolConformanceCase(
        _mcp_adapter(), None, "mcp says hello"
    ),
}


def _with_sample_from_schema(
    case: ToolConformanceCase, text: str, failing_text: str
) -> ToolConformanceCase:
    """Fill a dynamically shaped input schema's first required field, under its wire key, with text."""
    from fairlib.core.tool_input_schema import input_json_schema

    schema = case.tool.input_schema
    key = input_json_schema(schema)["required"][0]
    return ToolConformanceCase(
        case.tool,
        schema.model_validate({key: text}),
        case.expected_fragment,
        failing_input=schema.model_validate({key: failing_text}),
        watched_root=case.watched_root,
    )


# Tools whose every dispatch runs in an isolated child.
ISOLATED_CASES = {"shell"}

# Tools that run in the parent and hand model text to an isolated child
# through the manager: on a host that cannot confine a child they refuse,
# typed, and their case has nothing to check.
ISOLATED_CHILD_CALLERS = {"code_execution", "run_python"}


# What a sample cannot show: its observation can be too short to cut with a
# marker.
CANNOT_SHOW = {
    "sandbox_selftest": {"observation_backstop"},
    "exec_selftest": {"observation_backstop"},
}


@pytest.mark.parametrize("key", sorted(CASES))
def test_shipped_tool_conforms(key, tmp_path, monkeypatch):
    if key in ISOLATED_CHILD_CALLERS and not _HOST_SUPPORT.verified:
        pytest.skip("the isolated level is not available: " + _HOST_SUPPORT.reason)
    monkeypatch.chdir(tmp_path)
    case = CASES[key](tmp_path)
    if key in ("worker_agent", "mcp_adapter"):
        case = _with_sample_from_schema(
            case, "hello from the conformance suite", "explode"
        )
    if key == "shell":
        monkeypatch.setattr(
            config_mod.settings.limits.shell, "max_timeout_seconds", _SHELL_MAX_TIMEOUT
        )
    report = check_tool_conformance(case)
    assert not report.failures, report.render()
    # A tool that runs in an isolated child is checked only where the host
    # can confine one; elsewhere its behavioral checks are not observed.
    if key not in (set() if _HOST_SUPPORT.verified else ISOLATED_CASES):
        unobserved = {f.check for f in report.not_observed}
        assert unobserved == CANNOT_SHOW.get(key, set()), report.render()


def _shipped_tool_classes():
    """Every concrete AbstractTool subclass in the fairlib package, found on disk.

    fairlib's subpackages are namespace packages, so the walk is by file, not
    by pkgutil; a module that fails to import is a failure, not a gap.
    """
    import importlib

    import fairlib

    package_root = Path(fairlib.__file__).parent
    failures = []
    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root.parent).with_suffix("")
        if "testing" in relative.parts or relative.name == "__main__":
            continue
        dotted = ".".join(p for p in relative.parts if p != "__init__")
        try:
            importlib.import_module(dotted)
        except Exception as exc:
            failures.append(f"{dotted}: {type(exc).__name__}")
    assert not failures, f"modules that failed to import: {failures}"

    def descend(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from descend(sub)

    # By qualified name, not identity: a test that reloads a shipped module
    # (the worker's inertness test reloads sandbox_selftest) re-executes its
    # class statements, and each copy of a class is a distinct object.
    return {
        f"{cls.__module__}.{cls.__qualname__}"
        for cls in descend(AbstractTool)
        if cls.__module__.startswith("fairlib.") and not inspect.isabstract(cls)
    }


def test_every_shipped_tool_has_a_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    covered = {
        f"{type(case.tool).__module__}.{type(case.tool).__qualname__}"
        for case in (CASES[key](tmp_path) for key in CASES)
    }
    missing = sorted(_shipped_tool_classes() - covered)
    assert not missing, f"shipped tools without a conformance case: {missing}"


def test_every_shipped_output_schema_is_exported_from_fairlib(tmp_path, monkeypatch):
    """An adopter narrows a shipped tool's output by a name fairlib exports."""
    import fairlib

    monkeypatch.chdir(tmp_path)
    unexported = {}
    for key in sorted(CASES):
        schema = CASES[key](tmp_path).tool.output_schema
        name = schema.__name__
        if getattr(fairlib, name, None) is not schema or name not in fairlib.__all__:
            unexported[key] = f"{schema.__module__}.{schema.__qualname__}"
    assert not unexported, f"output schemas fairlib does not export: {unexported}"
