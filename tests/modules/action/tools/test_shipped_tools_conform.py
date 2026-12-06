# tests/modules/action/tools/test_shipped_tools_conform.py
"""Every tool fairlib ships passes the tool conformance suite.

One ToolCase per shipped tool, with fakes for every collaborator
behind a core interface (chat model, retriever, security manager, worker
agent, MCP client) so no network, model, or GPU is needed. A guard test
fails when a new AbstractTool subclass appears in fairlib without a case
here.
"""

import asyncio
import dataclasses
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import MagicMock

import pytest

import fairlib.core.config as config_mod
from fairlib.conformance import CheckStatus, ToolCase, check_conformance
from fairlib.conformance._runner import Delegates, Echo
from fairlib.conformance._with_partners import Calls
from fairlib.conformance.partners import MinimalLongTermMemory, MinimalTool
from fairlib.conformance.workspaces import (
    _BoundedSuiteTool,
    _DumpableProbe,
    _SuiteTool,
)
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.message import Action, Message
from fairlib.core.model_events import ModelRequest
from fairlib.core.sandbox import ToolRouteKind
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_declarations import output_taint_of
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import Document, MediaResult, SideEffect, StringInput, Taint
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
from fairlib.modules.action.tools.builtin_tools.shell_tool import (
    ShellInput,
    ShellTool,
)
from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
    CalculatorInput,
    SimpleCalculatorTool,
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
from fairlib.modules.action.tools.memory_tools import (
    RecallInput,
    RecallTool,
    RememberInput,
    RememberTool,
)
from fairlib.modules.action.tools.rag_tool import RAGQueryInput, RAGQueryTool
from fairlib.modules.action.tools.run_python_tool import RunPythonInput, RunPythonTool
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter
from fairlib.modules.security.local_workspace import LocalWorkspace
from fairlib.modules.security.sandbox_selftest import (
    SelftestTool,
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
# which the tool refuses before its command runs.
_SHELL_MAX_TIMEOUT = 5

# The model of the suite's runs_with_partners run, which a bag must grant.
_RUN_MODEL = "scripted"


def _shell_manager(root: Path) -> SecurityManager:
    """A manager that reaches the isolated level and grants the shell its root."""
    bag = CapabilityBag.from_grants(
        tools=["shell.exec"], path_prefixes=[str(root)], models=[_RUN_MODEL]
    )
    return SecurityManager(LocalWorkspace()).with_capability_bag(bag)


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
                f"The frost limit for pier work is 2 degrees C ({query}).",
                {"source": "manual"},
            )
        ]


class FakeMemory(MinimalLongTermMemory):
    """Recalls one fact naming the query, and fails a recall of explode as a store would."""

    async def recall(self, query: str, top_k: int = 5) -> Sequence[Message]:
        if query == "explode":
            raise ConnectionError("memory unreachable")
        return [Message.user(f"The build server is ci-7 ({query}).")]


class EchoWorker(AbstractAgent):
    """A worker agent double that answers with its input."""

    async def arun(self, user_input, *, resume: bool = False) -> str:
        text = user_input.text if isinstance(user_input, Message) else user_input
        assert isinstance(text, str)
        if "explode" in text:
            return 42  # pyright: ignore[reportReturnType]
        return f"worker says: {text}"


async def _gives_back(text: str) -> str:
    if not text:
        raise ToolInvocationError("There is no text.", tool_name="conformance_calls")
    return text


def _mcp_adapter() -> MCPToolAdapter:
    client = MagicMock()

    async def call_tool(name, arguments):
        if arguments.get("query") == "explode":
            raise ConnectionError("server gone")
        return MediaResult(result="mcp says hello to the conformance suite")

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
    (root / "sub").mkdir(exist_ok=True)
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


def _rag_case(tmp) -> ToolCase:
    # The tool numbers sources per run; the suite starts a run before every
    # call, so identical queries render identically.
    return ToolCase(
        make=lambda: RAGQueryTool(FakeRetriever(), top_k=1),
        example_input=RAGQueryInput(query="frost limit for pier work"),
        expected_fragment="frost limit",
        failing_input=RAGQueryInput(query="explode"),
        parallel_inputs=tuple(RAGQueryInput(query=text) for text in ("a", "b", "c")),
    )


def _grade_essay_case(tmp: Path, *, remote: bool) -> ToolCase:
    return ToolCase(
        make=lambda: GradeEssayFromRubricTool(
            _fake_llm(_GRADE_JSON, remote=remote), _grading_root(tmp)
        ),
        example_input=GradeEssayInput(
            rubric_file="rubric.md",
            essay_file="essay.txt",
            content_feedback_file="content.md",
            style_feedback_file="style.md",
            fact_check_results_file="facts.md",
        ),
        expected_fragment="final_score",
        failing_input=GradeEssayInput(
            rubric_file="rubric.md",
            essay_file="explode.txt",
            content_feedback_file="content.md",
            style_feedback_file="style.md",
            fact_check_results_file="facts.md",
        ),
    )


def _grade_code_case(tmp: Path, *, remote: bool) -> ToolCase:
    return ToolCase(
        make=lambda: GradeCodeFromRubricTool(
            _fake_llm(_GRADE_JSON, remote=remote), _grading_root(tmp)
        ),
        example_input=GradeCodeInput(
            rubric_file="rubric.md",
            code_file="solution.py",
            test_results_file="tests.txt",
            static_analysis_file="static.md",
            logic_review_file="logic.md",
        ),
        expected_fragment="final_score",
        failing_input=GradeCodeInput(
            rubric_file="rubric.md",
            code_file="solution.py",
            test_results_file="tests.txt",
            static_analysis_file="static.md",
            logic_review_file="not_written_yet.md",
        ),
    )


CASES: Dict[str, Callable] = {
    "read_file": lambda tmp: ToolCase(
        make=lambda: ReadFileTool(_file_root(tmp)),
        example_input=ReadFileInput(path="a.txt"),
        expected_fragment="hello world",
        failing_input=ReadFileInput(path="missing.txt"),
        watched_root=tmp / "root",
        parallel_inputs=tuple(
            ReadFileInput(path="a.txt", start_line=line, limit=1) for line in (1, 2, 3)
        ),
    ),
    "grep": lambda tmp: ToolCase(
        make=lambda: GrepTool(_file_root(tmp)),
        example_input=GrepInput(pattern="hello", path="."),
        expected_fragment="a.txt",
        failing_input=GrepInput(pattern="hello", path="../.."),
        watched_root=tmp / "root",
        parallel_inputs=tuple(
            GrepInput(pattern=text, path=".") for text in ("hello", "second", "third")
        ),
    ),
    "glob": lambda tmp: ToolCase(
        make=lambda: GlobTool(_file_root(tmp)),
        example_input=GlobInput(pattern="*.txt"),
        expected_fragment="a.txt",
        failing_input=GlobInput(pattern="**/*.md,**/*.txt"),
        watched_root=tmp / "root",
        parallel_inputs=(GlobInput(pattern="*.txt"), GlobInput(pattern="*")),
    ),
    "list_dir": lambda tmp: ToolCase(
        make=lambda: ListDirTool(_file_root(tmp)),
        example_input=ListDirInput(path="."),
        expected_fragment="a.txt",
        failing_input=ListDirInput(path="../.."),
        watched_root=tmp / "root",
        parallel_inputs=(ListDirInput(path="."), ListDirInput(path="sub")),
    ),
    "write_file": lambda tmp: ToolCase(
        make=lambda: WriteFileTool(_file_root(tmp)),
        example_input=WriteFileInput(path="out.txt", content="x" * 200),
        expected_fragment="out.txt",
        failing_input=WriteFileInput(path="a.txt", content="would overwrite"),
        reset=lambda: (tmp / "root" / "out.txt").unlink(missing_ok=True),
    ),
    "edit_file": lambda tmp: ToolCase(
        make=lambda: EditFileTool(_file_root(tmp)),
        example_input=EditFileInput(
            path="a.txt", old_string="second line", new_string="edited line"
        ),
        expected_fragment="a.txt",
        failing_input=EditFileInput(
            path="a.txt", old_string="absent text", new_string="x"
        ),
        reset=lambda: _restore_file(tmp / "root"),
    ),
    "replace_file": lambda tmp: ToolCase(
        make=lambda: ReplaceFileTool(_file_root(tmp)),
        example_input=ReplaceFileInput(path="a.txt", content="replaced line\n" * 20),
        expected_fragment="a.txt",
        failing_input=ReplaceFileInput(path="missing.txt", content="x"),
        reset=lambda: _restore_file(tmp / "root"),
    ),
    "shell": lambda tmp: ToolCase(
        make=lambda: ShellTool(_file_root(tmp)),
        example_input=ShellInput(
            command="echo conformance suite output line " * 2,
            timeout=_SHELL_MAX_TIMEOUT,
        ),
        expected_fragment="conformance suite",
        failing_input=ShellInput(
            command="echo over the ceiling", timeout=_SHELL_MAX_TIMEOUT + 1
        ),
        security_manager=_shell_manager(_file_root(tmp)),
    ),
    "simple_calculator": lambda tmp: ToolCase(
        make=lambda: SimpleCalculatorTool(),
        example_input=CalculatorInput(expression="20 + 3 * (4 - 1)"),
        expected_fragment="29",
        failing_input=CalculatorInput(expression="2 ** 3"),
        parallel_inputs=tuple(
            CalculatorInput(expression=text) for text in ("1 + 1", "2 + 2", "3 + 3")
        ),
    ),
    "advanced_calculus": lambda tmp: ToolCase(
        make=lambda: AdvancedCalculusTool(),
        example_input=CalculusInput(
            operation="derivative", expression="x**2 + sin(x)", variable="x"
        ),
        expected_fragment="2*x + cos(x)",
        failing_input=CalculusInput(
            operation="derivative", expression="limit(x, x, 0)", variable="x"
        ),
        parallel_inputs=tuple(
            CalculusInput(operation="derivative", expression=text, variable="x")
            for text in ("x**2", "x**3", "x**4")
        ),
    ),
    "sandbox_selftest": lambda tmp: ToolCase(
        make=lambda: SelftestTool(),
        example_input=StringInput(input="echo:conformance suite output"),
        expected_fragment="conformance suite output",
        failing_input=StringInput(input="raise_tool:asked to fail"),
        parallel_inputs=tuple(StringInput(input=f"echo:{t}") for t in ("a", "b", "c")),
    ),
    "input_selftest": lambda tmp: ToolCase(
        make=lambda: _InputSelftestTool(),
        example_input=_InputSelftestTool().input_schema(f="conformance suite output"),
        expected_fragment="conformance suite output",
        failing_input=_InputSelftestTool().input_schema(f="selftest:fail"),
        parallel_inputs=tuple(
            _InputSelftestTool().input_schema(f=text) for text in ("a", "b", "c")
        ),
    ),
    "code_execution": lambda tmp: ToolCase(
        make=lambda: CodeExecutionTool(_code_root(tmp), wall_seconds=60),
        example_input=CodeExecutionInput(test_file="test_solution.py"),
        expected_fragment="passed",
        failing_input=CodeExecutionInput(test_file="test_missing.py"),
        security_manager=SecurityManager(LocalWorkspace()),
    ),
    "run_python": lambda tmp: ToolCase(
        make=lambda: RunPythonTool(_code_root(tmp), wall_seconds=60),
        example_input=RunPythonInput(file="main.py"),
        expected_fragment="conformance suite output 3",
        failing_input=RunPythonInput(file="missing.py"),
        security_manager=SecurityManager(LocalWorkspace()),
    ),
    "grade_essay": lambda tmp: _grade_essay_case(tmp, remote=True),
    "grade_essay_local": lambda tmp: _grade_essay_case(tmp, remote=False),
    "grade_code": lambda tmp: _grade_code_case(tmp, remote=True),
    "grade_code_local": lambda tmp: _grade_code_case(tmp, remote=False),
    "rag_query": _rag_case,
    "remember": lambda tmp: ToolCase(
        make=lambda: RememberTool(MinimalLongTermMemory()),
        example_input=RememberInput(text="The build server is ci-7."),
        expected_fragment="Remembered",
        failing_input=RememberInput(text=""),
    ),
    "recall": lambda tmp: ToolCase(
        make=lambda: RecallTool(FakeMemory()),
        example_input=RecallInput(query="build server"),
        expected_fragment="ci-7",
        failing_input=RecallInput(query="explode"),
        parallel_inputs=tuple(RecallInput(query=text) for text in ("a", "b", "c")),
    ),
    "worker_agent": lambda tmp: ToolCase(
        make=lambda: WorkerAgentTool(
            EchoWorker(), name="helper", description="Delegate a subtask to a helper."
        ),
        expected_fragment="worker says",
    ),
    "minimal_tool": lambda tmp: ToolCase(
        make=MinimalTool,
        example_input={"input": "conformance suite output " * 3},
        expected_fragment="conformance suite output",
        failing_input={"input": ""},
        parallel_inputs=({"input": "a"}, {"input": "b"}, {"input": "c"}),
    ),
    "mcp_adapter": lambda tmp: ToolCase(
        make=lambda: _mcp_adapter(), expected_fragment="mcp says hello"
    ),
    "authorizer_suite_echo": lambda tmp: ToolCase(
        make=Echo,
        example_input={"text": "conformance suite output " * 3},
        expected_fragment="conformance suite output",
        failing_input={"text": ""},
        parallel_inputs=({"text": "a"}, {"text": "b"}, {"text": "c"}),
    ),
    "authorizer_suite_delegate": lambda tmp: ToolCase(
        make=lambda: Delegates(Echo()),
        example_input={"text": "conformance suite output " * 3},
        expected_fragment="conformance suite output",
        failing_input={"text": ""},
        parallel_inputs=({"text": "a"}, {"text": "b"}, {"text": "c"}),
    ),
    "workspace_suite_tool": lambda tmp: ToolCase(
        make=lambda: _SuiteTool(
            lambda workspace: workspace.exec(["true"]), executables=("true",)
        ),
        example_input={"input": ""},
        expected_fragment="called",
        failing_input={"input": "any text"},
        security_manager=SecurityManager(LocalWorkspace()),
    ),
    "workspace_suite_bounded_tool": lambda tmp: ToolCase(
        make=lambda: _BoundedSuiteTool(lambda workspace: workspace.exec(["true"])),
        example_input={"input": ""},
        expected_fragment="called",
        failing_input={"input": "any text"},
        security_manager=SecurityManager(LocalWorkspace()),
    ),
    "workspace_suite_dumpable_probe": lambda tmp: _dumpable_probe_case(tmp),
    "authorizer_suite_write": lambda tmp: ToolCase(
        make=lambda: Echo("conformance_write", SideEffect.MUTATING),
        example_input={"text": "conformance suite output " * 3},
        expected_fragment="conformance suite output",
        failing_input={"text": ""},
    ),
    "conformance_calls": lambda tmp: ToolCase(
        make=lambda: Calls(_gives_back),
        example_input={"text": "conformance suite output " * 3},
        expected_fragment="conformance suite output",
        failing_input={"text": ""},
        parallel_inputs=({"text": "a"}, {"text": "b"}, {"text": "c"}),
    ),
}


def _dumpable_probe_case(tmp: Path) -> ToolCase:
    """The workspace suite's probe, in a directory whose release file is already there.

    So a call returns as soon as the probe has written its report. A directory
    that is missing is the failing input: the probe cannot write its report.
    """
    room = tmp / "probe-room"
    room.mkdir(exist_ok=True)
    (room / "release").touch()
    bag = CapabilityBag(
        tools=frozenset({_DumpableProbe.name}),
        path_prefixes=frozenset({str(tmp)}),
        models=frozenset({_RUN_MODEL}),
    )
    return ToolCase(
        make=_DumpableProbe,
        example_input={"input": str(room)},
        expected_fragment='"flag"',
        failing_input={"input": str(tmp / "missing")},
        security_manager=SecurityManager(LocalWorkspace(), capability_bag=bag),
    )


def _with_sample_from_schema(case: ToolCase, text: str, failing_text: str) -> ToolCase:
    """Fill a dynamically shaped input schema's first required field, under its wire key, with text."""
    from fairlib.core.tool_input_schema import input_json_schema

    tool = case.make()
    assert isinstance(tool, AbstractTool)
    schema = tool.input_schema
    key = input_json_schema(schema)["required"][0]
    return dataclasses.replace(
        case,
        example_input={key: text},
        failing_input={key: failing_text},
    )


# Tools that run in the parent and hand model text to an isolated run
# through the call's workspace, and the workspace suite's probe, which runs in
# an isolated child itself: on a host that cannot confine a child they refuse,
# typed, and their case has nothing to check.
ISOLATED_CHILD_CALLERS = {
    "code_execution",
    "run_python",
    "shell",
    "workspace_suite_dumpable_probe",
}


# What a sample cannot show: its observation is no longer than the truncation
# marker, so there is nothing to cut with it (the remember tool says only that
# it kept the fact, the workspace suite's tools only that they were called).
CANNOT_SHOW = {
    key: {"observation_backstop"}
    for key in (
        "advanced_calculus",
        "glob",
        "input_selftest",
        "mcp_adapter",
        "remember",
        "run_python",
        "simple_calculator",
        "sandbox_selftest",
        "worker_agent",
        "workspace_suite_bounded_tool",
        "workspace_suite_dumpable_probe",
        "workspace_suite_tool",
    )
}


def _prepared_case(key: str, tmp_path: Path, monkeypatch) -> ToolCase:
    """The case for key, with what its tool needs on this host set up."""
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
    return case


@pytest.mark.parametrize("key", sorted(CASES))
def test_shipped_tool_conforms(key, tmp_path, monkeypatch):
    case = _prepared_case(key, tmp_path, monkeypatch)
    report = asyncio.run(asyncio.wait_for(check_conformance(case), 600))
    assert not report.failures, report.render()
    unobserved = {f.check for f in report.not_observed}
    assert unobserved == CANNOT_SHOW.get(key, set()), report.render()
    # A tool whose runs go to a workspace has each one paired with its event;
    # one in the agent's process runs nothing there.
    tool = case.make()
    assert isinstance(tool, AbstractTool)
    registry = ToolRegistry()
    registry.register_tool(tool)
    route = ToolExecutor(registry, case.security_manager).route_for(tool.name)
    row = "each_workspace_run_emits_one_event"
    finding = next(f for f in report.findings if f.check == row)
    if route.kind in (ToolRouteKind.EXEC, ToolRouteKind.CHILD):
        assert finding.status is CheckStatus.PASSED, report.render()
        assert f"on the {route.kind.value} route" in finding.detail, finding.detail
    else:
        assert finding.status is CheckStatus.NOT_APPLICABLE, report.render()


def _shipped_tool_classes():
    """Every concrete AbstractTool subclass in the fairlib package, found on disk.

    modules/security/selftest_probes is a namespace package, so the walk is by file,
    not by pkgutil; a module that fails to import is a failure, not a gap.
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
        f"{type(tool).__module__}.{type(tool).__qualname__}"
        for tool in (CASES[key](tmp_path).make() for key in CASES)
    }
    missing = sorted(_shipped_tool_classes() - covered)
    assert not missing, f"shipped tools without a conformance case: {missing}"


# The taint each shipped tool's class declares for its results. Only a tool
# whose results hold nothing but the model's own text and what it computed
# declares CLEAN; one that shows file, command, page, record or another
# agent's text keeps the default.
_OUTPUT_TAINT = {
    "advanced_calculus": Taint.CLEAN,
    "authorizer_suite_delegate": Taint.UNTRUSTED,
    "authorizer_suite_echo": Taint.UNTRUSTED,
    "authorizer_suite_write": Taint.UNTRUSTED,
    "conformance_calls": Taint.UNTRUSTED,
    "workspace_suite_bounded_tool": Taint.UNTRUSTED,
    "workspace_suite_dumpable_probe": Taint.UNTRUSTED,
    "workspace_suite_tool": Taint.UNTRUSTED,
    "code_execution": Taint.UNTRUSTED,
    "edit_file": Taint.UNTRUSTED,
    "glob": Taint.UNTRUSTED,
    "grade_code": Taint.UNTRUSTED,
    "grade_code_local": Taint.UNTRUSTED,
    "grade_essay": Taint.UNTRUSTED,
    "grade_essay_local": Taint.UNTRUSTED,
    "grep": Taint.UNTRUSTED,
    "input_selftest": Taint.UNTRUSTED,
    "list_dir": Taint.UNTRUSTED,
    "mcp_adapter": Taint.UNTRUSTED,
    "minimal_tool": Taint.UNTRUSTED,
    "rag_query": Taint.UNTRUSTED,
    "recall": Taint.UNTRUSTED,
    "remember": Taint.CLEAN,
    "read_file": Taint.UNTRUSTED,
    "replace_file": Taint.CLEAN,
    "run_python": Taint.UNTRUSTED,
    "simple_calculator": Taint.CLEAN,
    "sandbox_selftest": Taint.UNTRUSTED,
    "shell": Taint.UNTRUSTED,
    "worker_agent": Taint.UNTRUSTED,
    "write_file": Taint.CLEAN,
}


def test_every_shipped_tool_declares_its_output_taint_by_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert set(_OUTPUT_TAINT) == set(CASES)
    declared = {key: output_taint_of(CASES[key](tmp_path).make()) for key in CASES}
    assert declared == _OUTPUT_TAINT


def test_the_clean_file_tools_declare_it_on_their_own_classes():
    """edit_file shares their base and shows file text, so the base keeps the default."""
    for tool in (WriteFileTool, ReplaceFileTool):
        assert tool.__dict__["output_taint"] is Taint.CLEAN
    assert "output_taint" not in EditFileTool.__dict__
    assert inspect.getattr_static(EditFileTool, "output_taint") is Taint.UNTRUSTED


def test_every_shipped_output_schema_is_exported_from_fairlib(tmp_path, monkeypatch):
    """An adopter narrows a shipped tool's output by a name fairlib exports."""
    import fairlib

    monkeypatch.chdir(tmp_path)
    unexported = {}
    for key in sorted(CASES):
        schema = CASES[key](tmp_path).make().output_schema
        name = schema.__name__
        if getattr(fairlib, name, None) is not schema or name not in fairlib.__all__:
            unexported[key] = f"{schema.__module__}.{schema.__qualname__}"
    assert not unexported, f"output schemas fairlib does not export: {unexported}"


@pytest.mark.parametrize("key", sorted(CASES))
def test_the_route_answer_and_the_dispatch_agree(key, tmp_path, monkeypatch):
    """ToolExecutor.route_for names the path the dispatch of the example takes."""
    case = _prepared_case(key, tmp_path, monkeypatch)
    tool = case.make()
    assert isinstance(tool, AbstractTool)
    seen = {"acall": 0, "child": 0, "driver": 0}
    in_process = type(tool).acall
    in_a_child = SecurityManager.arun_tool_bounded
    exec_of = ManagedWorkspace.exec
    entry_of = ManagedWorkspace.run_entry_point

    async def acall(self, tool_input, context):
        seen["acall"] += 1
        return await in_process(self, tool_input, context)

    async def arun_tool_bounded(self, *args, **kwargs):
        seen["child"] += 1
        return await in_a_child(self, *args, **kwargs)

    async def exec(self, *args, **kwargs):
        seen["driver"] += 1
        return await exec_of(self, *args, **kwargs)

    async def run_entry_point(self, *args, **kwargs):
        seen["driver"] += 1
        return await entry_of(self, *args, **kwargs)

    monkeypatch.setattr(type(tool), "acall", acall)
    monkeypatch.setattr(SecurityManager, "arun_tool_bounded", arun_tool_bounded)
    monkeypatch.setattr(ManagedWorkspace, "exec", exec)
    monkeypatch.setattr(ManagedWorkspace, "run_entry_point", run_entry_point)
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry, case.security_manager)
    route = executor.route_for(tool.name)

    async def dispatched():
        async with executor.run():
            if case.reset is not None:
                case.reset()
            (result,) = await executor.aexecute_batch(
                [Action(tool_name=tool.name, tool_input=case.example_input)]
            )
            return result

    result = asyncio.run(asyncio.wait_for(dispatched(), 300))
    shown = f"{route} {seen} {result.error}"
    if route.kind is ToolRouteKind.REFUSED or route.reason:
        assert not result.succeeded, shown
    else:
        assert result.succeeded, shown
    if route.kind is ToolRouteKind.REFUSED:
        assert seen == {"acall": 0, "child": 0, "driver": 0}, shown
    elif route.kind is ToolRouteKind.CHILD:
        assert seen["acall"] == 0 and seen["child"] == 1, shown
    elif route.kind is ToolRouteKind.EXEC:
        assert seen["acall"] == 1 and seen["child"] == 0, shown
        assert seen["driver"] >= 1, shown
    else:
        assert seen == {"acall": 1, "child": 0, "driver": 0}, shown
