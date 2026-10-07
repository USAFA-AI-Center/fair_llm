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
import time
from pathlib import Path
from typing import Callable, Dict, List
from unittest.mock import MagicMock

import pytest

import fairlib.core.config as config_mod
from fairlib.conformance import ToolConformanceCase, check_tool_conformance
from fairlib.core.base_agent import BaseAgent
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.interfaces.tools import AbstractTool, StringInput
from fairlib.core.message import Message
from fairlib.core.types import Document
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
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    CalculatorInput,
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.builtin_tools.shell_tool import (
    ShellInput,
    ShellTool,
)
from fairlib.modules.action.tools.builtin_tools.weather import (
    WeatherInput,
    WeatherTool,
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
from fairlib.modules.action.tools.internet import (
    GitHubSearchInput,
    GitHubSearchTool,
    InternetCapabilitiesInput,
    InternetCapabilitiesTool,
    WebReadInput,
    WebReadTool,
    WebSearchInput,
    WebSearchTool,
)
from fairlib.modules.action.tools.rag_tool import RAGQueryInput, RAGQueryTool
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from fairlib.modules.security.sandbox_selftest import SelftestTool, _InputSelftestTool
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


class FakeLLM:
    """A chat model double: one canned reply, no provider, at a model call's cost."""

    def __init__(self, reply: str):
        self.reply = reply

    def _answer(self, messages: List[Message]) -> str:
        # A submission marked EXPLODE gets an unparseable reply every time.
        if any("EXPLODE" in m.content for m in messages):
            return "this is not the JSON you asked for"
        return self.reply

    def chat(self, messages: List[Message]) -> str:
        time.sleep(_COLLABORATOR_SECONDS)
        return self._answer(messages)

    async def ainvoke(self, messages: List[Message], **kwargs) -> Message:
        await asyncio.sleep(_COLLABORATOR_SECONDS)
        return Message(role="assistant", content=self._answer(messages))


# The shell's case sets this ceiling and asks for more on its failing input,
# which the tool refuses in its isolated child.
_SHELL_MAX_TIMEOUT = 5


def _shell_manager(root: Path) -> BasicSecurityManager:
    """A manager that reaches the isolated level and grants the shell its root."""
    bag = CapabilityBag.from_grants(tools=["shell.exec"], path_prefixes=[str(root)])
    return BasicSecurityManager().with_capability_bag(bag)


class FakeRetriever:
    """A retriever double returning one fixed document, at a real retriever's cost."""

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        time.sleep(_COLLABORATOR_SECONDS)
        if query == "explode":
            raise ConnectionError("vector store unreachable")
        return [
            Document(
                "The frost limit for pier work is 2 degrees C.", {"source": "manual"}
            )
        ]

    async def aretrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        return await asyncio.to_thread(self.retrieve, query, top_k)


class EchoWorker(BaseAgent):
    """A worker agent double that answers with its input."""

    async def arun(self, user_input) -> str:
        text = user_input.content if isinstance(user_input, Message) else user_input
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


CASES: Dict[str, Callable] = {
    "internet_search": lambda tmp: ToolConformanceCase(
        WebSearchTool(),
        WebSearchInput(query="evidence"),
        "source evidence",
        failing_input=WebSearchInput(query="explode"),
    ),
    "internet_read": lambda tmp: ToolConformanceCase(
        WebReadTool(),
        WebReadInput(url="https://example.com/"),
        "source evidence",
        failing_input=WebReadInput(url="https://example.com/explode"),
    ),
    "internet_github": lambda tmp: ToolConformanceCase(
        GitHubSearchTool(),
        GitHubSearchInput(query="evidence"),
        "source evidence",
        failing_input=GitHubSearchInput(query="explode"),
    ),
    "internet_status": lambda tmp: ToolConformanceCase(
        InternetCapabilitiesTool(),
        InternetCapabilitiesInput(),
        "gh CLI",
    ),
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
        CalculusInput(expression="derivative(x**2 + sin(x), x)"),
        "2*x + cos(x)",
        failing_input=CalculusInput(expression="limit(x, x, 0)"),
    ),
    "sandbox_selftest": lambda tmp: ToolConformanceCase(
        SelftestTool(),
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
    "weather": lambda tmp: ToolConformanceCase(
        WeatherTool(), WeatherInput(query="What is the weather in Denver?"), "Denver"
    ),
    "code_execution": lambda tmp: ToolConformanceCase(
        CodeExecutionTool(),
        CodeExecutionInput(
            student_code="def add(a, b):\n    return a + b\n",
            test_code="from student_code import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        ),
        "passed",
        security_manager=BasicSecurityManager(),
    ),
    "grade_essay": lambda tmp: ToolConformanceCase(
        GradeEssayFromRubricTool(FakeLLM(_GRADE_JSON)),
        GradeEssayInput(
            rubric="clarity 5",
            content_feedback="fine",
            style_feedback="fine",
            fact_check_results="none",
            essay="An essay.",
        ),
        "final_score",
        failing_input=GradeEssayInput(
            rubric="clarity 5",
            content_feedback="fine",
            style_feedback="fine",
            fact_check_results="none",
            essay="EXPLODE",
        ),
    ),
    "grade_code": lambda tmp: ToolConformanceCase(
        GradeCodeFromRubricTool(FakeLLM(_GRADE_JSON)),
        GradeCodeInput(
            rubric="clarity 5",
            test_results="all passed",
            static_analysis="clean",
            logic_review="sound",
            code="print(1)",
        ),
        "final_score",
        failing_input=GradeCodeInput(
            rubric="clarity 5",
            test_results="all passed",
            static_analysis="clean",
            logic_review="sound",
            code="EXPLODE",
        ),
    ),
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


# Tools with no input that refuses on the typed channel: the weather tool
# has no failure path at all, and the code runner grades every
# run of the tests (a failing, crashing or timed-out run is a CodeTestReport
# with passed false) while the failures that are not a grade, a dead child
# or a refused level, pass through as the seam's own typed errors for the
# executor to classify.
NO_FAILING_INPUT = {"weather", "code_execution", "internet_status"}

# Tools whose every dispatch runs in an isolated child.
ISOLATED_CASES = {"shell"}

# Tools that run in the parent and hand model text to an isolated child
# through the manager: on a host that cannot confine a child they refuse,
# typed, and their case has nothing to check.
ISOLATED_CHILD_CALLERS = {"code_execution"}


@pytest.mark.parametrize("key", sorted(CASES))
def test_shipped_tool_conforms(key, tmp_path, monkeypatch):
    if key in ISOLATED_CHILD_CALLERS and not _HOST_SUPPORT.verified:
        pytest.skip("the isolated level is not available: " + _HOST_SUPPORT.reason)
    monkeypatch.chdir(tmp_path)
    case = CASES[key](tmp_path)
    if key.startswith("internet_"):
        import httpx

        from fairlib.core.errors import ToolInvocationError
        from fairlib.modules.action.tools.internet import (
            github_search_tool,
            status_tool,
            web_read_tool,
            web_search_tool,
        )

        async def run_cli(name, *args, **kwargs):
            if "explode" in " ".join(args):
                raise ToolInvocationError("fixture failure", tool_name=name)
            if name == "get_internet_capabilities":
                return '{"github":{"status":"ok","active_backend":"gh CLI"}}'
            return "source evidence"

        async def check_dns(url):
            if url.endswith("explode"):
                raise ToolInvocationError("fixture failure", tool_name="read_web_page")

        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                stream=httpx.ByteStream(b"source evidence"),
            )
        )
        monkeypatch.setattr(web_search_tool, "run_cli", run_cli)
        monkeypatch.setattr(github_search_tool, "run_cli", run_cli)
        monkeypatch.setattr(status_tool, "run_cli", run_cli)
        monkeypatch.setattr(web_read_tool, "check_public_dns", check_dns)
        monkeypatch.setattr(
            web_read_tool,
            "AsyncClient",
            lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs),
        )
    if key in ("worker_agent", "mcp_adapter"):
        case = _with_sample_from_schema(
            case, "hello from the conformance suite", "explode"
        )
    if key == "shell":
        monkeypatch.setattr(
            config_mod.settings.limits.shell, "max_timeout_seconds", _SHELL_MAX_TIMEOUT
        )
    report = check_tool_conformance(case)
    assert report.ok, report.render()
    skipped = {f.check for f in report.skipped}
    # A tool that runs in an isolated child is checked only where the host
    # can confine one; elsewhere its behavioral checks skip with the reason.
    unconfinable = set() if _HOST_SUPPORT.verified else ISOLATED_CASES
    assert "returns_output_schema" not in skipped or key in unconfinable, (
        report.render()
    )
    exempt = unconfinable | NO_FAILING_INPUT
    assert "typed_failure" not in skipped or key in exempt, report.render()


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
