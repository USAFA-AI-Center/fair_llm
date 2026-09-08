"""Every tool fairlib ships passes the tool conformance suite.

One ToolConformanceCase per shipped tool, with fakes for every collaborator
behind a core interface (chat model, retriever, security manager, worker
agent, MCP client) so no network, model, or GPU is needed. Tools whose only
behavior is a live service (web search, web data extraction) get the static
checks; their declarations are still proven. A guard test fails when a new
AbstractTool subclass appears in fairlib without a case here.
"""

import asyncio
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List
from unittest.mock import MagicMock

import pytest

from fairlib.conformance import ToolConformanceCase, check_tool_conformance
from fairlib.core.base_agent import BaseAgent
from fairlib.core.interfaces.tools import AbstractTool, StringInput
from fairlib.core.message import Message
from fairlib.core.types import Document
from fairlib.modules.action.tools.advanced_calculus_tool import (
    AdvancedCalculusTool,
    CalculusInput,
)
from fairlib.modules.action.tools.builtin_tools.data_extractor import (
    WebDataExtractor,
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
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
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
from fairlib.modules.action.tools.graphing_tool import GraphingTool
from fairlib.modules.action.tools.rag_tool import RAGQueryInput, RAGQueryTool
from fairlib.modules.action.tools.web_rag_ingest_tool import (
    WebRAGIngestInput,
    WebRAGIngestTool,
)
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter
from fairlib.modules.memory.web_ingest import WebRAGIngestor
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from fairlib.utils.chunking import SemanticChunker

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


class RefusingSecurityManager(BasicSecurityManager):
    """Screens like the basic manager and refuses one marked command."""

    def validate_input(self, input_data, schema=None) -> bool:
        if "forbidden" in str(input_data):
            return False
        return super().validate_input(input_data, schema)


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


class PlotWritingSecurityManager(BasicSecurityManager):
    """Stands in for the plotting sandbox: writes the PNG the code would have saved."""

    def sandbox_code_execution(self, code: str, language: str = "python"):
        from PIL import Image

        time.sleep(_COLLABORATOR_SECONDS)

        for line in code.splitlines():
            if "savefig(" in line and ".png" in line:
                quote = "'" if "'" in line else '"'
                path = line.split(quote)[1]
                Image.new("RGB", (2, 2)).save(path)
        return "Plot saved successfully"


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
    # The tool numbers sources across calls (session-scoped grounding); the
    # case resets that between calls so identical queries render identically.
    tool = RAGQueryTool(FakeRetriever(), top_k=1)
    return ToolConformanceCase(
        tool,
        RAGQueryInput(query="frost limit for pier work"),
        "frost limit",
        failing_input=RAGQueryInput(query="explode"),
        reset=tool.reset_grounding,
    )


class _FakeWebSearcher:
    network_egress = (("api.tavily.com", 443),)

    def search_results(self, query, *, search_type="general", extract_content=False):
        if query == "explode":
            from fairlib.core.errors import ToolInvocationError

            raise ToolInvocationError("boom", tool_name="web_searcher")
        return [
            {
                "title": "Doc",
                "url": "https://example.com/doc",
                "raw_content": "Conformance content for web ingestion.",
                "source_provider": "fake",
            }
        ]


def _web_rag_ingest_case(tmp) -> ToolConformanceCase:
    from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore

    ingestor = WebRAGIngestor(
        _FakeWebSearcher(), InMemoryVectorStore(), chunker=SemanticChunker()
    )
    tool = WebRAGIngestTool(ingestor)
    return ToolConformanceCase(
        tool,
        WebRAGIngestInput(query="conformance topic"),
        "indexed_sources",
        failing_input=WebRAGIngestInput(query="explode"),
    )


class _FakeDeepResearchOrchestrator:
    async def run(self, query, **kwargs):
        from fairlib.modules.research.models import DeepResearchReport

        if query == "explode":
            return DeepResearchReport(query=query, stop_reason="PROVIDER_FAILURE")
        return DeepResearchReport(
            query=query,
            stop_reason="COMPLETED",
            answer="Conformance research summary.",
            sources_acquired=1,
            evidence_items=1,
        )


class _FakeFederatedSearch:
    providers = ()
    network_egress = ()

    def select_providers(self, provider_names=None):
        return [self]

    async def search(self, query, **kwargs):
        if query == "explode":
            raise RuntimeError("providers down")
        return []


class _ConformanceAcquisitionRouter:
    network_egress = (("api.example.com", 443),)

    async def acquire(self, url, **context):
        from fairlib.core.errors import ToolInvocationError
        from fairlib.modules.research.content_acquisition import AcquiredDocument

        if url.endswith("/missing"):
            raise ToolInvocationError(
                "acquire failed", tool_name="research_acquire_ingest"
            )
        raw = context.get("raw_content")
        return AcquiredDocument(
            url=url,
            markdown=str(raw).strip() if raw else "fallback",
            acquisition_provider="provider_content",
            title=context.get("title") or "",
        )


class _FakeResearchRetriever:
    async def aretrieve(self, query, top_k=10, **kwargs):
        return []


def _research_federated_search_case(tmp) -> ToolConformanceCase:
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.research_tools import (
        ResearchFederatedSearchTool,
        ResearchSearchInput,
    )

    tool = ResearchFederatedSearchTool(
        _FakeFederatedSearch(),
        ResearchContext(),
        network_egress=(("api.tavily.com", 443),),
    )
    return ToolConformanceCase(
        tool,
        ResearchSearchInput(query="conformance topic"),
        "discovered",
        failing_input=ResearchSearchInput(query="explode"),
    )


def _research_acquire_ingest_case(tmp) -> ToolConformanceCase:
    from fairlib.modules.memory.research_memory import ResearchMemoryStore
    from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.research_tools import (
        ResearchAcquireIngestTool,
        ResearchAcquireInput,
    )
    from fairlib.utils.chunking import SemanticChunker

    tool = ResearchAcquireIngestTool(
        _ConformanceAcquisitionRouter(),
        ResearchMemoryStore(InMemoryVectorStore()),
        ResearchContext(),
        chunker=SemanticChunker(),
        network_egress=(("api.tavily.com", 443),),
    )
    return ToolConformanceCase(
        tool,
        ResearchAcquireInput(
            url="https://example.com/doc",
            raw_content="conformance body",
            search_query="topic",
        ),
        "indexed",
        failing_input=ResearchAcquireInput(
            url="https://example.com/missing",
            raw_content="",
            search_query="topic",
        ),
    )


def _research_retrieve_evidence_case(tmp) -> ToolConformanceCase:
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.research_tools import (
        ResearchRetrieveEvidenceTool,
        ResearchRetrieveInput,
    )

    tool = ResearchRetrieveEvidenceTool(_FakeResearchRetriever(), ResearchContext())
    return ToolConformanceCase(
        tool,
        ResearchRetrieveInput(query="conformance topic"),
        "retrieved",
    )


def _deep_research_case(tmp) -> ToolConformanceCase:
    from fairlib.modules.research.deep_research_tool import (
        DeepResearchInput,
        DeepResearchTool,
    )

    tool = DeepResearchTool(
        _FakeDeepResearchOrchestrator(),
        network_egress=(("api.exa.ai", 443), ("api.tavily.com", 443)),
    )
    return ToolConformanceCase(
        tool,
        DeepResearchInput(query="conformance topic"),
        "COMPLETED",
        failing_input=DeepResearchInput(query="explode"),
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
        failing_input=GlobInput(pattern="/etc/*"),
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
        ShellTool(_file_root(tmp), RefusingSecurityManager()),
        ShellInput(command="echo conformance suite output line " * 2),
        "conformance suite",
        failing_input=ShellInput(command="echo forbidden"),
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
    "graphing": lambda tmp: ToolConformanceCase(
        GraphingTool(
            security_manager=PlotWritingSecurityManager(),
            output_dir=str(tmp / "plots"),
        ),
        StringInput(
            input=json.dumps(
                {"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3], [3, 5]]}}
            )
        ),
        "success",
        failing_input=StringInput(input=json.dumps({"instructions": "plot nothing"})),
    ),
    "rag_query": _rag_case,
    "web_rag_ingest": _web_rag_ingest_case,
    "deep_research": _deep_research_case,
    "research_federated_search": _research_federated_search_case,
    "research_acquire_ingest": _research_acquire_ingest_case,
    "research_retrieve_evidence": _research_retrieve_evidence_case,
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
    "web_searcher": lambda tmp: ToolConformanceCase(
        WebSearcherTool({"google_api_key": "k", "google_search_engine_id": "id"})
    ),
    "web_data_extractor": lambda tmp: ToolConformanceCase(
        WebDataExtractor(FakeLLM("{}"))
    ),
}


def _with_sample_from_schema(
    case: ToolConformanceCase, text: str, failing_text: str
) -> ToolConformanceCase:
    """Fill a dynamically shaped input schema's first required field with text."""
    schema = case.tool.input_schema
    field = next(n for n, f in schema.model_fields.items() if f.is_required())
    return ToolConformanceCase(
        case.tool,
        schema(**{field: text}),
        case.expected_fragment,
        failing_input=schema(**{field: failing_text}),
        watched_root=case.watched_root,
    )


# Tools whose only behavior is a live service get the static checks only.
STATIC_ONLY = {"web_searcher", "web_data_extractor"}

# Tools with no input that refuses on the typed channel: the calculus tool
# reports a bad command as observation text by its documented contract, the
# weather tool has no failure path at all, and the code runner reports a
# failed or timed-out run as text (a pre-existing contract gap, held here so
# the exemption stays visible).
NO_FAILING_INPUT = {
    "advanced_calculus",
    "weather",
    "code_execution",
    "research_retrieve_evidence",
}


@pytest.mark.parametrize("key", sorted(CASES))
def test_shipped_tool_conforms(key, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    case = CASES[key](tmp_path)
    if key in ("worker_agent", "mcp_adapter"):
        case = _with_sample_from_schema(
            case, "hello from the conformance suite", "explode"
        )
    report = check_tool_conformance(case)
    assert report.ok, report.render()
    skipped = {f.check for f in report.skipped}
    assert "returns_output_schema" not in skipped or key in STATIC_ONLY, report.render()
    exempt = STATIC_ONLY | NO_FAILING_INPUT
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

    return {
        cls
        for cls in descend(AbstractTool)
        if cls.__module__.startswith("fairlib.")
        and not inspect.isabstract(cls)
        # Identity filter: drop stale class objects left if a test deleted
        # and reimported a module without restoring sys.modules.
        and getattr(sys.modules.get(cls.__module__), cls.__name__, None) is cls
    }


def test_every_shipped_tool_has_a_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    covered = {type(CASES[key](tmp_path).tool) for key in CASES}
    missing = sorted(cls.__name__ for cls in _shipped_tool_classes() - covered)
    assert not missing, f"shipped tools without a conformance case: {missing}"
