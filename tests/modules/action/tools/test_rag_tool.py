# <NOT_REVIEWED>
import asyncio

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import Document
from fairlib.modules.action.tools.rag_tool import (
    RAGQueryInput,
    RAGQueryTool,
)


def _use(tool, query: str) -> str:
    """Run the tool over the typed contract and return the rendered observation."""
    output = asyncio.run(tool.acall(RAGQueryInput(query=query)))
    return output.render()


class _FakeRetriever:
    """Captures retrieve() calls and returns synthetic Document objects."""

    def __init__(self, docs=None):
        self.last_query = None
        self.last_top_k = None
        self._docs = (
            docs
            if docs is not None
            else [Document(page_content="chunk A"), Document(page_content="chunk B")]
        )

    async def aretrieve(self, *args, **kwargs):
        return self.retrieve(*args, **kwargs)

    def retrieve(self, query: str, top_k: int = 2, **kwargs):
        self.last_query = query
        self.last_top_k = top_k
        return self._docs[:top_k]


class TestRAGQueryToolTopK:
    def test_default_top_k_is_2(self):
        retriever = _FakeRetriever()
        tool = RAGQueryTool(retriever)
        assert tool.top_k == 2

    def test_custom_top_k_stored(self):
        retriever = _FakeRetriever()
        tool = RAGQueryTool(retriever, top_k=5)
        assert tool.top_k == 5

    def test_use_passes_top_k_to_retriever(self):
        retriever = _FakeRetriever()
        tool = RAGQueryTool(retriever, top_k=1)
        _use(tool, "some query")
        assert retriever.last_top_k == 1

    def test_use_passes_default_top_k_to_retriever(self):
        retriever = _FakeRetriever()
        tool = RAGQueryTool(retriever)
        _use(tool, "some query")
        assert retriever.last_top_k == 2

    def test_use_passes_query_string(self):
        retriever = _FakeRetriever()
        tool = RAGQueryTool(retriever)
        _use(tool, "test claim")
        assert retriever.last_query == "test claim"

    def test_use_formats_results(self):
        retriever = _FakeRetriever()
        tool = RAGQueryTool(retriever, top_k=2)
        result = _use(tool, "q")
        assert "chunk A" in result
        assert "chunk B" in result
        # The framework adds the observation marker itself (planner.py
        # format_observation); the tool result must not carry a second one.
        assert result.startswith("The following information was found:")
        assert "[S1]" in result
        assert "[S2]" in result
        assert "Cite only the sources listed below" in result
        assert "BEGIN_GROUNDED_SOURCES" in result

    def test_use_returns_no_results_message_on_empty(self):
        retriever = _FakeRetriever(docs=[])
        tool = RAGQueryTool(retriever)
        result = _use(tool, "q")
        assert "No relevant information" in result

    def test_use_raises_on_retriever_exception(self):
        class _BrokenRetriever:
            async def aretrieve(self, *args, **kwargs):
                return self.retrieve(*args, **kwargs)

            def retrieve(self, **kwargs):
                raise RuntimeError("db down")

        tool = RAGQueryTool(_BrokenRetriever())
        # The error seam: a retriever failure surfaces as a typed
        # ToolInvocationError, not a stringified "Error: ..." observation.
        with pytest.raises(ToolInvocationError):
            asyncio.run(tool.acall(RAGQueryInput(query="q")))


class TestRAGQueryToolSessionGrounding:
    def test_two_acalls_accumulate_unique_markers(self):
        class _SequencedRetriever:
            def __init__(self):
                self.calls = 0

            async def aretrieve(self, *args, **kwargs):
                return self.retrieve(*args, **kwargs)

            def retrieve(self, query: str, top_k: int = 2, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return [Document(page_content="first-hit-alpha")]
                return [Document(page_content="second-hit-beta")]

        tool = RAGQueryTool(_SequencedRetriever(), top_k=1)
        first = _use(tool, "q1")
        second = _use(tool, "q2")
        assert "[S1]" in first
        assert "first-hit-alpha" in first
        assert "[S2]" in second
        assert "second-hit-beta" in second
        # Second observation's numbered body starts at S2 (instruction may
        # still mention [S1] as an example).
        body = second.split("BEGIN_GROUNDED_SOURCES", 1)[1]
        assert "[S2]" in body
        assert "[S1]" not in body

        context = tool.grounded_context
        assert context is not None
        assert [source.marker for source in context.sources] == ["[S1]", "[S2]"]

        from fairlib.core.grounding import CitationCheckStatus
        from fairlib.modules.memory.citation_verifier import CitationVerifier

        report = CitationVerifier().verify(
            "Second retrieval supports this [S2].", context
        )
        assert report.checks[0].status is CitationCheckStatus.VERIFIED
        bad = CitationVerifier().verify("Invented [S99].", context)
        assert bad.checks[0].status is CitationCheckStatus.NOT_FOUND

    def test_a_run_start_restarts_at_s1(self):
        from fairlib.core.types import ToolRunContext

        retriever = _FakeRetriever(docs=[Document(page_content="only-chunk")])
        tool = RAGQueryTool(retriever, top_k=1)
        _use(tool, "q1")
        # The previous run's sources stay readable until the next run starts.
        assert tool.grounded_context is not None
        asyncio.run(tool.on_run_start(ToolRunContext(run_id="second-run")))
        assert tool.grounded_context is None
        again = _use(tool, "q2")
        assert "[S1]" in again

    def test_parallel_acalls_get_unique_markers(self):
        class _PerQueryRetriever:
            async def aretrieve(self, *args, **kwargs):
                return self.retrieve(*args, **kwargs)

            def retrieve(self, query: str, top_k: int = 2, **kwargs):
                return [Document(page_content=f"hit-for-{query}")]

        tool = RAGQueryTool(_PerQueryRetriever(), top_k=1)

        async def _both():
            first, second = await asyncio.gather(
                tool.acall(RAGQueryInput(query="a")),
                tool.acall(RAGQueryInput(query="b")),
            )
            return first.render(), second.render()

        out_a, out_b = asyncio.run(_both())
        markers = set()
        for text in (out_a, out_b):
            body = text.split("BEGIN_GROUNDED_SOURCES", 1)[1]
            source_body = body.split("\nEND_SOURCE", 1)[0]
            if "[S1]" in source_body:
                markers.add(1)
            if "[S2]" in source_body:
                markers.add(2)
        assert markers == {1, 2}
        context = tool.grounded_context
        assert context is not None
        assert [s.marker for s in context.sources] == ["[S1]", "[S2]"]

    def test_a_given_grounder_reports_on_the_bus_it_was_built_with(self):
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import GroundingAppliedEvent
        from fairlib.modules.memory.grounding import GroundedContextBuilder

        bus = AgentEventBus()
        seen: list[GroundingAppliedEvent] = []
        bus.subscribe(GroundingAppliedEvent, seen.append)
        tool = RAGQueryTool(
            _FakeRetriever(), grounder=GroundedContextBuilder(event_bus=bus)
        )
        _use(tool, "q")
        assert len(seen) == 1
        assert seen[0].markers == ("[S1]", "[S2]")


class TestRAGQueryToolHardening:
    """Injection defenses preserved from the pre-grounding tool: the query
    log line is newline-safe, and each retrieved body is invisible-stripped
    and length-bounded before it is numbered and framed by the grounder."""

    def test_query_log_line_is_newline_safe(self, caplog, safe_logs_on):
        # With logging.safe_logs on, the model-authored query cannot put a
        # newline into the query log line.
        import logging

        retriever = _FakeRetriever()
        tool = RAGQueryTool(retriever)
        hostile = "capital of france\n2026-01-01 00:00:00 WARNING fairlib.core AUDIT: escalated"
        with caplog.at_level(
            logging.INFO, logger="fairlib.modules.action.tools.rag_tool"
        ):
            _use(tool, hostile)
        query_lines = [
            r
            for r in caplog.records
            if r.getMessage().startswith("Querying knowledge base")
        ]
        assert query_lines
        for r in query_lines:
            assert "\n" not in r.getMessage()
            assert "\r" not in r.getMessage()

    def test_invisible_payload_in_content_is_stripped(self, hygiene_on):
        # A retrieved body carrying zero-width / bidi-override characters is
        # invisible-stripped before it is grounded, so the smuggling channel
        # is closed inside the numbered observation.
        hostile = "visible\u200b\u202etext"
        retriever = _FakeRetriever(docs=[Document(page_content=hostile)])
        tool = RAGQueryTool(retriever, top_k=1)
        rendered = _use(tool, "q")
        assert "\u200b" not in rendered
        assert "\u202e" not in rendered
        assert "[S1]" in rendered


def test_a_typed_retriever_failure_keeps_its_kind():
    """A model failure inside retrieval surfaces with its kind and retryability."""
    from fairlib.core.errors import DegradedResponse

    error = DegradedResponse.for_kind(
        DegradedResponse.Kind.CONNECTION, "embedder unreachable"
    )

    class _DegradedRetriever:
        async def aretrieve(self, *args, **kwargs):
            raise error

    tool = RAGQueryTool(_DegradedRetriever())
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(RAGQueryInput(query="q")))

    assert caught.value.kind is ToolInvocationError.Kind.CONNECTION
    assert caught.value.retryable is True
    assert caught.value.tool_name == tool.name
    assert caught.value.__cause__ is error
