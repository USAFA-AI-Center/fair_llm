# tests/modules/action/tools/test_rag_tool.py
import asyncio
import logging
from typing import Any, List, Mapping, Optional

import pytest

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import GroundingAppliedEvent
from fairlib.core.grounding import CitationCheckStatus
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.types import Document, ToolRunContext
from fairlib.modules.action.tools.rag_tool import (
    RAGQueryInput,
    RAGQueryTool,
)
from fairlib.modules.memory.citation_verifier import CitationVerifier
from fairlib.modules.memory.grounding import numbered_sources
from tests.conftest import marked_block
from tests.tool_context import call_context


def _use(tool, query: str) -> str:
    """Run the tool over the typed contract and return the rendered observation."""
    output = asyncio.run(tool.acall(RAGQueryInput(query=query), call_context(tool)))
    return output.render()


def _run_context() -> ToolRunContext:
    return ToolRunContext(run_id="run")


def _reports(tool: RAGQueryTool, bus: AgentEventBus) -> list[GroundingAppliedEvent]:
    """The events the bus carries for one call of the tool."""
    seen: list[GroundingAppliedEvent] = []
    bus.subscribe(GroundingAppliedEvent, seen.append)
    _use(tool, "q")
    return seen


class _FakeRetriever(AbstractRetriever):
    """Records the last call and answers from the fixed documents or from answer(query)."""

    def __init__(self, docs=None, answer=None):
        self.last_query = None
        self.last_top_k = None
        self._docs = (
            docs
            if docs is not None
            else [Document(page_content="chunk A"), Document(page_content="chunk B")]
        )
        self._answer = answer

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        self.last_query = query
        self.last_top_k = top_k
        if self._answer is not None:
            return self._answer(query)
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
        def broken(query):
            raise RuntimeError("db down")

        tool = RAGQueryTool(_FakeRetriever(answer=broken))
        # The error seam: a retriever failure surfaces as a typed
        # ToolInvocationError, not a stringified "Error: ..." observation.
        with pytest.raises(ToolInvocationError):
            asyncio.run(tool.acall(RAGQueryInput(query="q"), call_context(tool)))


class TestRAGQueryToolSessionGrounding:
    def test_two_acalls_accumulate_unique_markers(self):
        hits = iter(["first-hit-alpha", "second-hit-beta"])
        retriever = _FakeRetriever(
            answer=lambda query: [Document(page_content=next(hits))]
        )
        tool = RAGQueryTool(retriever, top_k=1)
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

        report = asyncio.run(
            CitationVerifier().verify("Second retrieval supports this [S2].", context)
        )
        assert report.checks[0].status is CitationCheckStatus.VERIFIED
        bad = asyncio.run(CitationVerifier().verify("Invented [S99].", context))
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
        retriever = _FakeRetriever(
            answer=lambda query: [Document(page_content=f"hit-for-{query}")]
        )
        tool = RAGQueryTool(retriever, top_k=1)

        async def _both():
            first, second = await asyncio.gather(
                tool.acall(RAGQueryInput(query="a"), call_context(tool)),
                tool.acall(RAGQueryInput(query="b"), call_context(tool)),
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

    def test_the_tool_reports_each_retrieval_on_its_bus(self):
        bus = AgentEventBus()
        seen = _reports(RAGQueryTool(_FakeRetriever(), event_bus=bus), bus)
        assert [event.markers for event in seen] == [("[S1]", "[S2]")]
        assert [event.source_count for event in seen] == [2]


class TestAPassageKeepsItsMarker:
    """A passage the run retrieved before reads with the marker it was first given."""

    def test_the_same_search_twice_reads_byte_identically(self):
        tool = RAGQueryTool(_FakeRetriever(), top_k=2)
        first = _use(tool, "q")
        second = _use(tool, "q")
        assert second == first
        context = tool.grounded_context
        assert context is not None
        assert [s.marker for s in context.sources] == ["[S1]", "[S2]"]

    def test_a_new_passage_takes_the_next_marker_beside_a_seen_one(self):
        answers = iter(
            [
                [Document("alpha"), Document("beta")],
                [Document("gamma"), Document("beta")],
            ]
        )
        tool = RAGQueryTool(_FakeRetriever(answer=lambda query: next(answers)))
        _use(tool, "q1")
        second = _use(tool, "q2")
        body = second.split("BEGIN_GROUNDED_SOURCES", 1)[1]
        assert "[S2]\nbeta" in body
        assert "[S3]\ngamma" in body
        assert "[S1]" not in body
        context = tool.grounded_context
        assert context is not None
        assert [(s.marker, s.content) for s in context.sources] == [
            ("[S1]", "alpha"),
            ("[S2]", "beta"),
            ("[S3]", "gamma"),
        ]
        verified = asyncio.run(
            CitationVerifier().verify("Beta [S2], gamma [S3].", context)
        )
        assert [(c.status, c.source_marker) for c in verified.checks] == [
            (CitationCheckStatus.VERIFIED, "[S2]"),
            (CitationCheckStatus.VERIFIED, "[S3]"),
        ]

    def test_the_same_text_from_another_source_is_another_passage(self):
        answers = iter(
            [
                [Document("shared", {"source": "a.md"})],
                [Document("shared", {"source": "b.md"})],
            ]
        )
        tool = RAGQueryTool(_FakeRetriever(answer=lambda query: next(answers)), top_k=1)
        _use(tool, "q1")
        assert "[S2]" in _use(tool, "q2")
        context = tool.grounded_context
        assert context is not None
        assert [(s.marker, s.metadata["source"]) for s in context.sources] == [
            ("[S1]", "a.md"),
            ("[S2]", "b.md"),
        ]

    def test_a_passage_repeated_in_one_retrieval_is_shown_once(self):
        tool = RAGQueryTool(
            _FakeRetriever(docs=[Document("twice"), Document("twice")]), top_k=2
        )
        rendered = _use(tool, "q")
        assert rendered.count("twice") == 1
        context = tool.grounded_context
        assert context is not None
        assert [s.marker for s in context.sources] == ["[S1]"]

    def test_a_passage_whose_metadata_is_not_scalar_is_numbered_anew(self):
        tool = RAGQueryTool(
            _FakeRetriever(docs=[Document("listed", {"pages": [1, 2]})]), top_k=1
        )
        assert "[S1]" in _use(tool, "q")
        assert "[S2]" in _use(tool, "q")

    def test_a_run_start_forgets_the_markers(self):
        tool = RAGQueryTool(
            _FakeRetriever(answer=lambda query: [Document(f"{query}-only")]),
            top_k=1,
        )
        _use(tool, "first")
        _use(tool, "second")
        asyncio.run(tool.on_run_start(_run_context()))
        assert "[S1]\nsecond-only" in _use(tool, "second")
        assert "[S2]\nfirst-only" in _use(tool, "first")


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

    def degraded(query):
        raise error

    tool = RAGQueryTool(_FakeRetriever(answer=degraded))
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(RAGQueryInput(query="q"), call_context(tool)))

    assert caught.value.kind is ToolInvocationError.Kind.CONNECTION
    assert caught.value.retryable is True
    assert caught.value.tool_name == tool.name
    assert caught.value.__cause__ is error


async def _angle_marked(documents, start_index):
    """A builder of another marker form, which neutralizes that form in a passage."""
    return marked_block(documents, lambda number: f"<<{number}>>", start_index)


async def _always_from_one(documents, start_index):
    """A builder that numbers every retrieval from [S1], whatever start it is given."""
    return await numbered_sources(documents, 1)


def _drifting():
    """A builder whose markers count its calls, so a passage reads anew each time."""
    calls = iter(range(1, 100))

    async def drifting(documents, start_index):
        return marked_block(documents, lambda n: f"<<{next(calls) * 10}>>", start_index)

    return drifting


class TestACustomGrounder:
    """The seam: one async function passed to the tool, read back by the verifier."""

    def test_markers_of_its_form_reach_the_verifier_end_to_end(self):
        rivers = Document("Rivers flow.", {"url": "https://example.edu/rivers"})
        answers = {
            "first": [rivers, Document("Lakes rest.")],
            "second": [Document("Seas move."), rivers],
        }
        retriever = _FakeRetriever(answer=lambda query: answers[query])
        tool = RAGQueryTool(retriever, grounder=_angle_marked)
        rendered = _use(tool, "first")
        assert "<<1>> Rivers flow." in rendered
        second = _use(tool, "second")
        assert "<<1>> Rivers flow." in second
        assert "<<3>> Seas move." in second

        context = tool.grounded_context
        assert context is not None
        assert [s.marker for s in context.sources] == ["<<1>>", "<<2>>", "<<3>>"]
        answer = "Rivers flow <<1>>, seas move <<3>>, and lakes freeze [S9]."
        report = asyncio.run(CitationVerifier().verify(answer, context))
        assert [(c.citation, c.status) for c in report.checks] == [
            ("<<1>>", CitationCheckStatus.VERIFIED),
            ("<<3>>", CitationCheckStatus.VERIFIED),
            ("[S9]", CitationCheckStatus.NOT_FOUND),
        ]
        assert report.checks[0].source_marker == "<<1>>"
        assert report.checks[1].source_marker == "<<3>>"

    def test_the_tool_emits_for_a_builder_that_never_names_the_event(self):
        bus = AgentEventBus()
        tool = RAGQueryTool(_FakeRetriever(), grounder=_angle_marked, event_bus=bus)
        seen = _reports(tool, bus)
        assert [event.markers for event in seen] == [("<<1>>", "<<2>>")]

    def test_a_failed_emit_is_logged_and_the_answer_stands(self, caplog):
        class _BrokenBus(AgentEventBus):
            def emit(self, event):
                raise RuntimeError("bus down")

        tool = RAGQueryTool(_FakeRetriever(), event_bus=_BrokenBus())
        with caplog.at_level(logging.ERROR):
            rendered = _use(tool, "q")
        assert "[S1]" in rendered
        assert "GroundingAppliedEvent" in caplog.text

    def test_a_grounder_that_is_not_callable_is_refused_at_wiring(self):
        with pytest.raises(ConfigurationError, match="grounder"):
            RAGQueryTool(_FakeRetriever(), grounder="numbered")  # pyright: ignore[reportArgumentType]

    def test_a_grounders_raw_failure_is_typed_and_names_the_tool(self):
        async def broken(documents, start_index):
            raise ValueError("no block today")

        tool = RAGQueryTool(_FakeRetriever(), grounder=broken)
        with pytest.raises(ToolInvocationError) as caught:
            _use(tool, "q")
        assert caught.value.tool_name == tool.name

    def test_a_grounder_that_answers_anything_else_is_refused(self):
        async def text_only(documents, start_index):
            return "a block"

        tool = RAGQueryTool(_FakeRetriever(), grounder=text_only)  # pyright: ignore[reportArgumentType]
        with pytest.raises(ToolInvocationError, match="GroundedContext") as caught:
            _use(tool, "q")
        assert caught.value.tool_name == tool.name

    def test_a_failed_build_keeps_its_numbers_and_the_markers_stay_unique(self):
        calls = []

        async def fails_once(documents, start_index):
            calls.append(start_index)
            if len(calls) == 1:
                raise ConfigurationError("not yet")
            return await _angle_marked(documents, start_index)

        answers = {"q": [Document("chunk A"), Document("chunk B")]}
        answers["other"] = [Document("chunk C")]
        retriever = _FakeRetriever(answer=lambda query: answers[query])
        tool = RAGQueryTool(retriever, grounder=fails_once)
        with pytest.raises(ToolInvocationError):
            _use(tool, "q")
        assert tool.grounded_context is None
        assert "<<3>> chunk C" in _use(tool, "other")
        assert "<<1>> chunk A" in _use(tool, "q")
        assert calls == [1, 3, 1]
        context = tool.grounded_context
        assert context is not None
        assert [s.marker for s in context.sources] == ["<<3>>", "<<1>>", "<<2>>"]  # pyright: ignore[reportGeneralTypeIssues]

    @pytest.mark.parametrize(
        "answered_for",
        [
            lambda documents: documents[:1],
            lambda documents: [*documents, Document("An extra passage.")],
        ],
        ids=["too_few", "too_many"],
    )
    def test_a_grounder_answering_another_source_count_is_refused(self, answered_for):
        async def miscounts(documents, start_index):
            return await _angle_marked(answered_for(documents), start_index)

        tool = RAGQueryTool(_FakeRetriever(), grounder=miscounts)
        with pytest.raises(
            ToolInvocationError, match="one source per document"
        ) as caught:
            _use(tool, "q")
        assert caught.value.tool_name == tool.name
        assert tool.grounded_context is None

    @pytest.mark.parametrize(
        ("grounder", "second", "refused"),
        [(lambda: _always_from_one, "y", "[S1]"), (_drifting, "x", "<<20>>")],
        ids=["another_passage", "another_marker"],
    )
    def test_a_marker_that_breaks_the_runs_numbering_is_refused(
        self, grounder, second, refused
    ):
        """A marker names one passage of a run, and a passage keeps its marker."""
        grounder = grounder()
        retriever = _FakeRetriever(answer=lambda query: [Document(query)])
        tool = RAGQueryTool(retriever, top_k=1, grounder=grounder)
        _use(tool, "x")
        assert tool.grounded_context is not None
        held = [(s.marker, s.content) for s in tool.grounded_context.sources]
        with pytest.raises(ToolInvocationError) as caught:
            _use(tool, second)
        assert caught.value.tool_name == tool.name
        message = str(caught.value)
        assert grounder.__name__ in message
        assert f"'{refused}'" in message
        context = tool.grounded_context
        assert context is not None
        assert [(s.marker, s.content) for s in context.sources] == held

    def test_one_marker_for_two_passages_of_one_retrieval_is_refused(self):
        async def one_marker(documents, start_index):
            return marked_block(documents, lambda number: "<<only>>", start_index)

        tool = RAGQueryTool(_FakeRetriever(), grounder=one_marker)
        with pytest.raises(ToolInvocationError, match="'<<only>>'") as caught:
            _use(tool, "q")
        assert caught.value.tool_name == tool.name
        assert tool.grounded_context is None

    def test_the_same_marker_for_the_same_passage_stays_quiet(self):
        retriever = _FakeRetriever(answer=lambda query: [Document(query)])
        tool = RAGQueryTool(retriever, top_k=1, grounder=_always_from_one)
        first = _use(tool, "x")
        assert _use(tool, "x") == first
        context = tool.grounded_context
        assert context is not None
        assert [(s.marker, s.content) for s in context.sources] == [("[S1]", "x")]


class TestParallelCallsShareTheNumbering:
    """A builder that suspends must not let two parallel calls share a number."""

    @staticmethod
    async def _suspending(documents, start_index):
        await asyncio.sleep(0)
        return await _angle_marked(documents, start_index)

    @staticmethod
    def _per_query(query: str) -> list[Document]:
        return [Document(f"{query}-a"), Document(f"{query}-b")]

    def test_parallel_calls_get_distinct_markers(self):
        retriever = _FakeRetriever(answer=self._per_query)
        tool = RAGQueryTool(retriever, grounder=self._suspending)

        async def parallel():
            await asyncio.gather(
                *(
                    tool.acall(RAGQueryInput(query=f"q{n}"), call_context(tool))
                    for n in range(4)
                )
            )

        asyncio.run(parallel())
        context = tool.grounded_context
        assert context is not None
        assert [s.marker for s in context.sources] == [f"<<{n}>>" for n in range(1, 9)]
        by_marker = {s.marker: s.content for s in context.sources}
        assert by_marker == {f"<<{2 * n + 1}>>": f"q{n}-a" for n in range(4)} | {
            f"<<{2 * n + 2}>>": f"q{n}-b" for n in range(4)
        }

    def test_parallel_calls_of_one_search_share_its_markers(self):
        tool = RAGQueryTool(_FakeRetriever(), grounder=self._suspending)

        async def parallel():
            return await asyncio.gather(
                *(
                    tool.acall(RAGQueryInput(query="q"), call_context(tool))
                    for _ in range(4)
                )
            )

        outputs = asyncio.run(parallel())
        assert len({output.render() for output in outputs}) == 1
        context = tool.grounded_context
        assert context is not None
        assert [s.marker for s in context.sources] == ["<<1>>", "<<2>>"]

    def test_builds_in_flight_together_get_disjoint_markers(self):
        """Each build waits for the other to start, so they overlap for certain."""
        starts = []

        async def parallel():
            both_started = asyncio.Event()

            async def waits_for_the_other(documents, start_index):
                starts.append(start_index)
                if len(starts) == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=5.0)
                return await _angle_marked(documents, start_index)

            retriever = _FakeRetriever(answer=self._per_query)
            tool = RAGQueryTool(retriever, grounder=waits_for_the_other)
            await asyncio.gather(
                *(
                    tool.acall(RAGQueryInput(query=query), call_context(tool))
                    for query in ("a", "b")
                )
            )
            return tool.grounded_context

        context = asyncio.run(parallel())
        assert sorted(starts) == [1, 3]
        assert context is not None
        assert sorted(s.marker for s in context.sources) == [
            "<<1>>",
            "<<2>>",
            "<<3>>",
            "<<4>>",
        ]

    def test_a_build_that_straddles_a_run_start_keeps_its_sources_out_of_the_new_run(
        self,
    ):
        """The old run's build ends after the reset, so the new run reads only its own."""

        async def straddle():
            entered, released = asyncio.Event(), asyncio.Event()

            async def holds_the_old_run(documents, start_index):
                if documents[0].page_content.startswith("old"):
                    entered.set()
                    await asyncio.wait_for(released.wait(), timeout=5.0)
                return await _angle_marked(documents, start_index)

            retriever = _FakeRetriever(answer=self._per_query)
            tool = RAGQueryTool(retriever, grounder=holds_the_old_run)
            old = asyncio.create_task(
                tool.acall(RAGQueryInput(query="old"), call_context(tool))
            )
            await asyncio.wait_for(entered.wait(), timeout=5.0)
            await tool.on_run_start(_run_context())
            released.set()
            await asyncio.wait_for(old, timeout=5.0)
            after_the_old_build = tool.grounded_context
            await tool.acall(RAGQueryInput(query="new"), call_context(tool))
            return after_the_old_build, tool.grounded_context

        after_the_old_build, context = asyncio.run(straddle())
        assert after_the_old_build is None
        assert context is not None
        assert [(s.marker, s.content) for s in context.sources] == [
            ("<<1>>", "new-a"),
            ("<<2>>", "new-b"),
        ]

    def test_contended_calls_work_on_each_of_several_event_loops(self):
        retriever = _FakeRetriever(answer=self._per_query)
        tool = RAGQueryTool(retriever, grounder=self._suspending)

        async def parallel():
            await tool.on_run_start(_run_context())
            await asyncio.gather(
                *(
                    tool.acall(RAGQueryInput(query=f"q{n}"), call_context(tool))
                    for n in range(3)
                )
            )

        for _ in range(3):
            asyncio.run(parallel())
            context = tool.grounded_context
            assert context is not None
            assert [s.marker for s in context.sources] == [
                f"<<{n}>>" for n in range(1, 7)
            ]


def test_the_description_names_no_marker_form():
    """A custom grounder picks its own form, so the tool's description names none."""
    assert "[S" not in RAGQueryTool.description
    assert "Each returned passage carries a marker" in RAGQueryTool.description


class TestARetrieverAnswersDocuments:
    @pytest.mark.parametrize("hit", ["bare chunk", 7, None])
    def test_a_hit_of_another_type_is_refused_naming_the_tool(self, hit):
        tool = RAGQueryTool(_FakeRetriever(docs=[Document("fine"), hit]))
        with pytest.raises(ToolInvocationError, match="Document") as caught:
            _use(tool, "q")
        assert caught.value.tool_name == tool.name

    def test_a_refused_answer_numbers_nothing(self):
        tool = RAGQueryTool(_FakeRetriever(docs=["bare chunk"]))
        with pytest.raises(ToolInvocationError):
            _use(tool, "q")
        assert tool.grounded_context is None


class TestTheRunStateCarriesTheNumbering:
    """A later instance that takes back a run's state numbers as the first one goes on to."""

    def test_a_restored_tool_reads_the_markers_and_sources_the_first_reads(self):
        import json

        hits = {
            "q1": [Document("alpha", {"source": "a.md"}), Document("beta")],
            "q2": [Document("gamma"), Document("beta")],
        }
        first = RAGQueryTool(_FakeRetriever(answer=hits.__getitem__))
        _use(first, "q1")
        state = json.loads(json.dumps(asyncio.run(first.run_state())))
        later = RAGQueryTool(_FakeRetriever(answer=hits.__getitem__))
        asyncio.run(later.on_run_start(_run_context()))
        asyncio.run(later.restore_run_state(state))
        assert _use(later, "q2") == _use(first, "q2")
        assert later.grounded_context == first.grounded_context
        assert asyncio.run(later.run_state()) == asyncio.run(first.run_state())

    @pytest.mark.parametrize("state", [None, {"next": "one"}, [1]])
    def test_a_state_it_did_not_write_is_refused_naming_the_tool(self, state):
        tool = RAGQueryTool(_FakeRetriever())
        with pytest.raises(ConfigurationError, match="search_knowledge_base"):
            asyncio.run(tool.restore_run_state(state))
