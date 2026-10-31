# <NOT_REVIEWED>
"""
Two-sided RAG grounding: cite-only retrieval, then citation verification.

Overview:
    An agent answers two questions with one tool, RAGQueryTool, over a
    two-document knowledge base. On the context side the tool's grounder
    numbers each passage it retrieves [S1]..[Sn] and tells the model to cite
    only those markers. On the answer side the demo extracts the citations
    from each answer and CitationVerifier checks them against the sources
    that run retrieved, asking a link catalog of our own whether each
    source's link still exists. Last, the catalog file goes missing and the
    verifier stops with a typed error instead of guessing.

Teaches:
    - AbstractRetriever: the interface the in-memory knowledge base implements
    - RAGQueryTool(grounder=): the tool numbers its passages with the grounder it is given
    - GroundedContextBuilder: the grounder, built with the bus it reports on
    - GroundingAppliedEvent: the markers the grounder assigned, as each retrieval happens
    - RAGQueryTool.grounded_context: the sources of the latest run, read after arun
    - GroundedContext and GroundedSource: each source's marker, link and text
    - extract_citations: the citations found in an answer, as ExtractedCitation values
    - CitationKind: whether a citation is a marker, a URL or a DOI
    - AbstractSourceLookup: a link catalog of our own that answers with a SourceLookupResult
    - SourceLookupStatus: found, absent, or unavailable when the catalog cannot say
    - CitationVerifier.verify(lookup=): checks each citation and reports a fabrication rate
    - CitationVerificationEvent: the verifier's counts, for any subscriber
    - CitationVerificationError: raised when the lookup itself breaks

You will see:
    For each question, the GroundingAppliedEvent line, the answer, the
    sources with the catalog's answer for each link, the citations extracted
    from the answer, the CitationVerificationEvent line, and the status of
    each citation. Then each answer is verified again once the catalog file is
    gone: one that cites a source raises CitationVerificationError, shown with
    the error that caused it.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/rag/demo_two_sided_grounding.py
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, List, Mapping, Optional
from urllib.parse import urlparse

from fairlib import (
    AbstractRetriever,
    AbstractSourceLookup,
    AgentEventBus,
    CitationKind,
    CitationReport,
    CitationVerificationError,
    CitationVerificationEvent,
    CitationVerifier,
    ConfigurationError,
    Document,
    ExtractedCitation,
    GroundedContext,
    GroundedContextBuilder,
    GroundedSource,
    GroundingAppliedEvent,
    HuggingFaceAdapter,
    RAGQueryTool,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    SourceLookupResult,
    SourceLookupStatus,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    extract_citations,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# The link catalog lives in demos/rag/outputs/; the run removes it at the end.
CATALOG_PATH = Path(__file__).resolve().parent / "outputs" / "link_catalog.json"

KNOWLEDGE_BASE = [
    Document(
        "FAIR-LLM core principles are Flexible, Agnostic, Interoperable, "
        "and Reasoning.",
        {"source": "README.md", "url": "https://example.edu/fair-llm/readme"},
    ),
    Document(
        "The Model Abstraction Layer lets callers swap LLM providers "
        "without rewriting agent code. See https://example.edu/mal",
        {"topic": "mal", "url": "https://example.edu/mal"},
    ),
]

# The pages the catalog knows today. The MAL page has moved, so its old link
# is absent: a source the model may cite honestly whose link no longer exists.
CATALOG = {
    "host": "example.edu",
    "pages": [
        "https://example.edu/fair-llm/readme",
        "https://example.edu/mal-overview",
    ],
}


class InMemoryRetriever(AbstractRetriever):
    """The smallest possible knowledge base: every query returns the same passages.

    A real deployment puts a vector store behind this interface (see
    demo_faiss_rag_from_readme.py); the tool and the verifier do not care.
    """

    def __init__(self, documents: List[Document]) -> None:
        self._documents = documents

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        # supports_metadata_filter stays False on this retriever, and the
        # contract then has it refuse a filter rather than ignore one.
        if metadata_filter is not None:
            raise ConfigurationError("This retriever takes no metadata_filter.")
        return self._documents[: max(top_k, 0)]


class LinkCatalogLookup(AbstractSourceLookup):
    """Answer whether a link exists from a catalog file of known pages.

    The file is read on every lookup, so an update to the catalog is seen at
    once. A link on a host the catalog does not cover is unavailable: the
    catalog cannot say either way. A missing catalog file is not an answer
    at all, so its FileNotFoundError propagates and the verifier stops.
    """

    def __init__(self, catalog_path: Path) -> None:
        self.catalog_path = catalog_path

    def lookup(self, locator: str) -> SourceLookupResult:
        catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        host = urlparse(locator).netloc
        if host != catalog["host"]:
            return SourceLookupResult(
                SourceLookupStatus.UNAVAILABLE,
                f"the catalog covers {catalog['host']} only, not {host or locator}",
            )
        if locator.rstrip("/") in catalog["pages"]:
            return SourceLookupResult(SourceLookupStatus.FOUND, "listed")
        return SourceLookupResult(SourceLookupStatus.ABSENT, "not listed")


def on_grounding_applied(event: GroundingAppliedEvent) -> None:
    print(
        f"\n[GroundingAppliedEvent] source_count={event.source_count} "
        f"markers={', '.join(event.markers)}"
    )


def on_citation_verification(event: CitationVerificationEvent) -> None:
    print(
        f"\n[CitationVerificationEvent] citation_count={event.citation_count} "
        f"verified={event.verified_count} not_found={event.not_found_count} "
        f"could_not_check={event.could_not_check_count} "
        f"source_unreachable={event.source_unreachable_count} "
        f"fabrication_rate={event.fabrication_rate}"
    )


def _print_report(title: str, report: CitationReport) -> None:
    rate: Optional[float] = report.fabrication_rate
    rate_text = "None (nothing checkable)" if rate is None else f"{rate:.2f}"
    print(f"\n{title}")
    print(
        f"  verified={report.verified_count} not_found={report.not_found_count} "
        f"could_not_check={report.could_not_check_count} "
        f"source_unreachable={report.source_unreachable_count} "
        f"fabrication_rate={rate_text}"
    )
    for check in report.checks:
        print(f"  - {check.citation}: {check.status.value} ({check.reason})")


async def main() -> None:
    print("=== Two-sided grounding: agent retrieval + citation verification ===")
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 256, "do_sample": False}
    )

    # One bus carries both sides: the grounder reports each retrieval on it,
    # the verifier reports each check on it, and the agent runs on it.
    bus = AgentEventBus()
    bus.subscribe(GroundingAppliedEvent, on_grounding_applied)
    bus.subscribe(CitationVerificationEvent, on_citation_verification)

    # The agent's anatomy: one RAG tool with its grounder, an executor,
    # memory, and a planner.
    rag_tool = RAGQueryTool(
        InMemoryRetriever(KNOWLEDGE_BASE),
        top_k=2,
        grounder=GroundedContextBuilder(event_bus=bus),
    )
    tool_registry = ToolRegistry()
    tool_registry.register_tool(rag_tool)
    planner = ReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You answer questions about the FAIR-LLM framework. You MUST call the "
        "'search_knowledge_base' tool before answering, and your final answer "
        "must cite the passages it returns using only their [S#] markers."
    )
    # The questions are unrelated, so the agent is stateless: each run starts
    # from an empty memory, and no earlier run's [S1] can be cited by mistake.
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=6,
        stateless=True,
        events=bus,
    )

    # The answer side: a verifier on the same bus, and the link catalog it asks.
    verifier = CitationVerifier(event_bus=bus)
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_text(json.dumps(CATALOG, indent=2), encoding="utf-8")
    lookup = LinkCatalogLookup(CATALOG_PATH)

    questions = [
        "What are the core principles of FAIR-LLM?",
        "What does the Model Abstraction Layer let callers do?",
    ]
    # Each run's answer and the sources it was grounded in, kept for the last step.
    runs: list[tuple[str, GroundedContext]] = []
    for question in questions:
        print(f"\nYou: {question}")
        answer = await agent.arun(question)
        print(f"\nAgent: {answer}")

        # The tool keeps the sources it handed the model during this run,
        # readable until the next run starts, so the verifier checks the
        # answer against exactly those.
        context = rag_tool.grounded_context
        if context is None:
            print("\nThe agent answered without calling the tool; nothing to verify.")
            continue
        print("\nSources the tool retrieved in this run, with the catalog's answer:")
        sources: tuple[GroundedSource, ...] = context.sources
        for source in sources:
            print(f"  {source.marker} {source.content}")
            if source.locator is None:
                print("       link: none")
                continue
            found: SourceLookupResult = lookup.lookup(source.locator)
            print(
                f"       link: {source.locator} -> {found.status.value} "
                f"({found.detail})"
            )

        print("\nCitations extracted from the answer:")
        citations: tuple[ExtractedCitation, ...] = extract_citations(answer)
        if not citations:
            print("  none")
        for citation in citations:
            if citation.kind is CitationKind.MARKER:
                print(f"  marker {citation.text} -> source {citation.marker_index}")
            else:
                print(f"  {citation.kind.value} {citation.locator}")

        report = verifier.verify(answer, context, lookup=lookup)
        _print_report("Citation verification", report)
        runs.append((answer, context))

    # A lookup that cannot answer returns unavailable, which the report counts
    # as could_not_check. A lookup that raises has broken, and the verifier
    # stops with CitationVerificationError rather than guess.
    print("\n=== The link catalog file goes missing ===")
    CATALOG_PATH.unlink()
    for answer, context in runs:
        print(f"\nVerifying again: {answer}")
        try:
            verifier.verify(answer, context, lookup=lookup)
        except CitationVerificationError as error:
            print(f"CitationVerificationError: {error}")
            cause = error.__cause__
            print(f"  caused by {type(cause).__name__}: {cause}")
        else:
            print("No lookup ran: the answer cites no source.")


if __name__ == "__main__":
    asyncio.run(main())
