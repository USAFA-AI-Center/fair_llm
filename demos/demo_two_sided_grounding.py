"""Two-sided RAG grounding: cite-only injection, then citation verification.

Before generation, retrieved hits are numbered [S1]..[Sn] and the model is
told to cite only those markers. After generation, CitationVerifier checks
each extracted citation and reports a fabrication rate that excludes
could_not_check outcomes.

Part 1 is deterministic and needs no model or network. Part 2 is optional
live generation; set FAIR_LLM_DEMO_LIVE=1 and FAIR_LLM_DEMO_MODEL to run it.

Run:
    PYTHONPATH=. python demos/demo_two_sided_grounding.py
"""

from __future__ import annotations

import os
from typing import Optional

from fairlib import (
    CitationReport,
    CitationVerifier,
    Document,
    GroundedContextBuilder,
    InMemoryVectorStore,
    SimpleRetriever,
    SourceLookupResult,
    SourceLookupStatus,
)
from fairlib.core.interfaces.grounding import AbstractSourceLookup


class _StaticLookup(AbstractSourceLookup):
    """Demo lookup that never touches the network."""

    def __init__(self, found: frozenset[str]) -> None:
        self._found = found

    def lookup(self, locator: str) -> SourceLookupResult:
        if locator in self._found:
            return SourceLookupResult(status=SourceLookupStatus.FOUND)
        return SourceLookupResult(status=SourceLookupStatus.ABSENT)


def _print_report(title: str, report: CitationReport) -> None:
    rate: Optional[float] = report.fabrication_rate
    rate_text = "None (nothing checkable)" if rate is None else f"{rate:.2f}"
    print(f"\n{title}")
    print(f"  verified={report.verified_count} not_found={report.not_found_count} "
          f"could_not_check={report.could_not_check_count} fabrication_rate={rate_text}")
    for check in report.checks:
        print(f"  - {check.citation!r}: {check.status.value} ({check.reason})")


def demo_deterministic() -> None:
    """Part 1: canned answers against an in-memory store. No GPU, no network."""
    print("=== Part 1: deterministic grounding and citation verification ===")

    store = InMemoryVectorStore()
    store.add_documents(
        [
            Document(
                "FAIR-LLM is Flexible, Agnostic, Interoperable, and Reasoning-focused.",
                {"topic": "principles"},
            ),
            Document(
                "The Model Abstraction Layer lets callers swap LLM providers.",
                {"topic": "mal", "url": "https://example.edu/mal"},
            ),
        ]
    )
    retriever = SimpleRetriever(store)
    hits = retriever.retrieve("What is FAIR-LLM?", top_k=2)
    context = GroundedContextBuilder().build(hits)
    print("Injected prompt block:\n")
    print(context.prompt_block)

    verifier = CitationVerifier()

    faithful = "FAIR-LLM is Flexible and Agnostic [S1]."
    _print_report("Faithful answer citing [S1]", verifier.verify(faithful, context))

    fabricated = "FAIR-LLM was founded on Mars [S99]."
    _print_report("Fabricated marker [S99]", verifier.verify(fabricated, context))

    url_unchecked = "See the MAL writeup [S2]."
    _print_report(
        "Locator present, no lookup configured",
        verifier.verify(url_unchecked, context),
    )

    lookup = _StaticLookup(frozenset({"https://example.edu/mal"}))
    _print_report(
        "Same [S2] cite with a lookup that finds the URL",
        verifier.verify(url_unchecked, context, lookup=lookup),
    )


async def demo_live_generation() -> None:
    """Part 2: optional live model. Skipped unless FAIR_LLM_DEMO_LIVE=1."""
    if os.environ.get("FAIR_LLM_DEMO_LIVE") != "1":
        print("\n=== Part 2 skipped (set FAIR_LLM_DEMO_LIVE=1 to run live generation) ===")
        return

    print("\n=== Part 2: live generation against grounded README-style hits ===")
    from fairlib import HuggingFaceAdapter, Message

    model_name = os.environ.get("FAIR_LLM_DEMO_MODEL", "dolphin3-qwen25-3b")
    context = GroundedContextBuilder().build(
        [
            Document(
                "FAIR-LLM core principles are Flexible, Agnostic, Interoperable, "
                "and Reasoning.",
                {"source": "README.md"},
            ),
        ]
    )
    prompt = (
        context.prompt_block
        + "\n\nQuestion: What are the core principles of FAIR-LLM?\n"
        "Answer with citations."
    )
    llm = HuggingFaceAdapter(model_name)
    answer = await llm.ainvoke([Message(role="user", content=prompt)])
    text = answer.content if hasattr(answer, "content") else str(answer)
    print("Model answer:\n", text)
    report = CitationVerifier().verify(text, context)
    _print_report("Live answer verification", report)


def main() -> None:
    import asyncio

    demo_deterministic()
    asyncio.run(demo_live_generation())


if __name__ == "__main__":
    main()
