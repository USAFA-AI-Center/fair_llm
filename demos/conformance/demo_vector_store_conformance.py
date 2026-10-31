# <NOT_REVIEWED>
"""
Write your own vector store, prove it with the conformance suite, then search it from an agent.

Overview:
    The demo writes CosineVectorStore, a vector store in plain Python that
    ranks documents by cosine similarity and reads metadata filters the way
    AbstractVectorStore states them. The vector-store conformance suite
    checks it and prints a line per check. The same class then holds a
    small lab handbook embedded with a sentence-transformers model, answers
    one filtered search, and backs an agent's knowledge-base search tool.

Teaches:
    - AbstractVectorStore: add_documents and similarity_search are the two
        methods a store implements
    - checked_metadata_filter: refuses a filter outside the shared vocabulary
        and hands the store plain values to match
    - VectorStoreCase and check_conformance: make builds a fresh store from
        the suite's embedder for each check, and every filter rule is checked;
        the report's findings carry each check's status
    - SimpleRetriever and RAGQueryTool: the seams a store is passed to

You will see:
    The suite's checks, each passed, then the passages a filtered search
    returns, then the agent's knowledge-base search with the numbered
    passages it read and its answer, which only the handbook holds.

Prerequisites:
    - Packages: pip install "fair-llm[local,rag]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/conformance/demo_vector_store_conformance.py
"""

import asyncio
import math
import os
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Tuple

from fairlib import (
    AbstractEmbedder,
    AbstractVectorStore,
    Document,
    HuggingFaceAdapter,
    RAGQueryTool,
    ReActPlanner,
    RoleDefinition,
    SentenceTransformerEmbedder,
    SimpleAgent,
    SimpleRetriever,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    VectorStoreCase,
    WorkingMemory,
    check_conformance,
    checked_metadata_filter,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

HANDBOOK = (
    Document(
        "The printer room opens at 0700 on weekdays and at 1000 on Saturdays. "
        "It is closed on Sundays.",
        {"topic": "facilities", "page": 3},
    ),
    Document(
        "Keys to the printer room are signed out from the lab manager, "
        "Ms. Ortiz, in room 2J14.",
        {"topic": "facilities", "page": 4},
    ),
    Document(
        "Filament spools are logged in the red binder by the printer room door.",
        {"topic": "facilities", "page": 5},
    ),
    Document(
        "GPU jobs longer than four hours go through the job queue, never the "
        "shared terminal.",
        {"topic": "computing", "page": 7},
    ),
    Document(
        "Each cadet project is given one 48 GB GPU for the semester.",
        {"topic": "computing", "page": 8},
    ),
    Document(
        "The coffee fund is three dollars a week, paid to the duty cadet.",
        {"topic": "social", "page": 11},
    ),
)

QUESTION = "When does the printer room open on Saturdays, and who do I get a key from?"


def same_value(actual: Any, wanted: Any) -> bool:
    """One metadata value against one filter value, by the shared vocabulary."""
    if isinstance(actual, Enum):
        actual = actual.value
    # True == 1 in Python, so a bool is kept apart from a number first.
    if (type(actual) is bool) != (type(wanted) is bool):
        return False
    return actual == wanted


def matches(metadata: Mapping[str, Any], checked: Dict[str, Any]) -> bool:
    """Every filter key matches; a tuple is a membership, anything else equality."""
    for key, wanted in checked.items():
        options = wanted if type(wanted) is tuple else (wanted,)
        if not any(same_value(metadata.get(key), option) for option in options):
            return False
    return True


def cosine(a: List[float], b: List[float]) -> float:
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norms if norms else 0.0


class CosineVectorStore(AbstractVectorStore):
    """Documents and their embeddings in a list, ranked by cosine similarity."""

    def __init__(self, embedder: AbstractEmbedder) -> None:
        self.embedder = embedder
        self.entries: List[Tuple[Document, List[float]]] = []

    def add_documents(self, documents: List[Document]) -> None:
        vectors = self.embedder.embed_documents([d.page_content for d in documents])
        self.entries.extend(zip(documents, vectors))

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        # The filter is checked before anything is searched, so a filter
        # outside the vocabulary is refused with ConfigurationError even on
        # an empty store. What comes back holds only str, int, float, bool
        # and tuples of them.
        checked = checked_metadata_filter(metadata_filter)
        query_vector = self.embedder.embed_query(query)
        scored = [
            (cosine(query_vector, vector), document)
            for document, vector in self.entries
            if matches(document.metadata, checked)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [document for _, document in scored[:k]]


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print the search the model wrote and the passages it read back."""
    print(f"  [{event.tool_name}] input: {event.tool_input}")
    print(f"  [{event.tool_name}] observation:")
    for line in (event.observation or "").splitlines():
        print(f"    {line}")


async def main() -> None:
    print("The conformance suite")
    report = await check_conformance(VectorStoreCase(make=CosineVectorStore))
    print(
        f"{report.subject}: {len(report.findings)} checks, "
        f"{len(report.failures)} failed, {len(report.not_observed)} not observed"
    )
    width = max(len(finding.status.value) for finding in report.findings)
    for finding in report.findings:
        line = f"  {finding.status.value:{width}} {finding.check}"
        print(f"{line}: {finding.detail}" if finding.detail else line)

    print("\nThe handbook in the same store, with a real embedder")
    store = CosineVectorStore(SentenceTransformerEmbedder())
    store.add_documents(list(HANDBOOK))
    search = "Where do I log the filament?"
    wanted = {"topic": ("facilities", "computing")}
    print(f"similarity_search({search!r}, k=2, metadata_filter={wanted}):")
    for document in store.similarity_search(search, k=2, metadata_filter=wanted):
        print(f"  page {document.metadata['page']}: {document.page_content}")

    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 256, "do_sample": False}
    )
    registry = ToolRegistry()
    registry.register_tool(RAGQueryTool(SimpleRetriever(store), top_k=3))
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You answer questions about the lab from its handbook. Search the "
        "knowledge base first, then answer from the passages it returns."
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=4,
    )
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    print(f"\nYou: {QUESTION}")
    print(f"Agent: {await agent.arun(QUESTION)}")


if __name__ == "__main__":
    asyncio.run(main())
