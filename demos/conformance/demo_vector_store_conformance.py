# <REVIEWED_APPROVED>
# demos/conformance/demo_vector_store_conformance.py
"""
Write your own vector store, prove it with the conformance suite, then search it from an agent.

Overview:
    The demo writes CosineVectorStore, a vector store in plain Python that
    ranks documents by cosine similarity and reads metadata filters through
    fairlib's own check. The vector-store conformance suite
    checks it and prints a line per check. The same class then holds a
    small lab handbook embedded with a sentence-transformers model, answers
    one filtered search, and backs an agent's knowledge-base search tool.

Teaches:
    - AbstractVectorStore: aadd_documents, asimilarity_search, adelete and
        aclear are the four async methods a store implements
    - checked_document_metadata: refuses document metadata that is not scalars
    - checked_embedding_batch and checked_vector_length: refuse an embedder
        answer the store cannot keep or compare
    - checked_metadata_filter and metadata_matches: refuse a filter outside the
        shared vocabulary, and match a document's metadata against it
    - VectorStoreCase and check_conformance: make builds a fresh store from
        the suite's embedder for each check, and every filter rule is checked;
        the report's findings carry each check's status
    - SimpleRetriever and RAGQueryTool: the seams a store is passed to

You will see:
    The suite's checks, each passed, then the passages a search returns with
    no filter and with a filter that leaves out the best hit's topic, then the
    agent's knowledge-base search with the numbered passages it read and its
    answer, which only the handbook holds.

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
from typing import Any, List, Mapping, Optional, Tuple

from fairlib import (
    AbstractEmbedder,
    AbstractVectorStore,
    ChatModel,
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
    check_conformance,
    checked_document_metadata,
    checked_embedding_batch,
    checked_metadata_filter,
    checked_vector_length,
    metadata_matches,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

HANDBOOK = (
    Document(
        "The printer room opens at 0700 on weekdays and at 1000 on Saturdays. "
        "It is closed on Sundays.",
        {"topic": "facilities", "page": 3},
    ),
    Document(
        "Keys to the printer room are signed out from the lab manager, "
        "Austin Smith, in room 2J14.",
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


def cosine(a: List[float], b: List[float]) -> float:
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norms if norms else 0.0


class CosineVectorStore(AbstractVectorStore):
    """Documents and their embeddings in a list, ranked by cosine similarity."""

    def __init__(self, embedder: AbstractEmbedder) -> None:
        self.embedder = embedder
        self.entries: List[Tuple[Document, List[float]]] = []

    async def aadd_documents(self, documents: List[Document]) -> None:
        # Metadata is scalars only. Checking every document first means a call
        # holding a bad one stores nothing.
        checked = [
            Document(d.page_content, checked_document_metadata(d.metadata))
            for d in documents
        ]
        # An embedder's short answer would lose a document, and a vector of
        # another length would cut a comparison short, so fairlib's checks refuse
        # both before anything is kept.
        vectors = checked_embedding_batch(
            await self.embedder.aembed_documents([d.page_content for d in checked]),
            len(checked),
        )
        if checked and self.entries:
            checked_vector_length(vectors[0], len(self.entries[0][1]))
        self.entries.extend(zip(checked, vectors))

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        # The filter is checked before anything is searched, so a filter
        # outside the vocabulary is refused with ConfigurationError even on
        # an empty store.
        checked = checked_metadata_filter(metadata_filter)
        if not query or k < 1 or not self.entries:
            return []
        query_vector = checked_vector_length(
            await self.embedder.aembed_query(query), len(self.entries[0][1])
        )
        scored = [
            (cosine(query_vector, vector), document)
            for document, vector in self.entries
            if metadata_matches(document.metadata, checked)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [document for _, document in scored[:k]]

    async def adelete(self, metadata_filter: Mapping[str, Any]) -> int:
        # required=True refuses None and an empty filter, so a delete always
        # names what it removes.
        checked = checked_metadata_filter(metadata_filter, required=True)
        kept = [
            entry
            for entry in self.entries
            if not metadata_matches(entry[0].metadata, checked)
        ]
        removed = len(self.entries) - len(kept)
        self.entries = kept
        return removed

    async def aclear(self) -> None:
        # The one call that empties the store, documents with no metadata
        # included, since no filter can name them.
        self.entries = []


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
        print(f"  {finding.status.value:{width}} {finding.check}: {finding.detail}")

    print("\nThe handbook in the same store, with a real embedder")
    store = CosineVectorStore(SentenceTransformerEmbedder())
    await store.aadd_documents(list(HANDBOOK))
    search = "Where do I log the filament?"
    # The filter leaves out the facilities pages, the best hit among them.
    for wanted in (None, {"topic": ("computing", "social")}):
        print(f"asimilarity_search({search!r}, k=2, metadata_filter={wanted}):")
        for document in await store.asimilarity_search(
            search, k=2, metadata_filter=wanted
        ):
            meta = document.metadata
            print(f"  page {meta['page']} ({meta['topic']}): {document.page_content}")

    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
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
        max_steps=4,
    )
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    print(f"\nYou: {QUESTION}")
    print(f"Agent: {await agent.arun(QUESTION)}")


if __name__ == "__main__":
    asyncio.run(main())
