"""Research workflow tools for SimpleAgent-driven deep web research."""

from __future__ import annotations

from urllib.parse import urlparse

from pydantic import BaseModel, Field

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.events import (
    ResearchProviderFailureEvent,
    ResearchSearchFusedEvent,
    ResearchSearchQueryIssuedEvent,
    ResearchSourceAcquiredEvent,
)
from fairlib.core.interfaces.chunking import ChunkingStrategy
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.limits import (
    bounded,
    optional_float,
    optional_str,
    scrub_provider_text,
)
from fairlib.core.types import Document
from fairlib.modules.memory.research_memory import (
    ResearchMemoryStore,
    documents_from_acquired_source,
)
from fairlib.modules.memory.web_ingest import canonicalize_url
from fairlib.modules.research.content_acquisition import ContentAcquisitionRouter
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.evidence_grader import (
    EvidenceGrade,
    EvidenceGrader,
    EvidenceItem,
)
from fairlib.modules.research.federated_search import FederatedSearch
from fairlib.modules.research.query_planner import ResearchPlan
from fairlib.modules.research.source_scoring import domain_from_url

_RETRIEVE_TOP_K = 40


def _retrieve_top_k() -> int:
    return _RETRIEVE_TOP_K


def _index_url(request_url: str, acquired_url: str) -> str:
    """Prefer canonical acquired final URL when same-host and non-empty."""
    seed = canonicalize_url(request_url)
    final = canonicalize_url(acquired_url) if acquired_url else ""
    if not final:
        return seed
    seed_host = (urlparse(seed).hostname or "").lower()
    final_host = (urlparse(final).hostname or "").lower()
    if seed_host and final_host and seed_host == final_host:
        return final
    return seed


class ResearchSearchInput(BaseModel):
    query: str = Field(description="Federated web search query.")


class ResearchAcquireInput(BaseModel):
    url: str
    raw_content: str | None = None
    title: str = ""
    author: str | None = None
    date_published: str | None = None
    source_provider: str = ""
    search_query: str = ""
    quality: dict[str, float] = Field(default_factory=dict)


class ResearchRetrieveInput(BaseModel):
    query: str = Field(description="Original research question for retrieval.")


class ResearchFederatedSearchTool(AbstractTool):
    name = "research_federated_search"
    description = "Run federated web search across configured providers."
    input_schema = ResearchSearchInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    reaches_network = True
    required_capability = "network"

    def __init__(
        self,
        federated: FederatedSearch,
        context: ResearchContext,
        *,
        network_egress: tuple[tuple[str, int], ...] | None = None,
        provider_names: list[str] | None = None,
        event_bus: AbstractEventBus | None = None,
    ) -> None:
        self.federated = federated
        self.context = context
        self.network_egress = network_egress
        self.provider_names = provider_names
        self._event_bus = event_bus

    async def acall(self, tool_input: ResearchSearchInput) -> ToolOutput:
        selected = self.federated.select_providers(self.provider_names)
        self.context.last_search_query = tool_input.query
        if tool_input.query not in self.context.search_queries_run:
            self.context.search_queries_run.append(tool_input.query)
        try:
            plan = self.context.plan
            discovered = await self.federated.search(
                tool_input.query,
                provider_names=self.provider_names,
                extract_content=True,
                freshness_required=bool(
                    self.context.freshness_required
                    or (plan.freshness_required if plan else False)
                ),
                preferred_source_types=(
                    list(plan.preferred_source_types) if plan else None
                ),
                academic_required=bool(plan.academic_required) if plan else False,
                primary_source_required=(
                    bool(plan.primary_source_required) if plan else False
                ),
            )
            if self._event_bus is not None:
                self._event_bus.emit(
                    ResearchSearchQueryIssuedEvent(
                        query=tool_input.query,
                        provider_count=len(selected),
                    )
                )
                self._event_bus.emit(
                    ResearchSearchFusedEvent(
                        query=tool_input.query,
                        result_count=len(discovered),
                    )
                )
        except (
            ToolInvocationError,
            ConfigurationError,
            OSError,
            TimeoutError,
            RuntimeError,
        ) as exc:
            # FederatedSearch all-provider fail / bad config must set
            # PROVIDER_FAILURE or the loop burns budget.
            self.context.stop_reason = "PROVIDER_FAILURE"
            self.context.phase = "finalize"
            safe_detail = bounded(scrub_provider_text(exc), 200)
            if self._event_bus is not None:
                self._event_bus.emit(
                    ResearchProviderFailureEvent(
                        tool_name=self.name,
                        detail=safe_detail,
                    )
                )
            raise ToolInvocationError(
                safe_detail,
                tool_name=self.name,
                raw_output=getattr(exc, "raw_output", None),
            ) from exc
        self.context.network_requests += len(selected)
        self.context.pending_acquire = list(discovered)
        self.context.acquire_index = 0
        self.context.discovered_sources.extend(
            [item.model_dump() for item in discovered]
        )
        self.context.phase = "acquire"
        return TextResult(result=f"discovered {len(discovered)} sources")


class ResearchAcquireIngestTool(AbstractTool):
    name = "research_acquire_ingest"
    description = "Acquire page content and ingest into research memory."
    input_schema = ResearchAcquireInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = True
    required_capability = "network"

    def __init__(
        self,
        acquisition: ContentAcquisitionRouter,
        memory: ResearchMemoryStore,
        context: ResearchContext,
        *,
        chunker: ChunkingStrategy,
        network_egress: tuple[tuple[str, int], ...] | None = None,
        max_chunk_chars: int = 2400,
        event_bus: AbstractEventBus | None = None,
    ) -> None:
        self.acquisition = acquisition
        self.memory = memory
        self.context = context
        self.chunker = chunker
        self.network_egress = network_egress
        self.max_chunk_chars = max_chunk_chars
        self._event_bus = event_bus

    def _record_acquired_source(self, safe_url: str, provider: str) -> None:
        if any(item.get("url") == safe_url for item in self.context.acquired_sources):
            return
        self.context.acquired_sources.append({"url": safe_url, "provider": provider})

    async def acall(self, tool_input: ResearchAcquireInput) -> ToolOutput:
        ctx = tool_input
        attempts = 0
        counted = False
        try:
            acquired = await self.acquisition.acquire(
                ctx.url,
                raw_content=ctx.raw_content,
                title=ctx.title,
                source_provider=ctx.source_provider,
                seed_url=_index_url(ctx.url, "") or ctx.url,
            )
            attempts = acquired.metadata.get("network_attempts")
            if attempts is None:
                attempts = getattr(self.acquisition, "last_network_attempts", None)
            if attempts is None:
                attempts = (
                    0 if acquired.acquisition_provider == "provider_content" else 1
                )
            self.context.network_requests += attempts
            counted = True
            safe_url = _index_url(ctx.url, acquired.url)
            if not self.memory.should_index(safe_url, acquired.markdown):
                self._record_acquired_source(safe_url, acquired.acquisition_provider)
                return TextResult(result="skipped duplicate")
            docs = documents_from_acquired_source(
                url=safe_url,
                text=acquired.markdown,
                query=ctx.search_query or self.context.last_search_query,
                acquisition_provider=acquired.acquisition_provider,
                chunker=self.chunker,
                max_chunk_chars=self.max_chunk_chars,
                title=ctx.title or acquired.title,
                author=ctx.author,
                date_published=ctx.date_published,
                source_provider=ctx.source_provider,
                quality=ctx.quality or None,
            )
            if not docs:
                return TextResult(result=f"skipped empty chunks from {safe_url}")
            run_id = self.context.run_id
            if run_id:
                for doc in docs:
                    doc.metadata["run_id"] = run_id
            self.memory.add_documents(docs)
            self.memory.mark_indexed(safe_url, acquired.markdown)
            self._record_acquired_source(safe_url, acquired.acquisition_provider)
            if self._event_bus is not None:
                self._event_bus.emit(
                    ResearchSourceAcquiredEvent(
                        url=safe_url,
                        provider=acquired.acquisition_provider,
                    )
                )
            self.context.pages_acquired += 1
            domain = domain_from_url(safe_url)
            self.context.domain_counts[domain] = (
                self.context.domain_counts.get(domain, 0) + 1
            )
            return TextResult(result=f"indexed {len(docs)} chunks from {safe_url}")
        except ToolInvocationError as exc:
            if not counted:
                attempts = getattr(self.acquisition, "last_network_attempts", None)
                if attempts is None:
                    attempts = 0 if (ctx.raw_content or "").strip() else 1
                self.context.network_requests += attempts
            if self._event_bus is not None:
                self._event_bus.emit(
                    ResearchProviderFailureEvent(
                        tool_name=self.name,
                        detail=bounded(scrub_provider_text(exc), 200),
                    )
                )
            raise
        except (OSError, TimeoutError) as exc:
            detail = bounded(scrub_provider_text(exc), 200)
            if self._event_bus is not None:
                self._event_bus.emit(
                    ResearchProviderFailureEvent(
                        tool_name=self.name,
                        detail=detail,
                    )
                )
            raise ToolInvocationError(
                detail,
                tool_name=self.name,
            ) from exc


class ResearchRetrieveEvidenceTool(AbstractTool):
    name = "research_retrieve_evidence"
    description = "Retrieve and grade evidence from the research memory."
    input_schema = ResearchRetrieveInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(
        self,
        retriever: AbstractRetriever,
        context: ResearchContext,
        *,
        grader: EvidenceGrader | None = None,
        event_bus: AbstractEventBus | None = None,
    ) -> None:
        self.retriever = retriever
        self.context = context
        self.grader = grader or EvidenceGrader()
        self._event_bus = event_bus

    async def acall(self, tool_input: ResearchRetrieveInput) -> ToolOutput:
        plan = self.context.plan or ResearchPlan(original_query=tool_input.query)
        docs: list[Document] = []
        seen: set[str] = set()
        top_k = _retrieve_top_k()

        async def _take(batch: list[Document]) -> None:
            for doc in batch:
                meta = doc.metadata or {}
                marker = optional_str(meta.get("chunk_id")) or f"anon-{id(doc)}"
                if marker not in seen:
                    seen.add(marker)
                    docs.append(doc)

        if self.context.run_id:
            await _take(
                await self.retriever.aretrieve(
                    tool_input.query,
                    top_k=top_k,
                    metadata_filter={"run_id": self.context.run_id},
                )
            )
            urls = {
                optional_str(item.get("url")) or ""
                for item in self.context.acquired_sources
            }
            urls.discard("")
            if urls:
                await _take(
                    await self.retriever.aretrieve(
                        tool_input.query,
                        top_k=top_k,
                        metadata_filter={"url": urls},
                    )
                )
        else:
            await _take(await self.retriever.aretrieve(tool_input.query, top_k=top_k))
        docs = [doc for doc in docs if _document_in_current_run(doc, self.context)]
        items = docs_to_evidence(docs, plan, self.grader)
        self.context.evidence = merge_evidence_by_chunk_id(self.context.evidence, items)
        self.context.phase = "gap_check"
        return TextResult(result=f"retrieved {len(items)} evidence items")


_GRADE_RANK = {
    EvidenceGrade.IRRELEVANT: 0,
    EvidenceGrade.PARTIALLY_RELEVANT: 1,
    EvidenceGrade.RELEVANT: 2,
}


def _evidence_rank(item: EvidenceItem) -> tuple[int, float]:
    return (_GRADE_RANK.get(item.grade, 0), float(item.relevance_score))


def merge_evidence_by_chunk_id(
    existing: list[EvidenceItem],
    incoming: list[EvidenceItem],
) -> list[EvidenceItem]:
    """Merge retrieve batches by chunk_id; keep higher grade/score on conflict."""
    by_id: dict[str, EvidenceItem] = {}
    order: list[str] = []
    for item in existing + incoming:
        key = item.chunk_id or f"anon-{id(item)}"
        prior = by_id.get(key)
        if prior is None:
            by_id[key] = item
            order.append(key)
            continue
        if _evidence_rank(item) > _evidence_rank(prior):
            by_id[key] = item
    return [by_id[k] for k in order]


def _document_in_current_run(doc: Document, context: ResearchContext) -> bool:
    """Keep chunks stamped for this run, or unstamped URLs this run acquired.

    Foreign run_id values are never admitted, even when the URL is on the
    acquired allowlist. Unscoped retrieve (no run_id, empty acquired) keeps
    the whole store visible.
    """
    if not context.run_id and not context.acquired_sources:
        return True
    meta = doc.metadata or {}
    url = str(meta.get("url") or meta.get("source") or "")
    acquired = {str(item.get("url") or "") for item in context.acquired_sources}
    doc_run = meta.get("run_id")
    if context.run_id:
        if doc_run == context.run_id:
            return True
        if doc_run:
            return False
        return bool(url) and url in acquired
    return bool(url) and url in acquired


def docs_to_evidence(
    docs: list[Document], plan: ResearchPlan, grader: EvidenceGrader
) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for index, doc in enumerate(docs):
        meta = doc.metadata or {}
        raw_quality = meta.get("quality")
        quality = raw_quality if isinstance(raw_quality, dict) else {}
        item = EvidenceItem(
            text=doc.page_content,
            source_url=optional_str(meta.get("url"))
            or optional_str(meta.get("source"))
            or "",
            source_title=optional_str(meta.get("title")) or "",
            relevance_score=optional_float(quality.get("relevance")) or 0.0,
            source_quality_score=optional_float(quality.get("total")) or 0.0,
            retrieved_by=[optional_str(meta.get("search_provider")) or ""],
            chunk_id=optional_str(meta.get("chunk_id"))
            or optional_str(meta.get("id"))
            or f"chunk-{index}",
        )
        items.append(grader.grade(item, questions=plan.sub_questions))
    return items
