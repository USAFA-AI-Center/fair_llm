"""Qdrant-backed vector store with dense and sparse named vectors.

Sparse vectors store term frequencies only. Collection-managed IDF is
enabled via SparseVectorParams(modifier=Modifier.IDF).
"""

from __future__ import annotations

import uuid
from typing import Any, List, Mapping, Optional
from uuid import UUID

from fairlib.core.errors import ConfigurationError
from fairlib.core.events import (
    ResearchDenseCandidatesEvent,
    ResearchRRFCompletedEvent,
    ResearchSparseCandidatesEvent,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.limits import bounded, exact_isinstance, exception_text
from fairlib.core.log import get_logger
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.types import Document
from fairlib.modules.memory.filters import metadata_matches
from fairlib.modules.memory.sparse_encoder import SparseTermEncoder

logger = get_logger(__name__)

_POINT_NS = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _wrap_qdrant_client_error(exc: BaseException) -> ConfigurationError:
    """Map qdrant-client / URL parse failures to ConfigurationError."""
    return ConfigurationError(
        f"Qdrant client error: {bounded(exception_text(exc), 500)}"
    )


def _is_qdrant_boundary_error(exc: BaseException) -> bool:
    if exact_isinstance(exc, ValueError):
        return True
    try:
        from qdrant_client.http.exceptions import ApiException
    except ImportError:
        return False
    return exact_isinstance(exc, ApiException)


def _sparse_to_qdrant(sparse: dict[int, float]):
    from qdrant_client.models import SparseVector

    if not sparse:
        return SparseVector(indices=[], values=[])
    indices = sorted(sparse.keys())
    return SparseVector(indices=indices, values=[sparse[i] for i in indices])


def _candidate_limit(k: int, metadata_filter: Optional[Mapping[str, Any]]) -> int:
    if metadata_filter:
        return max(k * 50, 200)
    return max(k * 5, k)


def _point_id_for_doc(doc: Document) -> str:
    """Deterministic point id from chunk_id metadata, else random UUID."""
    chunk_id = (doc.metadata or {}).get("chunk_id")
    if isinstance(chunk_id, str) and chunk_id:
        return str(uuid.uuid5(_POINT_NS, chunk_id))
    return str(uuid.uuid4())


class QdrantVectorStore(AbstractVectorStore):
    """Vector store using Qdrant dense+sparse named vectors."""

    supports_hybrid_search = True

    def __init__(
        self,
        embedder,
        *,
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        collection_name: str = "fair_llm_web_rag",
        sparse_encoder: SparseTermEncoder | None = None,
        client=None,
        event_bus: AbstractEventBus | None = None,
    ) -> None:
        self.embedder = embedder
        self.collection_name = collection_name
        self.sparse_encoder = sparse_encoder or SparseTermEncoder()
        self._id_to_doc: dict[str, Document] = {}
        self._event_bus = event_bus
        if client is not None:
            self.client = client
        else:
            try:
                from qdrant_client import QdrantClient
                from qdrant_client.models import (
                    Distance,
                    Modifier,
                    SparseVectorParams,
                    VectorParams,
                )
            except ImportError:
                missing_extra_error(
                    purpose="Qdrant vector store",
                    package="qdrant-client",
                    extra="rag-qdrant",
                )
            dim = len(embedder.embed_query("dimension probe"))
            try:
                self.client = QdrantClient(url=url, api_key=api_key or None)
                if not self.client.collection_exists(self.collection_name):
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config={
                            "dense": VectorParams(size=dim, distance=Distance.COSINE)
                        },
                        sparse_vectors_config={
                            "sparse": SparseVectorParams(modifier=Modifier.IDF)
                        },
                    )
            except Exception as exc:
                if _is_qdrant_boundary_error(exc):
                    raise _wrap_qdrant_client_error(exc) from exc
                raise

    def add_documents(self, documents: list[Document]) -> None:
        if not documents:
            return
        from qdrant_client.models import PointStruct

        texts = [doc.page_content for doc in documents]
        dense_vectors = self.embedder.embed_documents(texts)
        points = []
        for doc, dense in zip(documents, dense_vectors):
            point_id = _point_id_for_doc(doc)
            self._id_to_doc[point_id] = doc
            sparse = self.sparse_encoder.encode_document(doc.page_content)
            payload = dict(doc.metadata or {})
            payload["page_content"] = doc.page_content
            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense,
                        "sparse": _sparse_to_qdrant(sparse),
                    },
                    payload=payload,
                )
            )
        try:
            self.client.upsert(collection_name=self.collection_name, points=points)
        except Exception as exc:
            if _is_qdrant_boundary_error(exc):
                raise _wrap_qdrant_client_error(exc) from exc
            raise
        logger.info(
            "Added %d documents to Qdrant collection %s",
            len(documents),
            self.collection_name,
        )

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        dense = self.embedder.embed_query(query)
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=dense,
                using="dense",
                limit=_candidate_limit(k, metadata_filter),
                with_payload=True,
            )
        except Exception as exc:
            if _is_qdrant_boundary_error(exc):
                raise _wrap_qdrant_client_error(exc) from exc
            raise
        docs = [
            _payload_to_document(point.payload, str(point.id), self._id_to_doc)
            for point in response.points
        ]
        if metadata_filter:
            docs = [d for d in docs if metadata_matches(d.metadata, metadata_filter)]
        return docs[:k]

    def hybrid_search(
        self,
        query: str,
        *,
        dense_k: int = 50,
        sparse_k: int = 50,
        fused_k: int = 40,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        from fairlib.modules.memory.retrieval_fusion import reciprocal_rank_fusion

        dense = self.embedder.embed_query(query)
        sparse = self.sparse_encoder.encode_query(query)
        dense_k = _candidate_limit(dense_k, metadata_filter)
        sparse_k = _candidate_limit(sparse_k, metadata_filter)
        try:
            dense_resp = self.client.query_points(
                collection_name=self.collection_name,
                query=dense,
                using="dense",
                limit=dense_k,
                with_payload=True,
            )
            sparse_resp = self.client.query_points(
                collection_name=self.collection_name,
                query=_sparse_to_qdrant(sparse),
                using="sparse",
                limit=sparse_k,
                with_payload=True,
            )
        except Exception as exc:
            if _is_qdrant_boundary_error(exc):
                raise _wrap_qdrant_client_error(exc) from exc
            raise
        dense_ids = [str(p.id) for p in dense_resp.points]
        sparse_ids = [str(p.id) for p in sparse_resp.points]
        if self._event_bus is not None:
            self._event_bus.emit(
                ResearchDenseCandidatesEvent(
                    query=query, candidate_ids=tuple(dense_ids)
                )
            )
            self._event_bus.emit(
                ResearchSparseCandidatesEvent(
                    query=query, candidate_ids=tuple(sparse_ids)
                )
            )
        fused_ids = reciprocal_rank_fusion(
            [dense_ids, sparse_ids],
            weights=[dense_weight, sparse_weight],
        )
        id_set = set(dense_ids + sparse_ids)
        by_id = {
            str(p.id): p
            for p in dense_resp.points + sparse_resp.points
            if str(p.id) in id_set
        }
        # Filter before fused_k truncate so metadata matches can fill the window.
        docs: List[Document] = []
        kept_ids: list[str] = []
        for point_id in fused_ids:
            point = by_id.get(point_id)
            if point is None:
                continue
            doc = _payload_to_document(point.payload, point_id, self._id_to_doc)
            if metadata_filter and not metadata_matches(doc.metadata, metadata_filter):
                continue
            docs.append(doc)
            kept_ids.append(point_id)
            if len(docs) >= fused_k:
                break
        if self._event_bus is not None:
            self._event_bus.emit(
                ResearchRRFCompletedEvent(query=query, fused_ids=tuple(kept_ids))
            )
        return docs


def _payload_to_document(
    payload: dict, point_id: str, cache: dict[str, Document]
) -> Document:
    if point_id in cache:
        return cache[point_id]
    content = payload.get("page_content") or ""
    metadata = {k: v for k, v in payload.items() if k != "page_content"}
    doc = Document(page_content=content, metadata=metadata)
    cache[point_id] = doc
    return doc
