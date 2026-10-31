# <NOT_REVIEWED>
# fairlib/modules/memory/vector_faiss.py

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, cast

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.limits import exact_isinstance, exception_text
from fairlib.core.metadata_filter import (
    checked_document_metadata,
    checked_metadata_filter,
    metadata_matches,
)
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.persistence import (
    json_document_text,
    read_json_document,
    strict_json_data,
    write_text_atomic,
)
from fairlib.core.types import Document
from fairlib.core.vector_checks import checked_embedding_batch, checked_vector_length

try:
    import numpy as np
except ImportError:
    missing_extra_error(extra="rag", purpose="FaissVectorStore", package="numpy")

if TYPE_CHECKING:
    import faiss

    _FAISS_AVAILABLE = True
else:
    try:
        import faiss

        try:
            faiss.omp_set_num_threads(os.cpu_count() or 1)
        except Exception:
            pass
        _FAISS_AVAILABLE = True
    except ImportError:
        _FAISS_AVAILABLE = False

# torch is read only to ask whether a CUDA device is present.
try:
    import torch

    _TORCH_AVAILABLE = True
except Exception:
    torch = None
    _TORCH_AVAILABLE = False


class FaissVectorStore(AbstractVectorStore):
    """
    FAISS-backed vector store that stores and returns Document objects.

    An index directory holds index.faiss (faiss.write_index) and
    mapping.json, the documents' text and metadata as strict JSON, written
    atomically with the mode a plain write gives, the mode of index.faiss
    beside it. The directory is trusted input: faiss.read_index parses
    index.faiss as a binary file. No pickle is read or written; a directory
    holding only a mapping.pkl, from a fair-llm older than 0.5.0, is refused
    (re-ingest the documents). load, persist and aclear do their disk work off the
    event loop under the store's lock, so a search never meets a half-loaded index.
    """

    def __init__(
        self,
        embedder: AbstractEmbedder,
        index_dir: str = "out/vector_store",
        use_gpu: bool = False,
        normalize: bool = True,
    ):
        if not _FAISS_AVAILABLE:
            missing_extra_error(
                extra="rag", purpose="FaissVectorStore", package="faiss-cpu"
            )

        self.embedder = embedder
        self.index_dir = index_dir
        self.use_gpu = bool(use_gpu)
        self.normalize = bool(normalize)

        self._index_path = os.path.join(self.index_dir, "index.faiss")
        self._mapping_path = os.path.join(self.index_dir, "mapping.pkl")
        self._mapping_json_path = os.path.join(self.index_dir, "mapping.json")

        self.index = None  # faiss.Index (wrapped in IndexIDMap)
        self.gpu_index = None  # optional GPU mirror
        self.index_dim: Optional[int] = None
        self.faiss_on_gpu = False

        # Store Document objects in memory
        self._documents: List[Document] = []
        # FAISS does not guard an index against a search during an add, and
        # the calls run on worker threads.
        self._lock = threading.Lock()

    async def aadd_documents(self, documents: List[Document]) -> None:
        """Embed documents, add them to the index and persist it, off the event loop."""
        checked = [
            Document(doc.page_content, checked_document_metadata(doc.metadata))
            for doc in documents
        ]
        if not checked:
            return
        embeddings = checked_embedding_batch(
            await self.embedder.aembed_documents([doc.page_content for doc in checked]),
            len(checked),
        )
        await asyncio.to_thread(self._add, checked, embeddings)

    def _add(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        embs = _embedder_array(embeddings)  # (N, D)
        if embs.ndim != 2:
            raise ConfigurationError(
                f"The embedder answered shape {embs.shape} for {len(documents)} "
                "documents; a vector holds numbers."
            )
        if self.normalize:
            faiss.normalize_L2(embs)
        with self._lock:
            checked_vector_length(embeddings[0], self.index_dim)
            self._ensure_index(embs.shape[1])
            index = self.index
            if index is None:
                raise ConfigurationError("FAISS index was not created before adding.")
            start_id = len(self._documents)
            ids = np.arange(start_id, start_id + len(documents), dtype="int64")
            index.add_with_ids(embs, ids)

            self._documents.extend(documents)
            self._maybe_refresh_gpu()
            self._persist()

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        """Return up to k nearest documents that match metadata_filter.

        The filter is read through checked_metadata_filter first, so one
        outside the vocabulary is refused with ConfigurationError before
        any search; with a filter every stored vector is ranked and the
        matches are kept in rank order.
        """
        checked = checked_metadata_filter(metadata_filter)
        if not query or k < 1 or self.ntotal == 0:
            return []
        embedding = await self.embedder.aembed_query(query)
        return await asyncio.to_thread(self._search, embedding, k, checked)

    def _search(
        self, embedding: List[float], k: int, checked: Mapping[str, Any]
    ) -> List[Document]:
        q = _query_array(embedding)  # (1, D)
        if self.normalize:
            faiss.normalize_L2(q)
        with self._lock:
            search_index = (
                self.gpu_index
                if (self.faiss_on_gpu and self.gpu_index is not None)
                else self.index
            )
            if search_index is None or self.ntotal == 0:
                return []
            checked_vector_length(embedding, search_index.d)
            search_k = self.ntotal if checked else min(k, self.ntotal)
            _, indices = search_index.search(q, search_k)

            hits: List[Document] = []
            for idx in indices[0]:
                if 0 <= idx < len(self._documents):
                    doc = self._documents[idx]
                    if metadata_matches(doc.metadata, checked):
                        hits.append(doc)
                        if len(hits) >= k:
                            break
            return hits

    async def adelete(self, metadata_filter: Mapping[str, Any]) -> int:
        """Remove every document matching metadata_filter and return how many.

        The index and mapping.json are rewritten off the event loop, and
        each document keeps the id its new place gives it.
        """
        checked = checked_metadata_filter(metadata_filter, required=True)
        return await asyncio.to_thread(self._delete, checked)

    def _delete(self, checked: Mapping[str, Any]) -> int:
        with self._lock:
            kept = [
                place
                for place, doc in enumerate(self._documents)
                if not metadata_matches(doc.metadata, checked)
            ]
            removed = len(self._documents) - len(kept)
            index = self.index
            if not removed or index is None:
                return 0
            # The flat index under the IndexIDMap, which its stub does not name.
            flat = cast(Any, index).index
            vectors = flat.reconstruct_n(0, index.ntotal)
            rebuilt = faiss.IndexIDMap(faiss.IndexFlatIP(index.d))
            if kept:
                rebuilt.add_with_ids(vectors[kept], np.arange(len(kept), dtype="int64"))
            self.index = rebuilt
            self._documents = [self._documents[place] for place in kept]
            self._maybe_move_to_gpu()
            self._persist()
            return removed

    async def aclear(self) -> None:
        """Remove every document, and index.faiss and mapping.json with them.

        A later load finds nothing to bring back. The store takes documents
        afterwards, of any vector length.
        """
        await asyncio.to_thread(self._clear)

    def _clear(self) -> None:
        with self._lock:
            self.index = None
            self.gpu_index = None
            self.index_dim = None
            self.faiss_on_gpu = False
            self._documents = []
            Path(self._index_path).unlink(missing_ok=True)
            Path(self._mapping_json_path).unlink(missing_ok=True)

    @property
    def ntotal(self) -> int:
        index = self.index
        return int(index.ntotal) if index is not None else 0

    async def load(self) -> bool:
        """Load index and mapping from disk. Returns True if successful.

        Returns False when the directory holds no index.faiss or no
        mapping.json.

        Raises:
            ConfigurationError: Naming the file, when the directory holds a
                mapping.pkl and no mapping.json (re-ingest the documents),
                or when mapping.json cannot be read or is not an object
                holding a list of str page_contents and a list of metadatas
                of the same length, each a dict of scalars.
        """
        return await asyncio.to_thread(self._load)

    def _load(self) -> bool:
        with self._lock:
            has_json_mapping = os.path.exists(self._mapping_json_path)
            if not has_json_mapping and os.path.exists(self._mapping_path):
                raise ConfigurationError(
                    f"{self._mapping_path} is a pickled mapping, which fairlib does "
                    "not read; re-ingest the documents to write mapping.json."
                )
            if not (os.path.exists(self._index_path) and has_json_mapping):
                return False

            data = read_json_document(self._mapping_json_path, what="FAISS mapping")
            texts, metas = self._checked_mapping(data)
            cpu_index = faiss.read_index(self._index_path)
            self.index = cpu_index
            self.index_dim = cpu_index.d
            self._documents = [Document(t, m) for t, m in zip(texts, metas)]

            self._maybe_move_to_gpu()
            return True

    def _checked_mapping(self, data: Any) -> tuple[List[str], List[Dict[str, Any]]]:
        """The page contents and metadatas of a mapping document, or a refusal naming the file."""
        where = f"FAISS mapping {self._mapping_json_path}"
        if not exact_isinstance(data, dict):
            raise ConfigurationError(f"{where} is not a JSON object.")
        texts = data.get("page_contents")
        metas = data.get("metadatas")
        if not exact_isinstance(texts, list) or not all(
            exact_isinstance(text, str) for text in texts
        ):
            raise ConfigurationError(f"{where}: page_contents is not a list of str.")
        if not exact_isinstance(metas, list) or not all(
            exact_isinstance(meta, dict) for meta in metas
        ):
            raise ConfigurationError(f"{where}: metadatas is not a list of objects.")
        for meta in metas:
            try:
                checked_document_metadata(meta)
            except ConfigurationError as exc:
                raise ConfigurationError(f"{where}: {exc}") from exc
        if len(texts) != len(metas):
            raise ConfigurationError(
                f"{where} holds {len(texts)} page_contents and {len(metas)} "
                "metadatas; they pair one to one."
            )
        return texts, metas

    async def persist(self) -> None:
        """Persist the CPU index and mapping.json to disk.

        The mapping is strict JSON, and every metadata value in it is a scalar.
        """
        await asyncio.to_thread(self._persist_under_lock)

    def _persist_under_lock(self) -> None:
        with self._lock:
            self._persist()

    def _persist(self) -> None:
        if self.index is None:
            return
        texts = [d.page_content for d in self._documents]
        metas = [d.metadata for d in self._documents]
        payload = {
            "version": 1,
            "page_contents": texts,
            "metadatas": metas,
            "dim": self.index_dim,
        }
        text = json_document_text(strict_json_data(payload, what="FAISS mapping"))
        os.makedirs(self.index_dir, exist_ok=True)
        faiss.write_index(self.index, self._index_path)
        # The mode a plain write gives, as index.faiss beside it has.
        write_text_atomic(self._mapping_json_path, text, mode=0o666)

    def _ensure_index(self, dim: int):
        if self.index is None:
            base = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIDMap(base)
            self.index_dim = dim
            self._maybe_move_to_gpu()

    def _maybe_move_to_gpu(self):
        """Create/refresh a GPU mirror if requested and available."""
        if not self.use_gpu or self.index is None:
            self.faiss_on_gpu = False
            self.gpu_index = None
            return
        if not _TORCH_AVAILABLE or torch is None or not torch.cuda.is_available():
            self.faiss_on_gpu = False
            self.gpu_index = None
            return
        try:
            res = faiss.StandardGpuResources()
            self.gpu_index = faiss.index_cpu_to_gpu(res, 0, self.index)
            self.faiss_on_gpu = True
        except Exception:
            self.faiss_on_gpu = False
            self.gpu_index = None

    def _maybe_refresh_gpu(self):
        """Re-create GPU mirror from CPU after updates."""
        if self.faiss_on_gpu and self.index is not None:
            self._maybe_move_to_gpu()


def _embedder_array(answer: object) -> np.ndarray:
    """What an embedder answered as a float32 array, or a refusal of what is no number."""
    try:
        return np.asarray(answer, dtype="float32")
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "The embedder answered something that is not vectors of numbers: "
            f"{exception_text(exc)}"
        ) from exc


def _query_array(embedding: List[float]) -> np.ndarray:
    """A query vector as the (1, D) float32 array a FAISS search takes."""
    arr = _embedder_array(embedding)
    if arr.ndim != 1:
        raise ConfigurationError(
            f"The embedder answered a query of shape {arr.shape}; a query is one "
            "vector."
        )
    return arr[None, :]
