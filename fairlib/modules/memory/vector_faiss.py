# <NOT_REVIEWED>
# fairlib/modules/memory/vector_faiss.py

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractEmbedder, AbstractVectorStore
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.persistence import (
    json_document_text,
    read_json_document,
    strict_json_data,
    write_text_atomic,
)
from fairlib.core.types import Document
from fairlib.modules.memory.filters import metadata_matches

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
    (re-ingest the documents).
    """

    def __init__(
        self,
        embedder: AbstractEmbedder,
        index_dir: str = "out/vector_store",
        use_gpu: bool = False,
        normalize: bool = True,
        batch_size: Optional[int] = None,
    ):
        if not _FAISS_AVAILABLE:
            missing_extra_error(
                extra="rag", purpose="FaissVectorStore", package="faiss-cpu"
            )

        self.embedder = embedder
        self.index_dir = index_dir
        self.use_gpu = bool(use_gpu)
        self.normalize = bool(normalize)
        self.batch_size = batch_size

        self._index_path = os.path.join(self.index_dir, "index.faiss")
        self._mapping_path = os.path.join(self.index_dir, "mapping.pkl")
        self._mapping_json_path = os.path.join(self.index_dir, "mapping.json")

        self.index = None  # faiss.Index (wrapped in IndexIDMap)
        self.gpu_index = None  # optional GPU mirror
        self.index_dim: Optional[int] = None
        self.faiss_on_gpu = False

        # Store Document objects in memory
        self._documents: List[Document] = []

    def add_documents(self, documents: List[Document]):
        if not documents:
            return

        embs = self._encode_documents(documents)  # (N, D) float32
        if self.normalize:
            faiss.normalize_L2(embs)

        self._ensure_index(embs.shape[1])
        index = self.index
        if index is None:
            raise ConfigurationError("FAISS index was not created before adding.")
        start_id = len(self._documents)
        ids = np.arange(start_id, start_id + len(documents), dtype="int64")
        index.add_with_ids(embs, ids)

        self._documents.extend(documents)
        self._maybe_refresh_gpu()
        self.persist()

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        fetch_k: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return up to k nearest documents that match metadata_filter.

        The filter is read through checked_metadata_filter first, so one
        outside the vocabulary is refused with ConfigurationError before
        any search; with a filter every stored vector is ranked (or
        fetch_k of them) and the matches are kept in rank order.
        """
        checked = self.checked_metadata_filter(metadata_filter)
        if not query or self.index is None or self.ntotal == 0:
            return []

        q = self._encode_query(query)  # (1, D)
        if self.normalize:
            faiss.normalize_L2(q)

        search_index = (
            self.gpu_index
            if (self.faiss_on_gpu and self.gpu_index is not None)
            else self.index
        )
        if checked:
            search_k = min(fetch_k or self.ntotal, self.ntotal)
        else:
            search_k = min(fetch_k or k, self.ntotal)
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

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        fetch_k: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Document]:
        # Default async behavior is fine, but explicit override is ok too.
        import asyncio

        return await asyncio.to_thread(
            self.similarity_search,
            query,
            k,
            metadata_filter=metadata_filter,
            fetch_k=fetch_k,
            **kwargs,
        )

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def load(self) -> bool:
        """Load index and mapping from disk. Returns True if successful.

        Returns False when the directory holds no index.faiss or no
        mapping.json. A mapping.json written by 0.6.4 that holds NaN loads;
        the next persist refuses that value.

        Raises:
            ConfigurationError: Naming the file, when the directory holds a
                mapping.pkl and no mapping.json (re-ingest the documents),
                or when mapping.json cannot be read or is not an object
                holding a list of str page_contents and a list of dict
                metadatas of the same length.
        """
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
        if len(texts) != len(metas):
            raise ConfigurationError(
                f"{where} holds {len(texts)} page_contents and {len(metas)} "
                "metadatas; they pair one to one."
            )
        return texts, metas

    def persist(self):
        """Persist the CPU index and mapping.json to disk.

        The mapping is strict JSON (an enum member in metadata is written as
        its value); a value JSON does not hold, NaN included, is refused
        with ConfigurationError naming its key path before either file is
        written.
        """
        if self.index is None:
            return
        texts = [d.page_content for d in self._documents]
        # An enum member in caller metadata is written as its value.
        metas = [
            plain_data(d.metadata, copy_leaves=False, expand_dataclasses=False)
            for d in self._documents
        ]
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

    def clear(self):
        """Clear in-memory index/mappings (does not delete files)."""
        self.index = None
        self.gpu_index = None
        self.index_dim = None
        self.faiss_on_gpu = False
        self._documents = []

    def _ensure_index(self, dim: int):
        if self.index is None:
            base = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIDMap(base)
            self.index_dim = dim
            self._maybe_move_to_gpu()
        else:
            if self.index_dim is not None and self.index_dim != dim:
                raise ConfigurationError(
                    f"Embedding dimension mismatch: existing={self.index_dim}, new={dim}"
                )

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

    def _encode_documents(self, documents: List[Document]) -> np.ndarray:
        """Encode Document.page_content to float32 ndarray."""
        texts = [d.page_content for d in documents]
        embs = self.embedder.embed_documents(texts)
        return np.asarray(embs, dtype="float32")

    def _encode_query(self, query: str) -> np.ndarray:
        emb = self.embedder.embed_query(query)
        arr = np.asarray(emb, dtype="float32")
        return arr[None, :] if arr.ndim == 1 else arr.astype("float32", copy=False)
