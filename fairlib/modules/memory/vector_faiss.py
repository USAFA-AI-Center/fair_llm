# fairlib/modules/memory/vector_faiss.py

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, List, Mapping, Optional

import numpy as np

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractEmbedder, AbstractVectorStore
from fairlib.core.types import Document
from fairlib.modules.memory.filters import metadata_matches

try:
    import faiss

    try:
        faiss.omp_set_num_threads(os.cpu_count() or 1)
    except Exception:
        pass
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False

try:
    import torch

    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False


class FaissVectorStore(AbstractVectorStore):
    """
    FAISS-backed vector store that stores and returns Document objects.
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
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                extra="rag", purpose="FaissVectorStore", package="faiss-cpu"
            )

        self.embedder = embedder
        self.index_dir = index_dir
        self.use_gpu = bool(use_gpu)
        self.normalize = bool(normalize)
        self.batch_size = batch_size

        self._index_path = os.path.join(self.index_dir, "index.faiss")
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
        start_id = len(self._documents)
        ids = np.arange(start_id, start_id + len(documents), dtype="int64")
        self.index.add_with_ids(embs, ids)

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
        if metadata_filter:
            search_k = min(fetch_k or self.ntotal, self.ntotal)
        else:
            search_k = min(fetch_k or k, self.ntotal)
        _, indices = search_index.search(q, search_k)

        hits: List[Document] = []
        for idx in indices[0]:
            if 0 <= idx < len(self._documents):
                doc = self._documents[idx]
                if metadata_matches(doc.metadata, metadata_filter):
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
        """Load index and mapping from disk. Returns True if successful."""
        has_index = os.path.exists(self._index_path)
        has_json_mapping = os.path.exists(self._mapping_json_path)
        if has_index and not has_json_mapping:
            raise ConfigurationError(
                "FAISS index found without mapping.json; mapping.pkl is no "
                "longer read. Re-ingest the corpus to rebuild a JSON mapping."
            )
        if not (has_index and has_json_mapping):
            return False

        with open(self._mapping_json_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ConfigurationError(
                    "FAISS mapping.json is not valid JSON"
                ) from exc
        if not isinstance(data, dict):
            raise ConfigurationError("FAISS mapping.json must be a JSON object")
        texts = data.get("page_contents", [])
        metas = data.get("metadatas")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ConfigurationError(
                "FAISS mapping.json page_contents must be a list of strings"
            )
        if metas is None:
            metas = [{} for _ in texts]
        if not isinstance(metas, list) or len(metas) != len(texts):
            raise ConfigurationError(
                "FAISS mapping.json metadatas must be a list matching page_contents"
            )
        if not all(isinstance(item, dict) for item in metas):
            raise ConfigurationError(
                "FAISS mapping.json metadatas must be a list of objects"
            )

        cpu_index = faiss.read_index(self._index_path)
        if int(cpu_index.ntotal) != len(texts):
            raise ConfigurationError("FAISS index size does not match mapping.json")
        self.index = cpu_index
        self.index_dim = cpu_index.d

        self._documents = [Document(t, m) for t, m in zip(texts, metas)]

        if self.index_dim is None:
            self.index_dim = data.get("dim")

        self._maybe_move_to_gpu()
        return True

    def persist(self):
        """Persist CPU index and mappings to disk."""
        if self.index is None:
            return
        os.makedirs(self.index_dir, exist_ok=True)

        texts = [d.page_content for d in self._documents]
        metas = [d.metadata for d in self._documents]
        payload = {
            "version": 1,
            "page_contents": texts,
            "metadatas": metas,
            "dim": self.index_dim,
        }
        # Exclusive tmps: a planted mapping.json.tmp symlink is never opened.
        # Mapping dump finishes before the live index is replaced so a dump
        # failure leaves the previous on-disk pair loadable.
        fd, tmp_mapping = tempfile.mkstemp(
            prefix="mapping.", suffix=".json", dir=self.index_dir
        )
        tmp_index = None
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            fd_idx, tmp_index = tempfile.mkstemp(
                prefix="index.", suffix=".faiss", dir=self.index_dir
            )
            os.close(fd_idx)
            faiss.write_index(self.index, tmp_index)
            os.replace(tmp_mapping, self._mapping_json_path)
            tmp_mapping = None
            os.replace(tmp_index, self._index_path)
            tmp_index = None
        finally:
            for leftover in (tmp_mapping, tmp_index):
                if leftover:
                    try:
                        os.unlink(leftover)
                    except OSError:
                        pass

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
        if not self.use_gpu:
            self.faiss_on_gpu = False
            self.gpu_index = None
            return
        if not _TORCH_AVAILABLE or not torch.cuda.is_available():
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
