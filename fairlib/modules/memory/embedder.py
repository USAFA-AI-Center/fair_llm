# fairlib/modules/memory/embedder.py
"""
This module provides a concrete implementation of the AbstractEmbedder interface.

Embedders are responsible for converting text into numerical vectors, which is a
foundational step for semantic search and Retrieval-Augmented Generation (RAG).
This file holds SentenceTransformerEmbedder, which embeds with the
sentence-transformers library (the rag extra).
"""

import asyncio
from typing import TYPE_CHECKING, Any, Callable, List

from fairlib.core.errors import AdapterError, FairlibError
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.core.log import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
else:
    try:
        from sentence_transformers import SentenceTransformer

        SENTENCE_TRANSFORMERS_AVAILABLE = True
    except ImportError:
        SentenceTransformer = None
        SENTENCE_TRANSFORMERS_AVAILABLE = False


class SentenceTransformerEmbedder(AbstractEmbedder):
    """An AbstractEmbedder that turns text into vectors with a sentence-transformers model.

    It needs the rag extra.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Load the named model.

        The model loads here, when the embedder is built. A model missing from
        the local cache is downloaded from the Hugging Face Hub first.

        Args:
            model_name: The model's name on the Hugging Face Hub.

        Raises:
            MissingExtraError: If sentence-transformers is not installed.
        """
        # Before attempting to use the library, check if it was successfully imported.
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                extra="rag",
                purpose="SentenceTransformerEmbedder",
                package="sentence-transformers",
            )

        # Load the specified model from the Hugging Face Hub. This can take time on first run.
        self.model = SentenceTransformer(model_name)
        logger.info(f"SentenceTransformerEmbedder initialized with model: {model_name}")

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed texts into one vector each, off the event loop."""
        if not texts:
            return []
        return await asyncio.to_thread(self._encoded, lambda: self.model.encode(texts))

    async def aembed_query(self, text: str) -> List[float]:
        """Embed one query string into a vector, off the event loop."""
        return await asyncio.to_thread(self._encoded, lambda: self.model.encode(text))

    def _encoded(self, encode: Callable[[], Any]) -> Any:
        """The model's answer as plain lists; its own failure as an AdapterError."""
        try:
            return encode().tolist()
        except FairlibError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"The sentence-transformers model failed: "
                f"{exception_type_name(exc)}: {exception_text(exc)}",
                provider="sentence-transformers",
            ) from exc
