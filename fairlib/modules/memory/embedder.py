# <NOT_REVIEWED>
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

# Handle Optional Dependency
# This block safely imports the 'sentence_transformers' library. If the library
# is not installed, it sets a flag to False so that importing this module still
# works, and constructing SentenceTransformerEmbedder names the missing extra.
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
    """
    A concrete implementation of AbstractEmbedder that uses the popular
    'sentence-transformers' library to create high-quality text embeddings.

    This class is a wrapper around a SentenceTransformer model, making it
    compatible with the FAIR-LLM framework's memory systems.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the embedder and loads the specified sentence-transformer model.

        Args:
            model_name: The name of the model to use from the Hugging Face Hub.
                        The model will be downloaded automatically on first use.

        Raises:
            ImportError: If the 'sentence-transformers' library is not installed.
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
