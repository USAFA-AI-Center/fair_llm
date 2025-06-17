
from typing import Optional, Union


class Document:
    """Represents a document used in RAG pipelines."""
    def __init__(self, page_content: str, metadata: Optional[dict] = None):
        self.page_content = page_content
        self.metadata = metadata or {}

    def __str__(self):
        return f"Document(content='{self.page_content[:50]}...', metadata={self.metadata})"
