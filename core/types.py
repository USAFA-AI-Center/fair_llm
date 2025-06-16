
from typing import Optional, Union

class Message:
    """Represents a message in a conversation."""
    def __init__(self, role: str, content: Union[str, dict], tool_calls: Optional[list] = None,
                 tool_call_id: Optional[str] = None, name: Optional[str] = None):
        self.role = role
        self.content = content
        self.tool_calls = tool_calls
        self.tool_call_id = tool_call_id
        self.name = name

    def __str__(self):
        return f"Message(role='{self.role}', content='{str(self.content)[:50]}...')"

class Document:
    """Represents a document used in RAG pipelines."""
    def __init__(self, page_content: str, metadata: Optional[dict] = None):
        self.page_content = page_content
        self.metadata = metadata or {}

    def __str__(self):
        return f"Document(content='{self.page_content[:50]}...', metadata={self.metadata})"
