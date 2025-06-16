"""
Defines basic data structures used in communication between modules.
"""
from dataclasses import dataclass
from typing import Optional, List, Dict, Union


@dataclass
class Message:
    role: str  # e.g. "user", "assistant", "tool"
    content: Union[str, Dict]  # text or structured content
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None  # name of tool (if applicable)
