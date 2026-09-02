"""Search provider contract for federated / web search backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple


class SearchProvider(ABC):
    """Interface for a search backend."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def network_egress(self) -> Tuple[Tuple[str, int], ...]:
        pass

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        count: int = 10,
        search_type: str = "general",
        extract_content: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        pass
