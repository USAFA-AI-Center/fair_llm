import abc
from typing import Any

class AbstractPerception(abc.ABC):
    @abc.abstractmethod
    def process_input(self, raw_input: Any, **kwargs) -> Any: ...
    @abc.abstractmethod
    async def aprocess_input(self, raw_input: Any, **kwargs) -> Any: ...