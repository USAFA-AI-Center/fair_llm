import abc
from typing import Any, Optional

class AbstractSecurityManager(abc.ABC):
    @abc.abstractmethod
    def sandbox_code_execution(self, code: str, language: str = "python") -> Any: ...
    @abc.abstractmethod
    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any: ...
    @abc.abstractmethod
    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool: ...