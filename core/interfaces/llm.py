import abc
from typing import Any, List, Dict, Generator, AsyncGenerator
from fair_llm.core.types import Message

class AbstractLanguageModel(abc.ABC):
    @abc.abstractmethod
    def invoke(self, prompt: str, **kwargs: Any) -> str: ...

    @abc.abstractmethod
    async def ainvoke(self, prompt: str, **kwargs: Any) -> str: ...

    @abc.abstractmethod
    def stream(self, prompt: str, **kwargs: Any) -> Generator[str, None, None]: ...

    @abc.abstractmethod
    async def astream(self, prompt: str, **kwargs: Any) -> AsyncGenerator[str, None]: ...

class AbstractChatModel(abc.ABC):
    @abc.abstractmethod
    def invoke(self, messages: List[Message], **kwargs: Any) -> Message: ...

    @abc.abstractmethod
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message: ...

    @abc.abstractmethod
    def stream(self, messages: List[Message], **kwargs: Any) -> Generator[Message, None, None]: ...

    @abc.abstractmethod
    async def astream(self, messages: List[Message], **kwargs: Any) -> AsyncGenerator[Message, None]: ...

    @abc.abstractmethod
    def get_model_capabilities(self) -> Dict[str, Any]: ...