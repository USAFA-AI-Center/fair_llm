import abc
from typing import Any, List, Dict, Union, Generator, AsyncGenerator
from .types import Message

class AbstractLanguageModel(abc.ABC):
    @abc.abstractmethod
    def invoke(self, prompt: str, **kwargs: Any) -> str: pass

    @abc.abstractmethod
    async def ainvoke(self, prompt: str, **kwargs: Any) -> str: pass

    @abc.abstractmethod
    def stream(self, prompt: str, **kwargs: Any) -> Generator[str, None, None]: pass

    @abc.abstractmethod
    async def astream(self, prompt: str, **kwargs: Any) -> AsyncGenerator[str, None]: pass

class AbstractChatModel(abc.ABC):
    @abc.abstractmethod
    def invoke(self, messages: List[Message], **kwargs: Any) -> Message: pass

    @abc.abstractmethod
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message: pass

    @abc.abstractmethod
    def stream(self, messages: List[Message], **kwargs: Any) -> Generator[Message, None, None]: pass

    @abc.abstractmethod
    async def astream(self, messages: List[Message], **kwargs: Any) -> AsyncGenerator[Message, None]: pass

    @abc.abstractmethod
    def get_model_capabilities(self) -> Dict[str, Any]: pass
