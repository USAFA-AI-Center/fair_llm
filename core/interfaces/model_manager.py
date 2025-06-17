import abc
from typing import List, Union
from core.interfaces.llm import AbstractChatModel, AbstractLanguageModel

class AbstractModelManager(abc.ABC):
    @abc.abstractmethod
    def get_model(self, model_id: str, model_type: str = "chat") -> Union[AbstractChatModel, AbstractLanguageModel]: ...
    @abc.abstractmethod
    def list_models(self) -> List[str]: ...