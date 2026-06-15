from abc import ABC, abstractmethod
from typing import Any, List


class AbstractModelManager(ABC):
    """
    Interface for managing fine-tuned model configurations or custom models.
    """

    @abstractmethod
    def get_model(self, model_id: str) -> Any:
        pass

    @abstractmethod
    def list_models(self) -> List[str]:
        pass
