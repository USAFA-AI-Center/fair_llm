from abc import ABC, abstractmethod
from typing import Any, List


class AbstractModelManager(ABC):
    """Interface for managing fine-tuned or custom model configurations."""

    @abstractmethod
    def get_model(self, model_id: str) -> Any:
        pass

    @abstractmethod
    def list_models(self) -> List[str]:
        pass
