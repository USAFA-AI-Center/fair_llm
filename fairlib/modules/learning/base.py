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

# MODULE GOAL: enable the agentic system to adapt and improve over time (fine-tuned model
# integration, feedback-driven learning). The planned design for this module is recorded in
# FAIR_LLM_V1_WORKPLAN.md under task 41, not duplicated here.
