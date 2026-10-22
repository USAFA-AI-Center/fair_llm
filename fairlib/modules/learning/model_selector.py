# <NOT_REVIEWED>
from typing import Optional

from fairlib.core.interfaces.model_manager import AbstractModelManager


class ModelSelector:
    """Selects a model id from a model manager by task type."""

    def __init__(self, model_manager: AbstractModelManager):
        self.model_manager = model_manager

    def select_model(
        self, task_type: str = "general", user_id: Optional[str] = None
    ) -> Optional[str]:
        """Return the first model id containing task_type, else the first model or None.

        user_id is accepted for the interface and not used.
        """
        available_models = self.model_manager.list_models()

        for model_id in available_models:
            if task_type in model_id:
                return model_id

        return available_models[0] if available_models else None
