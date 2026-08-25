"""
Abstract interface for a Model Manager: the central registry and factory for
the language models available in the framework. It decouples the rest of the
application from how model adapters are instantiated and configured.
"""

import abc
from typing import List, Union

from .llm import AbstractChatModel, AbstractLanguageModel


class AbstractModelManager(abc.ABC):
    """
    An abstract interface for a class that manages access to language models.

    A concrete implementation loads model-specific configuration (API keys,
    model names) and hands out initialized adapter instances on demand.
    """

    @abc.abstractmethod
    def get_model(
        self, model_id: str, model_type: str = "chat"
    ) -> Union[AbstractChatModel, AbstractLanguageModel]:
        """
        Retrieves an initialized instance of a specified language model.

        Args:
            model_id: The unique identifier for the model, e.g. "openai_gpt4"
                      or "local_mistral".
            model_type: "chat" for AbstractChatModel or "text" for
                        AbstractLanguageModel. Defaults to "chat".

        Returns:
            A ready-to-use instance implementing AbstractChatModel or
            AbstractLanguageModel.
        """
        ...

    @abc.abstractmethod
    def list_models(self) -> List[str]:
        """
        Lists the unique identifiers of all available models.

        Returns:
            A list of model_id strings.
        """
        ...
