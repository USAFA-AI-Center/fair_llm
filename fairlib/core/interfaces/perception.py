# <NOT_REVIEWED>
"""
Abstract interface for an agent's Perception system: the stage that takes raw
input from the environment and turns it into a clean, usable form for the
agent's planning and reasoning components.
"""

import abc
from typing import Any


class AbstractPerception(abc.ABC):
    """
    An abstract interface for a class that processes raw input data.

    A concrete implementation might clean and normalize user text, extract
    structured data from an unstructured string, convert multimodal input
    (images, audio) into a form the language model accepts, or apply initial
    security checks.
    """

    @abc.abstractmethod
    def process_input(self, raw_input: Any, **kwargs) -> Any:
        """
        Synchronously processes raw input data into a structured format.

        Args:
            raw_input: The raw data from the environment, such as a user's
                       text query or sensor data. Typed as Any.
            **kwargs: Implementation-specific arguments.

        Returns:
            The processed, structured data for the next stage of the agent's
            reasoning cycle.
        """
        ...

    @abc.abstractmethod
    async def aprocess_input(self, raw_input: Any, **kwargs) -> Any:
        """
        Asynchronously processes raw input data into a structured format.
        Preferred over process_input in asyncio applications.

        Args:
            raw_input: The raw data from the environment.
            **kwargs: Implementation-specific arguments.

        Returns:
            The processed, structured data.
        """
        ...
