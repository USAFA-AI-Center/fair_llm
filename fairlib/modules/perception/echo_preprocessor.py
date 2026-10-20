# <NOT_REVIEWED>
# fairlib.modules.perception/echo_preprocessor.py
"""A pass-through implementation of AbstractPerception."""

from typing import Any

from fairlib.core.interfaces.perception import AbstractPerception


class EchoPreprocessor(AbstractPerception):
    """
    A perception component that returns its input unchanged.

    The default or placeholder for agents that need no input processing,
    and a convenient stand-in for tests.
    """

    def process_input(self, raw_input: Any, **kwargs: Any) -> Any:
        """
        Return the input unmodified.

        Args:
            raw_input: The raw data from the environment.
            **kwargs: Ignored. Included for interface compatibility.

        Returns:
            The original, unaltered raw_input.
        """
        return raw_input

    async def aprocess_input(self, raw_input: Any, **kwargs: Any) -> Any:
        """
        Return the input unmodified.

        Args:
            raw_input: The raw data from the environment.
            **kwargs: Ignored. Included for interface compatibility.

        Returns:
            The original, unaltered raw_input.
        """
        return raw_input
