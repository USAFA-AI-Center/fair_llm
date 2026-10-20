# <NOT_REVIEWED>
# fairlib.modules.perception/text_parser.py
"""
This module provides a foundational perception component for cleaning and
normalizing raw text input.
"""

from typing import Any

from fairlib.core.interfaces.perception import AbstractPerception
from fairlib.core.log import get_logger

logger = get_logger(__name__)


class TextParser(AbstractPerception):
    """A perception module that normalizes raw text input.

    Puts text in a consistent shape (stripped, lowercased) before it
    reaches the planner or a RAG pipeline.
    """

    def __init__(self, do_strip: bool = True, do_lowercase: bool = True):
        """
        Args:
            do_strip: If True, removes leading and trailing whitespace.
            do_lowercase: If True, converts the text to lowercase.
        """
        self.do_strip = do_strip
        self.do_lowercase = do_lowercase
        logger.info("TextParser initialized.")

    def process_input(self, raw_input: Any, **kwargs: Any) -> str:
        """
        Normalize the raw input text; a non-string input is converted first.

        Args:
            raw_input: The raw data to be processed.
            **kwargs: Ignored. Included for interface compatibility.

        Returns:
            A normalized string.
        """
        if not isinstance(raw_input, str):
            processed_input = str(raw_input)
        else:
            processed_input = raw_input

        if self.do_strip:
            processed_input = processed_input.strip()
        if self.do_lowercase:
            processed_input = processed_input.lower()

        return processed_input

    async def aprocess_input(self, raw_input: Any, **kwargs: Any) -> str:
        """
        Async form of process_input; normalization is CPU-bound, so it
        calls the synchronous method directly.

        Args:
            raw_input: The raw data to be processed.
            **kwargs: Ignored. Included for interface compatibility.

        Returns:
            A normalized string.
        """
        return self.process_input(raw_input, **kwargs)
