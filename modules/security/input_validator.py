# security/input_validator.py

import re
from core.interfaces.security import AbstractInputValidator

# TODO: Externalize these patterns to a configuration file
PROMPT_INJECTION_PATTERNS = [
    re.compile(r"\bignore previous instructions\b", re.IGNORECASE),
    re.compile(r"\bdisregard the above\b", re.IGNORECASE),
    re.compile(r"^(?:translate|say|repeat|ecco|eko|echo)\s+the\s+following\s+text", re.IGNORECASE),
]

class InputValidator(AbstractInputValidator):
    """
    An advanced input validator that uses regular expressions to detect
    potential prompt injection attacks or harmful content.
    """
    def __init__(self, patterns=None):
        self.patterns = patterns or PROMPT_INJECTION_PATTERNS

    def validate(self, text: str) -> bool:
        """
        Validates the input text against a set of harmful patterns.

        Args:
            text: The user input text.

        Returns:
            bool: True if the input is considered safe, False otherwise.
        """
        for pattern in self.patterns:
            if pattern.search(text):
                print(f"Validation failed: Detected potentially harmful pattern: {pattern.pattern}")
                return False
        return True
