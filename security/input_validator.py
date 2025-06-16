"""
Example validation for basic prompt injection patterns.
"""
from security.base import AbstractSecurityManager


class InputValidator(AbstractSecurityManager):
    def validate_input(self, input_data):
        blocked = ["import os", "exec", "subprocess"]
        return not any(keyword in input_data for keyword in blocked)
