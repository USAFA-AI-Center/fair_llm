"""
Simple perception module that normalizes and tokenizes text input.
"""
from perception.base import AbstractPerception


class TextParser(AbstractPerception):
    def process(self, raw_input):
        return raw_input.strip().lower()  # Simple normalization

# note this is a very simple class of processing the raw input, extend this to the todos listed in perception/base.py
