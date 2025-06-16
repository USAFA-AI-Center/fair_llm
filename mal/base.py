"""
Defines base interfaces for all model types (chat and language models).
"""
from abc import ABC, abstractmethod
from typing import List

from core.message import Message


class AbstractChatModel(ABC):
    @abstractmethod
    def invoke(self, messages: List[Message], **kwargs) -> Message:
        pass


class AbstractLanguageModel(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        pass

# MODULE GOAL: the primary gateway for all interaction with underlying LLMs and multimodal models. Abstracts
#   specifics of different model providers and APIs, presents a unified interface to the rest of the agentic system.

# TODO::DESIGN::
#   exposes a common set of methods:
#       generate_text_completion,
#       generate_chat_response,
#       embed_data_batch,
#       analyze_image_content,
#   abstracting away the provider-specific request/response formats, authentication mechanisms, and error codes.

# TODO::COMPONENTS::
#   Request/response normalization
#   Capabilities registry [associated with each model for efficient task routing]
#   Unified Error handling and Retry Logic
#   Extend adapters to Deep Seek/HFT
#   Handle diverse inputs:
#       text/images/audio/video (using MIME types or structured content format to specify modalities in requests and responses)
