"""
Abstract interfaces for language models in the Model Abstraction Layer.

AbstractLanguageModel covers text-completion models (text in, text out).
AbstractChatModel covers chat models that operate on a structured list of
messages and is the primary interface for agentic workflows.
"""

import abc
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    Generator,
    Iterator,
    List,
    Optional,
)

from fairlib.core.errors import ConfigurationError
from fairlib.core.log import get_logger
from fairlib.core.model_invocation import (
    ModelIdentity,
    ModelInvocation,
    resolve_model_identity,
)
from fairlib.core.security_context import enforce_model_capability_for_llm

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus

from ..message import Message

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelDescription:
    """Serializable model identity for agent config export."""

    adapter: str
    model_name: str
    provider: str
    adapter_kwargs: Dict[str, Any]


class AbstractLanguageModel(abc.ABC):
    """
    An abstract interface for a text-completion language model: a single
    string prompt in, a single string completion out.
    """

    @abc.abstractmethod
    def invoke(self, prompt: str, **kwargs: Any) -> str:
        """Makes a single, synchronous call to the language model."""
        ...

    @abc.abstractmethod
    async def ainvoke(self, prompt: str, **kwargs: Any) -> str:
        """Makes a single, asynchronous call to the language model."""
        ...

    @abc.abstractmethod
    def stream(self, prompt: str, **kwargs: Any) -> Generator[str, None, None]:
        """
        Creates a synchronous generator that streams chunks of the model's response.
        """
        ...

    @abc.abstractmethod
    async def astream(self, prompt: str, **kwargs: Any) -> AsyncGenerator[str, None]:
        """
        Creates an asynchronous generator that streams chunks of the model's response.
        """
        ...


class AbstractChatModel(abc.ABC):
    """
    An abstract interface for a chat-based language model.

    This is the primary interface for building agents. It operates on a list
    of Message objects carrying conversational history and roles (system,
    user, assistant, tool).
    """

    @abc.abstractmethod
    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, synchronous call to the chat model with a list of messages.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.

        Returns:
            A single Message object containing the assistant's complete response.

        Raises:
            DegradedResponse: when the provider call fails. Carries the
                classification (kind) and recovery policy (retryable,
                should_compress, retry_after) so callers react to typed
                fields, never to error prose.
        """
        ...

    @abc.abstractmethod
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, asynchronous call to the chat model with a list of messages.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options.

        Returns:
            A single Message object containing the assistant's complete response.

        Raises:
            DegradedResponse: when the provider call fails (see invoke).
        """
        ...

    @abc.abstractmethod
    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Creates a synchronous iterator that streams chunks of the model's response.

        Each yielded item is a Message object so content can be built up
        incrementally. Yielded chunks are response content only: provider
        failures raise rather than appearing as an error-prose chunk spliced
        into the stream.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options.

        Yields:
            Message objects representing chunks of the response.

        Raises:
            DegradedResponse: when the provider call fails, before or during
                iteration. Consumers that render streams wrap iteration in a
                try/except rather than expecting an error message chunk.
        """
        ...

    @abc.abstractmethod
    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Creates an asynchronous iterator that streams chunks of the model's response.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options.

        Yields:
            Message objects representing chunks of the response.

        Raises:
            DegradedResponse: when the provider call fails, before or
                during iteration (see stream).
        """
        ...

    @abc.abstractmethod
    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Returns a dictionary describing the capabilities of the model, so the
        framework can introspect features such as function calling, tool use,
        or structured outputs.

        Example:
            return {"function_calling": True, "tool_calling": False}
        """
        ...

    @abc.abstractmethod
    def describe_config(self) -> ModelDescription:
        """Return serializable model identity and generation kwargs for export."""
        ...

    def estimate_token_count(self, text: str) -> int:
        """
        Estimates the number of tokens in a text string.

        The default heuristic is len(text) // 4. Subclasses with a real
        tokenizer override it for accuracy.
        """
        return len(text) // 4

    def _enforce_model_capability(self) -> None:
        """Deny the call when the bound capability bag does not grant this model.

        Concrete adapters call this at the start of invoke / ainvoke / stream /
        astream so every LLM entry point (planner, agent rewrite, summarizer,
        grading tools, direct acall) shares one seam.
        """
        enforce_model_capability_for_llm(self)

    def _refuse_images_without_vision(self, messages: List[Message]) -> None:
        """Raise when a message carries images this model cannot deliver.

        An adapter whose payload path cannot place images calls this where
        it builds provider messages, so image bytes are refused on the
        typed channel instead of silently dropped. A model whose
        capability dict declares vision never refuses here; its payload
        path carries the images instead.

        Raises:
            ConfigurationError: When a message carries images and the
                capability dict does not declare vision. The caller fixes
                the setup: a vision-capable model, or messages without
                images.
        """
        if self.get_model_capabilities().get("vision"):
            return
        if any(message.images for message in messages):
            raise ConfigurationError(
                f"{type(self).__name__} received a message carrying images "
                "but does not declare the vision capability; use a "
                "vision-capable model or send messages without images."
            )

    def _check_context_window_usage(
        self, messages: List[Message], threshold: float = 0.5
    ) -> None:
        """
        Logs a warning if the messages consume a large portion of the model's
        context window.

        Args:
            messages: The messages about to be sent to the model.
            threshold: The fraction (0.0 to 1.0) of the context window at or
                above which a warning is emitted. Defaults to 0.5.
        """
        capabilities = self.get_model_capabilities()
        max_context = capabilities.get("max_context_window")
        if not max_context:
            return

        total_tokens = sum(
            self.estimate_token_count(msg.content or "") for msg in messages
        )

        usage_ratio = total_tokens / max_context
        if usage_ratio < threshold:
            return

        pct = usage_ratio * 100
        warning = (
            f"Context window usage is high: ~{total_tokens} tokens of "
            f"{max_context} ({pct:.1f}%)."
        )

        system_tokens = sum(
            self.estimate_token_count(msg.content or "")
            for msg in messages
            if msg.role == "system"
        )
        if system_tokens:
            sys_pct = (system_tokens / max_context) * 100
            warning += (
                f" System prompt accounts for ~{system_tokens} tokens "
                f"({sys_pct:.1f}% of context window)."
            )

        logger.warning(warning)

    _event_bus: Optional["AbstractEventBus"] = None
    _invocation_identity: Optional[ModelIdentity] = None

    def bind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Bind the bus that receives this model's ModelInvocationEvent.

        The model identity the event carries is resolved here, once, from
        describe_config, so a call body never touches the adapter's own
        description and a description that cannot be read fails at wiring
        time. An adapter that adds its own bus consumers (a circuit
        breaker, for example) overrides this and calls the base
        implementation first so the accounting event keeps its bus.

        Raises:
            ConfigurationError: When describe_config cannot supply a
                non-empty model_name and provider.
        """
        self._invocation_identity = resolve_model_identity(
            lambda: self.describe_config()
        )
        self._event_bus = bus

    def _invocation(self, messages: List[Message]) -> ModelInvocation:
        """Return the with-block an adapter wraps around one transport call.

        Concrete adapters open it around the body of invoke and ainvoke
        (only the one that actually reaches the provider when one
        delegates to the other) and pass the reply through completed(),
        so every one-shot call emits exactly one ModelInvocationEvent on
        the bound bus. Streams keep the ModelStream events instead.
        """
        if self._event_bus is not None and self._invocation_identity is None:
            # Loud before the transport call, never inside the accounting
            # that follows it: an override of bind_event_bus skipped the
            # base implementation.
            raise ConfigurationError(
                "a bus is bound but the model identity was never resolved; "
                "an adapter overriding bind_event_bus calls the base "
                "implementation first."
            )
        return ModelInvocation(
            self._event_bus, identity=self._invocation_identity, messages=messages
        )

    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """A simplified chat method that returns the response content as a string."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content
