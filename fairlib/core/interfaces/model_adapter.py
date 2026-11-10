# <REVIEWED_APPROVED>
# fairlib/core/interfaces/model_adapter.py
"""The model adapter contract: one provider's wire format and one transport call."""

import abc
from typing import Any, AsyncIterator, Mapping, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError
from fairlib.core.model_events import ModelEvent, ModelRequest, PreparedRequest
from fairlib.core.types import ModelCapabilities, ModelDescription


class AbstractModelAdapter(abc.ABC):
    """Turns a request into a provider's payload, and that payload into events.

    Adopters implement this and pass it to ChatModel. An adapter holds no state of one
    call, so one instance serves concurrent calls from several tasks and threads, and
    keeps its credential out of the payload and its declarations. A class named in a
    settings row takes the row's model_name and its kwargs by keyword, and no options,
    timeout or max_retries. An adapter does not retry.

    A transport failure raises a provider-tagged DegradedResponse, whose kind gives the
    right retryable and should_compress, with retry_after when the provider gives one. A
    billed refusal's failure carries its usage. A stream that fails after a UsageDelta is
    charged the last. A cancelled generate stops at once, raising nothing but the
    cancellation and leaving the adapter able to serve its next call, since a deadline
    rests on it. generate may be given the same payload again, so it leaves it as is.
    """

    @abc.abstractmethod
    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """Return the provider's payload for request, what will be sent, with its roles.

        Pure: no I/O and no state, so the same request gives the same payload. It holds
        no credential, since capture publishes it. It carries each turn once and in
        order, the request's tools, and each option and schema the model declares. Its
        repr shows its content and is the same for equal requests. stream says whether
        a caller reads the reply as it arrives. With request.capture True, an adapter
        that can render its prompt says so in the payload, for generate to yield
        RenderedPrompt.
        """
        ...

    @abc.abstractmethod
    def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        """Make the one transport call for payload, and yield what it gives.

        Written as an async generator. It yields an optional RenderedPrompt first, under
        capture only, then any deltas, then one ModelFinished, whose text, if any, equals
        the joined TextDelta pieces and whose Usage states its done reason,
        DoneReason.LENGTH when cut at the output limit. With no native stream: one TextDelta
        and the finish. A UsageDelta holds the running total, never decreases and comes
        only on a change. Having no bus, it yields any FairlibEvent to publish, before the
        finish. A failure raises as the class states, a new instance each time.
        """
        ...

    @abc.abstractmethod
    def get_model_capabilities(self) -> ModelCapabilities:
        """Return what the model can do; a caller reads it for each decision. No I/O.

        It answers before settle too, with tool_results None while that is unknown.
        """
        ...

    @abc.abstractmethod
    def describe_config(self) -> ModelDescription:
        """Return the model's identity and construction kwargs, with no credential. No I/O."""
        ...

    @abc.abstractmethod
    def network_egress(self) -> Sequence[Tuple[str, int]]:
        """Return the (host, port) pairs the transport call contacts.

        An empty sequence says the model runs in this process and opens no
        connection for a call, so answer empty only when that is so. An adapter
        that cannot state a target refuses with a typed error. No I/O.
        """
        ...

    @abc.abstractmethod
    def estimate_token_count(self, text: str) -> int:
        """Return a non-negative token estimate that does not shrink as text grows.

        No I/O: a provider's counting endpoint is not called here.
        """
        ...

    provider_option_names: frozenset[str] = frozenset()
    """The provider-specific option names this adapter accepts; never a transport setting."""

    provider_option_aliases: Mapping[str, str] = {}
    """Provider names that spell a neutral option, synonym to neutral name.

    Each synonym is one of provider_option_names and each target a neutral option
    name a call may carry. The value is a dict or a read-only mapping proxy of str.
    """

    async def settle(self) -> None:
        """Read what this adapter's declarations rest on, when that takes I/O.

        Read once and answer at once after that. A declaration may refuse with a typed
        error until this has returned. A failed read raises as the class states and is
        not kept, so the next call reads again. An adapter with nothing to read leaves
        this default.
        """
        return None

    def control_token_texts(self) -> frozenset[str]:
        """Return the model's control-token texts, or frozenset() for a structured wire.

        A templated model returns its turn, tool and special token texts, each of
        at least two characters and no whitespace. A provider whose wire carries
        roles as structure returns frozenset(). An adapter that reads them in settle
        may refuse with a typed error until then. No I/O. The default refuses, so an
        adapter that has not declared is never read as having none.
        """
        raise ConfigurationError(
            "This adapter declares no control-token texts: return the model's "
            "control-token texts, or frozenset() when the provider's wire carries "
            "roles as structure and never as text."
        )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Return why the model cannot constrain its reply to schema, or None when it can.

        A model that declares response_schema in its capabilities overrides this
        with its dialect. The reason names the keyword and where it sits, never a
        value. No I/O. The default answers that the adapter names no dialect.
        """
        return "this adapter names no response_schema dialect"
