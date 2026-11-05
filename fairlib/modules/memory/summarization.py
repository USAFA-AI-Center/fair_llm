# <NOT_REVIEWED>
# fairlib.modules.memory/summarization.py
"""A memory whose reads compact its log through a SummarizingCompactor."""

from typing import Any, List, Mapping, Optional

from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.memory import AbstractArtifactReGrounder
from fairlib.core.message import Message
from fairlib.core.session_log import TranscriptView
from fairlib.modules.memory.base import _LogView
from fairlib.modules.memory.compactors import SummarizingCompactor


class SummarizingMemory(_LogView):
    """A memory that summarizes its older turns when the view grows past its limits.

    aget_history asks a SummarizingCompactor built from these keywords for
    one change, through SessionLog.compact, then reads the view, so a read
    records at most one Range and the log publishes MemorySummarizedEvent,
    or CompactionFailedEvent when the summarizer fails. Pinned groups and the
    request of the turn in progress stay verbatim. get_history, being sync,
    calls no model and reads the view as it stands.
    """

    def __init__(
        self,
        llm: ChatModel,
        max_history_length: int = 10,
        messages_to_keep_at_end: int = 4,
        *,
        events: Optional[AgentEventBus] = None,
        max_context_tokens: Optional[int] = None,
        overhead_token_count: int = 0,
        observation_snip_chars: Optional[int] = None,
        artifact_re_grounder: Optional[AbstractArtifactReGrounder] = None,
        max_summary_chars: Optional[int] = None,
        generation_options: Optional[Mapping[str, Any]] = None,
    ):
        """Build the memory's SummarizingCompactor from the same keywords.

        events, when given, is bound to the memory's log and to the
        compactor, so the compaction events and the summarizer's own model
        events reach it; an agent given the memory binds its own bus to the
        log.

        Raises:
            ConfigurationError: When SummarizingCompactor refuses a keyword.
        """
        super().__init__()
        self._compactor = SummarizingCompactor(
            llm,
            max_history_length,
            messages_to_keep_at_end,
            max_context_tokens=max_context_tokens,
            overhead_token_count=overhead_token_count,
            observation_snip_chars=observation_snip_chars,
            artifact_re_grounder=artifact_re_grounder,
            max_summary_chars=max_summary_chars,
            generation_options=generation_options,
        )
        if events is not None:
            self.session_log.bind_event_bus(events)
            self._compactor.bind_event_bus(events)

    async def aget_history(self) -> List[Message]:
        """Compact the log once through the compactor, then return the view."""
        await self.session_log.compact(
            self._compactor, TranscriptView(self.session_log)
        )
        return self.history
