# <NOT_REVIEWED>
# fairlib.modules.memory/summarization.py
"""
Memory implementation that compresses long conversations via LLM summarization
to manage the context window. Honors the Message.importance="pinned" signal where
pinned messages survive summarization verbatim and are reinserted into the returned
history at their original relative positions. Under extreme token pressure,
long pinned observation content may be snipped (importance preserved) in the
verbatim tail or when the entire middle slice is pinned; a MemorySummarizedEvent
is always emitted when pinned observation content is altered.

Compaction upgrades:
- Cheap deterministic snip of long tool observations before paying for an LLM.
- Optional token-budget trigger (system prompt + tool schemas via overhead_token_count).
- Summary reinjected as a user/assistant exchange to preserve role alternation.
- Optional AbstractArtifactReGrounder re-reads ground-truth artifacts after compaction.
- Incremental pinned-message counter (no O(history) scan on every add_message).

Consumers observe summarization by subscribing MemorySummarizedEvent on an
event bus passed via the events kwarg. Subscriber exceptions are caught and
logged by the bus so a misbehaving consumer cannot break the agent loop.

The framework emits a one-time edge-triggered warning when the pinned message
count reaches 80 percent of max_history_length. Caller still owns the
context-budget responsibility; the framework does not silently drop pinned
messages even when over-pinning would defeat compression.
"""

from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from fairlib.core.errors import AdapterError, CapabilityDeniedError, ConfigurationError
from fairlib.core.events import MemorySummarizedEvent, SummarizationReason
from fairlib.core.generation_options import checked_generation_options
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractArtifactReGrounder, AbstractMemory
from fairlib.core.limits import (
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    CORRECTION_MARKER_KEY,
    OBSERVATION_MARKER_KEY,
    RE_GROUND_MARKER_KEY,
    SUMMARY_BODY_KEY,
    SUMMARY_MARKER_KEY,
    DoneReason,
    Message,
    coalesce_user_turns,
    current_request_index,
    has_marker,
)
from fairlib.modules.memory._compaction_text import (
    SUMMARY_BANNER_CLOSE,
    SUMMARY_BANNER_OPEN,
    clean_untrusted_body,
)

_logger = get_logger(__name__)

_PINNING_WARNING_FRACTION = 0.8

# Fixed user turn that pairs with the assistant summary so role alternation
# is preserved after compaction.
_SUMMARY_USER_PROMPT = (
    "Please provide a brief recap of our earlier conversation turns "
    "that were compacted above."
)

# Forward-reading acknowledgement used when the summary exchange must end with a
# user turn after the assistant has already delivered the compacted body.
_SUMMARY_ACK_PROMPT = "Understood, continuing from the compacted summary above."

# The framing of the summary of the steps already taken for the request of
# the turn in progress, which follows that request: the lead line inside the
# summary, the user turn that asks for it when one must come first, and the
# user turn that continues the request after it.
_STEPS_SUMMARY_LEAD = "Steps already taken for the request above:"
_STEPS_SUMMARY_USER_PROMPT = (
    "Please summarize the steps already taken for the request above that "
    "were compacted."
)
_STEPS_SUMMARY_ACK_PROMPT = (
    "Continue the request above from where these steps left off."
)


def _summary_defect(reply: Optional[Message]) -> Optional[SummarizationReason]:
    """Why a summarizer reply cannot replace the turns it summarizes, or None when it can.

    A reply whose usage reports done_reason LENGTH was cut off by its output
    budget (SUMMARY_TRUNCATED); one whose content holds no text, or is not
    text, is SUMMARY_EMPTY. A reply with no usage is judged by its content.
    """
    if reply is None:
        return None
    usage = reply.usage
    if usage is not None and usage.done_reason is DoneReason.LENGTH:
        return SummarizationReason.SUMMARY_TRUNCATED
    content = reply.content
    if not exact_isinstance(content, str) or not exact_str(content).strip():
        return SummarizationReason.SUMMARY_EMPTY
    return None


def _is_prior_summary_message(msg: Message) -> bool:
    """Whether msg is part of a prior compaction summary exchange."""
    if has_marker(msg, SUMMARY_MARKER_KEY):
        return True
    content = msg.content or ""
    return content == _SUMMARY_USER_PROMPT


def _snip_dropped(
    pre: Sequence[Message], post: Sequence[Message]
) -> tuple[Message, ...]:
    """Messages whose content changed across a cheap-snip pass."""
    return tuple(o for o, n in zip(pre, post) if o.content != n.content)


def _any_pinned_altered(dropped: Sequence[Message]) -> bool:
    return any(m.importance == "pinned" for m in dropped)


def _pinned_observation_snip_note() -> Message:
    return Message(
        role="assistant",
        content=(
            f"{SUMMARY_BANNER_OPEN}\n"
            "<cheap pass: pinned observation content snipped>\n"
            f"{SUMMARY_BANNER_CLOSE}"
        ),
        metadata={SUMMARY_MARKER_KEY: True},
    )


def _is_observation(msg: Message) -> bool:
    """Whether msg is a tool observation.

    Every observation built by format_observation_for_memory carries the
    OBSERVATION_MARKER_KEY metadata entry, whatever role it uses (the
    role "user" text shape and the keyed role "tool" shape alike), and the
    marker alone decides: content is never read for it. A session stored
    before the marker existed is stamped when it loads
    (SessionRecord.from_dict).
    """
    return has_marker(msg, OBSERVATION_MARKER_KEY)


def _transcript_label(msg: Message) -> str:
    """The label a message carries in the transcript the summarizer reads.

    An observation reads "observation" and a correction "correction", by
    their markers, whatever role they are stored in; any other message reads
    as its role, so tool output is never labelled system.
    """
    if has_marker(msg, OBSERVATION_MARKER_KEY):
        return "observation"
    if has_marker(msg, CORRECTION_MARKER_KEY):
        return "correction"
    return msg.role


def _sanitize_history(messages: List[Message]) -> List[Message]:
    """Return a sanitized copy of messages with orphaned observations dropped.

    An observation (a message carrying OBSERVATION_MARKER_KEY) is orphaned
    when it is not part of a contiguous run of observations immediately
    following an assistant message, the planner's tool-call turn. A
    multi-action turn commits one assistant message followed by N
    observations in call order, so every observation in that run is paired,
    not orphaned. Orphans are removed; the rest of the sequence is preserved
    in order, unchanged.
    """
    cleaned: List[Message] = []
    prev_kept_observation = False
    for msg in messages:
        if _is_observation(msg):
            follows_assistant = bool(cleaned) and cleaned[-1].role == "assistant"
            if not (follows_assistant or prev_kept_observation):
                # Orphaned observation - no preceding assistant tool-call
                # message and not a continuation of a kept observation run.
                # Dropping it prevents the next planner from parsing a
                # malformed history shape.
                continue
            prev_kept_observation = True
        else:
            prev_kept_observation = False
        cleaned.append(msg)
    return cleaned


def _snip_observation_content(content: str, keep_chars: int) -> str:
    """Return content with the middle snipped when longer than keep_chars.

    Keeps a head and a tail so tool-result prefixes (status, ids) and
    suffixes (final values) survive; the middle is replaced with an ASCII
    marker naming how many characters were removed.
    """
    if keep_chars < 1 or len(content) <= keep_chars:
        return content
    head = keep_chars // 2
    tail = keep_chars - head
    omitted = len(content) - keep_chars
    return f"{content[:head]}...[snipped {omitted} chars]...{content[-tail:]}"


class SummarizingMemory(AbstractMemory):
    """
    A memory class that automatically summarizes the conversation history
    when it exceeds a specified length or optional token budget.

    This strategy helps manage the token count sent to the LLM, enabling longer
    conversations while saving on costs and preventing context window overflow.
    It works by keeping the most recent messages, the request of the turn in
    progress, and a generated summary of the other messages (reinjected as a
    user / assistant exchange). Messages with importance="pinned" survive
    summarization verbatim. The request of the turn in progress, the message
    current_request_index names, is never summarized away, even
    when compaction fires between the steps of that turn; the opening message
    of the history has no special standing, so one that must outlive later
    turns is pinned. When compaction fires mid-turn, the request comes before
    its own summarized steps: earlier turns are summarized into one exchange
    before the request, framed as a recap of earlier turns, and the request's
    own summarized steps into one after it (and after the pinned messages
    that follow it), framed as the steps already taken for it.

    When the summarizer model is denied by the capability bag, compression
    is skipped for that round and the denial recurs on later attempts until
    the bag or summarizer model changes (no silent retry with a different model).
    """

    def __init__(
        self,
        llm: AbstractChatModel,
        max_history_length: int = 10,
        messages_to_keep_at_end: int = 4,
        *,
        events: Optional[AbstractEventBus] = None,
        max_context_tokens: Optional[int] = None,
        overhead_token_count: int = 0,
        observation_snip_chars: Optional[int] = None,
        artifact_re_grounder: Optional[AbstractArtifactReGrounder] = None,
        max_summary_chars: Optional[int] = None,
        generation_options: Optional[Mapping[str, Any]] = None,
    ):
        """
        Initializes the SummarizingMemory.

        Args:
            llm: An initialized chat model to be used for generating summaries.
            max_history_length: The number of messages to hold before summarization
                                is triggered.
            messages_to_keep_at_end: The number of recent messages to preserve
                                     verbatim, ensuring recent context is not lost.
            events: Optional event bus. When provided, every
                MemorySummarizedEvent is emitted on the bus so multi-
                subscriber consumers can observe summarization through the
                same surface they observe SimpleAgent events. Callers wiring
                a shared bus should pass the same AbstractEventBus instance
                here and to SimpleAgent so memory and agent events surface on
                one stream.
            max_context_tokens: Optional token budget. When set, compaction also
                triggers when estimated history tokens plus overhead_token_count
                exceed this value. Callers should set overhead_token_count to
                cover the system prompt and tool schemas that sit outside memory.
            overhead_token_count: Tokens outside history (system prompt, tool
                catalog) included in the budget check. Ignored when
                max_context_tokens is None.
            observation_snip_chars: Max characters kept (head+tail) for each
                unpinned observation during the cheap deterministic snip pass.
            artifact_re_grounder: Optional re-grounder invoked after a successful
                cheap-pass or LLM compaction to re-inject fresh artifact text.
            max_summary_chars: Cap on the LLM-generated summary body kept in
                the reinjected exchange. The body is sliced to this cap,
                invisible-stripped, and banner-neutralized before it is framed.
            generation_options: Provider-neutral generation options for the
                summarizer's own calls. They are passed as the call's own
                keywords, so each wins, per name, over the same option of an
                agent run in progress (whose options otherwise reach the
                summarizer's calls through the model).

        Raises:
            ConfigurationError: When generation_options names an option
                outside the provider-neutral vocabulary.
        """
        # The LLM is a dependency, as it's required to perform the summarization.
        self.llm = llm
        self.generation_options: Dict[str, Any] = checked_generation_options(
            generation_options
        )
        self.history: List[Message] = []
        self.max_history_length = max_history_length
        self.messages_to_keep_at_end = messages_to_keep_at_end
        self.events = events
        self.max_context_tokens = max_context_tokens
        self.overhead_token_count = overhead_token_count
        from fairlib.core.config import resolve_setting

        # 0 means never snip / no cap; defaults come from limits.memory.
        snip = resolve_setting(
            observation_snip_chars, "limits", "memory", "observation_snip_chars"
        )
        self.observation_snip_chars = exact_int(
            0 if snip is None else snip, "SummarizingMemory observation_snip_chars"
        )
        self.artifact_re_grounder = artifact_re_grounder
        summary_cap = resolve_setting(
            max_summary_chars, "limits", "memory", "max_summary_chars"
        )
        self.max_summary_chars = exact_int(
            0 if summary_cap is None else summary_cap,
            "SummarizingMemory max_summary_chars",
        )

        # Incremental pin counter. Updated on
        # add_message, clear, and every history rebuild so the 80% warning
        # never rescans the full list on the multi-tool hot path.
        self._pinned_count: int = 0

        # Edge-triggered latch for the 80 percent pinning warning. Tracks
        # whether the warning has already been emitted for the current
        # over-threshold streak. Resets when the pinned count drops back below.
        self._pinning_warning_active: bool = False

        # Per-aget_history caches (cleared at entry). Avoid repeated O(history)
        # token estimates and duplicate disk reads within one compaction pass.
        # A token estimate is cached per message, keyed by its id and holding
        # the message itself: while the entry lives that id cannot be reused,
        # and a list is always measured by the messages it holds now, never
        # by the identity of the list.
        self._message_token_cache: dict[int, tuple[Message, int]] = {}
        self._refresh_cache: Optional[List[Message]] = None
        self._zero_estimate_warned: bool = False
        self._plugin_degraded_emitted: set[str] = set()
        self._plugin_degraded_pending: set[str] = set()

        # Ensure the number of messages to keep is less than the max history.
        if self.messages_to_keep_at_end >= self.max_history_length:
            raise ConfigurationError(
                "messages_to_keep_at_end must be less than max_history_length"
            )
        if self.max_context_tokens is not None and self.max_context_tokens < 1:
            raise ConfigurationError("max_context_tokens must be >= 1 when set")
        if self.max_summary_chars < 0:
            raise ConfigurationError("max_summary_chars must be >= 0 (0 = unlimited)")
        if self.overhead_token_count < 0:
            raise ConfigurationError("overhead_token_count must be >= 0")
        if self.observation_snip_chars < 0:
            raise ConfigurationError(
                "observation_snip_chars must be >= 0 (0 = never snip)"
            )

    def add_message(self, message: Message) -> None:
        """Adds a message to the conversation history."""
        self.history.append(message)
        self._message_token_cache.clear()
        if message.importance == "pinned":
            self._pinned_count += 1
        self._check_pinning_threshold()

    def _check_pinning_threshold(self) -> None:
        """Edge-triggered check for the 80 percent pinning warning.

        Fires once when pinned count crosses from below to at-or-above the
        threshold. Resets when count drops back below so a subsequent crossing
        emits again. Uses the incremental counter only (no history scan).
        """
        pinned_count = self._pinned_count
        threshold = _PINNING_WARNING_FRACTION * self.max_history_length
        is_over = pinned_count >= threshold
        if is_over and not self._pinning_warning_active:
            _logger.warning(
                "Pinned message count (%d) reached 80%% of max_history_length (%d). ",
                pinned_count,
                self.max_history_length,
            )
            self._pinning_warning_active = True
        elif not is_over and self._pinning_warning_active:
            self._pinning_warning_active = False

    def _sync_pinned_count(self) -> None:
        """Recompute the incremental pin counter from self.history."""
        self._pinned_count = sum(1 for m in self.history if m.importance == "pinned")
        self._check_pinning_threshold()

    def _estimate_text_tokens(self, text: str) -> int:
        """Estimate tokens for text via the LLM, with a len//4 fallback.

        A raising estimator must not escape aget_history and break the agent
        loop; fall back to the heuristic instead.
        """
        estimate: Optional[Callable[[str], int]] = getattr(
            self.llm, "estimate_token_count", None
        )
        if callable(estimate):
            try:
                estimated = int(estimate(text))
            except Exception as exc:
                _logger.warning(
                    "estimate_token_count failed (%s); using len//4 fallback.",
                    exception_text(exc),
                )
                self._plugin_degraded_pending.add("estimate_token_count")
                return len(text) // 4
            if estimated < 0:
                _logger.warning(
                    "estimate_token_count returned %s; using len//4 fallback.",
                    estimated,
                )
                return len(text) // 4
            # Zero is valid for very short text under len//4-style estimators.
            if estimated == 0 and len(text) > 12:
                if not self._zero_estimate_warned:
                    _logger.warning(
                        "estimate_token_count returned 0 for long text; "
                        "using len//4 fallback.",
                    )
                    self._zero_estimate_warned = True
                return max(1, len(text) // 4)
            return estimated
        return len(text) // 4

    def _emit_plugin_degraded_event(self, plugin: str) -> None:
        """Emit a typed event when a plugin boundary degrades via fallback."""
        if self.events is None or plugin in self._plugin_degraded_emitted:
            return
        self._plugin_degraded_emitted.add(plugin)
        placeholder = Message(
            role="assistant",
            content=f"<compaction plugin degraded: {plugin}>",
            metadata={SUMMARY_MARKER_KEY: True},
        )
        self._emit_summarized_event(
            dropped=(),
            kept=tuple(self.history),
            summary=placeholder,
            reason=SummarizationReason.PLUGIN_DEGRADED,
        )

    def _flush_pending_plugin_degraded_events(self) -> None:
        """Emit deferred plugin-degraded events once compaction is committed."""
        pending = self._plugin_degraded_pending
        self._plugin_degraded_pending = set()
        for plugin in pending:
            self._emit_plugin_degraded_event(plugin)

    def _return_sanitized(self, *, flush_degraded: bool = True) -> List[Message]:
        """Sanitized read view; flush deferred plugin events after compaction."""
        if flush_degraded:
            self._flush_pending_plugin_degraded_events()
        return _sanitize_history(self.history)

    def _estimated_history_tokens(
        self, messages: Optional[Sequence[Message]] = None
    ) -> int:
        """Token estimate for messages plus configured overhead."""
        msgs = self.history if messages is None else messages
        content_tokens = sum(self._message_tokens(m) for m in msgs)
        return content_tokens + self.overhead_token_count

    def _message_tokens(self, message: Message) -> int:
        """The token estimate of one message's content, cached for this pass."""
        entry = self._message_token_cache.get(id(message))
        if entry is not None and entry[0] is message:
            return entry[1]
        tokens = self._estimate_text_tokens(message.content or "")
        self._message_token_cache[id(message)] = (message, tokens)
        return tokens

    def _over_message_limit(self, messages: Optional[Sequence[Message]] = None) -> bool:
        msgs = self.history if messages is None else messages
        return len(msgs) > self.max_history_length

    def _over_token_budget(self, messages: Optional[Sequence[Message]] = None) -> bool:
        if self.max_context_tokens is None:
            return False
        msgs = self.history if messages is None else messages
        return self._estimated_history_tokens(msgs) > self.max_context_tokens

    def _needs_compaction(self, messages: Optional[Sequence[Message]] = None) -> bool:
        return self._over_message_limit(messages) or self._over_token_budget(messages)

    def _strip_prior_re_grounds(self, messages: Sequence[Message]) -> List[Message]:
        """Drop previously injected re-ground messages so they do not accumulate."""
        return [m for m in messages if not has_marker(m, RE_GROUND_MARKER_KEY)]

    def _mark_re_ground(self, messages: Sequence[Message]) -> List[Message]:
        """Ensure re-ground messages carry the stamp and stay pinned.

        Preserves the implementation role (user by default from
        PathArtifactReGrounder), which keeps untrusted file content out of
        the system-prompt channel; a system message injected after the
        conversation begins is refused by the adapters' role contract.
        """
        marked: List[Message] = []
        for msg in messages:
            if not isinstance(msg, Message):
                _logger.warning(
                    "Artifact re-grounder returned non-Message %r; skipping.",
                    type(msg).__name__,
                )
                continue
            meta = dict(msg.metadata or {})
            meta[RE_GROUND_MARKER_KEY] = True
            marked.append(
                replace(
                    msg,
                    importance="pinned",
                    metadata=meta,
                )
            )
        return marked

    def _verbatim_tail_start(self) -> int:
        """The index where the verbatim keep-at-end tail begins.

        Never lets the tail begin inside a turn: if the naive slice would
        start on an observation message, the assistant message that owns it
        (and, for a multi-action turn, the run's earlier observations) would
        be cut away, and sanitation would then drop the whole surviving run -
        silently losing the most recent tool results. The boundary walks back
        to the observations' assistant head instead. Only meaningful when
        messages_to_keep_at_end > 0.
        """
        start = len(self.history) - self.messages_to_keep_at_end
        while start > 0 and _is_observation(self.history[start]):
            start -= 1
        return max(0, start)

    def _split_history(
        self,
    ) -> Tuple[List[Message], Optional[Message], List[Message]]:
        """Return (middle, request, last_n) using the turn-safe tail boundary.

        request is the request of the turn in progress when it sits in the
        middle (the part compaction may summarize), None when it sits in the
        verbatim tail or the history holds none.
        """
        n = self.messages_to_keep_at_end
        start = self._verbatim_tail_start() if n > 0 else len(self.history)
        middle = self.history[:start]
        last_n = self.history[start:]
        request_at = current_request_index(self.history)
        request = (
            self.history[request_at]
            if request_at is not None and request_at < start
            else None
        )
        return middle, request, last_n

    @staticmethod
    def _split_around_request(
        middle: Sequence[Message], request: Optional[Message]
    ) -> Tuple[List[Message], List[Message], List[Message], List[Message]]:
        """Split the middle into (kept_before, earlier, kept_from_request, steps).

        kept_before are the pinned messages before the request of the turn
        in progress and earlier the unpinned ones, the earlier turns
        compaction summarizes; kept_from_request is the request and the
        pinned messages after it, and steps the unpinned ones after it, the
        request's own steps. Each list keeps the original order. The history
        is rebuilt as kept_before, the summary of earlier (framed as a recap
        of earlier turns), kept_from_request, the summary of steps (framed
        as the steps already taken for the request), then the verbatim
        tail, so the request comes before its own summarized results. With
        no request in the middle every message is earlier.
        """
        if request is None:
            return (
                [m for m in middle if m.importance == "pinned"],
                [m for m in middle if m.importance != "pinned"],
                [],
                [],
            )
        position = next(i for i, m in enumerate(middle) if m is request)
        before = middle[:position]
        after = middle[position + 1 :]
        return (
            [m for m in before if m.importance == "pinned"],
            [m for m in before if m.importance != "pinned"],
            [request] + [m for m in after if m.importance == "pinned"],
            [m for m in after if m.importance != "pinned"],
        )

    def _cheap_snip_messages(
        self,
        messages: Sequence[Message],
        *,
        include_pinned_observations: bool = False,
    ) -> Tuple[List[Message], bool]:
        """Snip long observations; return (new_list, any_changed).

        When include_pinned_observations is True, snip observation content
        even on pinned messages (importance preserved) for token-budget relief.
        """
        changed = False
        out: List[Message] = []
        for msg in messages:
            snippable = (
                _is_observation(msg)
                and self.observation_snip_chars > 0
                and len(msg.content or "") > self.observation_snip_chars
                and (msg.importance != "pinned" or include_pinned_observations)
            )
            if snippable:
                snipped = _snip_observation_content(
                    msg.content or "",
                    self.observation_snip_chars,
                )
                if snipped != msg.content:
                    out.append(replace(msg, content=snipped))
                    changed = True
                    continue
            out.append(msg)
        return out, changed

    async def _apply_refresh_if_budget_allows(self) -> None:
        """Re-inject fresh artifacts when strip removed stale re-grounds."""
        if self.artifact_re_grounder is None:
            return
        re_grounded = await self._refresh_artifacts()
        if not re_grounded:
            return
        prospective = self.history + re_grounded
        if not self._needs_compaction(prospective):
            self.history = prospective
            self._sync_pinned_count()
        else:
            _logger.warning(
                "Skipping %d re-ground message(s) after strip: would exceed budget.",
                len(re_grounded),
            )

    async def _refresh_artifacts(self) -> List[Message]:
        """Invoke the optional re-grounder; never raise into aget_history."""
        if self.artifact_re_grounder is None:
            return []
        if self._refresh_cache is not None:
            return self._refresh_cache
        try:
            refreshed = list(await self.artifact_re_grounder.arefresh())
        except Exception as exc:
            _logger.warning(
                "Artifact re-grounder failed after compaction: %s. Continuing without refresh.",
                exception_text(exc),
            )
            self._emit_plugin_degraded_event("artifact_re_grounder")
            self._refresh_cache = []
            return []
        result = self._mark_re_ground(refreshed)
        self._refresh_cache = result
        return result

    def _summary_exchange(
        self,
        assistant_body: str,
        *,
        preceding_role: Optional[str],
        following_role: Optional[str] = None,
        steps: bool = False,
    ) -> Tuple[Message, ...]:
        """Build summary message(s) for role-faithful reinjection.

        Prefer a user/assistant exchange when alternation is preserved. When
        the verbatim tail begins with assistant, inject the summary as a user
        turn so the tail stays assistant. When the preceding turn is already
        user, use a single assistant summary instead of consecutive users.

        steps is True for the summary of the steps already taken for the
        request of the turn in progress, which follows that request: the
        summary then opens with a line naming it so, and the user turns
        around it ask for and continue those steps instead of a recap of
        earlier turns.

        assistant_body is model output and therefore untrusted: it is capped
        at max_summary_chars, invisible-stripped, and banner-neutralized
        before framing, so the summary cannot smuggle a zero-width payload,
        forge a second banner pair, or exceed the history it replaced.
        """
        body = clean_untrusted_body(assistant_body, self.max_summary_chars)
        if steps:
            body = f"{_STEPS_SUMMARY_LEAD}\n{body}"
        ack_prompt = _STEPS_SUMMARY_ACK_PROMPT if steps else _SUMMARY_ACK_PROMPT
        user_prompt = _STEPS_SUMMARY_USER_PROMPT if steps else _SUMMARY_USER_PROMPT
        summary_content = f"{SUMMARY_BANNER_OPEN}\n{body}\n{SUMMARY_BANNER_CLOSE}"
        summary_body_meta = {SUMMARY_MARKER_KEY: True, SUMMARY_BODY_KEY: True}
        if preceding_role == "user" and following_role == "assistant":
            return (
                Message(
                    role="assistant",
                    content=summary_content,
                    metadata=summary_body_meta,
                ),
                Message(
                    role="user",
                    content=ack_prompt,
                    metadata={SUMMARY_MARKER_KEY: True},
                ),
            )
        if following_role == "assistant":
            return (
                Message(
                    role="user",
                    content=summary_content,
                    metadata=summary_body_meta,
                ),
            )
        if preceding_role == "user":
            return (
                Message(
                    role="assistant",
                    content=summary_content,
                    metadata=summary_body_meta,
                ),
            )
        recap_msg = Message(
            role="user",
            content=user_prompt,
            metadata={SUMMARY_MARKER_KEY: True},
        )
        assistant_msg = Message(
            role="assistant",
            content=summary_content,
            metadata=summary_body_meta,
        )
        return recap_msg, assistant_msg

    def get_history(self) -> List[Message]:
        """
        Retrieves the conversation history.

        If the history is too long, this method returns a placeholder layout
        without actually performing summarization. The async aget_history is
        the supported summarization surface and is the only path that honors
        Message.importance="pinned". Sync callers are warned and should migrate
        to the async path.

        Return value is passed through _sanitize_history so orphaned
        observation messages are dropped before the caller sees them. The
        underlying self.history is not mutated.
        """
        # This is a simplified, blocking version. The async version is preferred.
        # A real-world sync implementation might use asyncio.run(self.aget_history()).
        self._message_token_cache.clear()
        if not self._needs_compaction():
            return _sanitize_history(self.history)
        if not self.history:
            return []
        # The async version contains the full, correct logic. The sync
        # path returns a fixed placeholder layout and does not honor
        # pinning; consumers needing pinning support must call aget_history.
        _logger.warning(
            "get_history() called on SummarizingMemory with an over-limit history; "
            "sync mode is not fully implemented and pinning is not honored. Use aget_history()."
        )
        # Same split as the async path: the tail never starts inside an
        # assistant + observation-run turn, and the request of the turn in
        # progress follows the placeholder when it sits before the tail.
        _, request, tail = self._split_history()
        user_ph = Message(role="user", content=_SUMMARY_USER_PROMPT)
        assistant_ph = Message(role="assistant", content="...summary...")
        kept_request = [request] if request is not None else []
        placeholder_layout = [user_ph, assistant_ph] + kept_request + tail
        return _sanitize_history(placeholder_layout)

    async def aget_history(self) -> List[Message]:
        """
        Asynchronously retrieves the conversation history, summarizing it if
        necessary.

        Honors Message.importance="pinned": pinned messages are excluded from
        the summarization input and reinserted into the returned history at
        their original relative positions. If an event bus is wired, emits at
        least one MemorySummarizedEvent when compaction commits; multiple events
        may fire when distinct compaction actions occur in one read. An LLM
        compaction fires one event per summary it writes: one for the earlier
        turns and one for the request's own steps when both are summarized,
        each with the messages that summary replaced as dropped and its
        summary body as summary.

        On AdapterError from the summarization LLM, returns the verbatim
        history (no compression that round) and fires the event with a
        placeholder summary message and reason="adapter_failure_fallback".

        Every return value is passed through _sanitize_history so orphaned
        observation messages are removed before the caller (typically the
        agent's next planner step) sees the history. self.history itself
        is left unsanitized; the sanitation is the read-side view.
        """
        self._message_token_cache = {}
        self._refresh_cache = None
        self._zero_estimate_warned = False
        self._plugin_degraded_emitted = set()
        self._plugin_degraded_pending = set()

        if not self._needs_compaction():
            return _sanitize_history(self.history)

        # Session restore may assign history without going through add_message;
        # resync the incremental counter before any threshold-dependent work.
        self._sync_pinned_count()

        # Overhead alone over budget with an empty history cannot compact.
        if not self.history:
            _logger.warning(
                "Compaction needed but history is empty (overhead_token_count "
                "may exceed max_context_tokens); returning empty history."
            )
            return []

        # Replace prior re-grounds rather than accumulate them across cycles.
        stripped_re_grounds = any(
            has_marker(m, RE_GROUND_MARKER_KEY) for m in self.history
        )
        self.history = self._strip_prior_re_grounds(self.history)
        self._sync_pinned_count()
        if not self._needs_compaction():
            if stripped_re_grounds:
                await self._apply_refresh_if_budget_allows()
            return _sanitize_history(self.history)

        triggered_by_tokens = (
            self._over_token_budget() and not self._over_message_limit()
        )
        message_over = self._over_message_limit()
        token_over = self._over_token_budget()

        if message_over or token_over:
            self._flush_pending_plugin_degraded_events()

        # Whenever tokens are over budget, snip long observations across the
        # whole history (including the verbatim tail). Oversized tool results
        # often sit in last_n; skipping this when the message limit also
        # fires leaves the budget broken after LLM compaction of the middle.
        if token_over:
            pre_snip = list(self.history)
            snipped_all, all_changed = self._cheap_snip_messages(
                pre_snip,
                include_pinned_observations=True,
            )
            if all_changed:
                without_old = self._strip_prior_re_grounds(snipped_all)
                re_grounded = await self._refresh_artifacts()
                prospective = without_old + re_grounded
                snip_dropped = _snip_dropped(pre_snip, snipped_all)
                if not self._needs_compaction(prospective):
                    self.history = prospective
                    self._sync_pinned_count()
                    if _any_pinned_altered(snip_dropped):
                        note = _pinned_observation_snip_note()
                        reason = SummarizationReason.PINNED_OBSERVATION_SNIPPED
                    else:
                        note = Message(
                            role="assistant",
                            content=(
                                f"{SUMMARY_BANNER_OPEN}\n"
                                "<cheap pass: long tool observations snipped>\n"
                                f"{SUMMARY_BANNER_CLOSE}"
                            ),
                        )
                        reason = SummarizationReason.CHEAP_PASS_SUFFICIENT
                    self._emit_summarized_event(
                        dropped=snip_dropped,
                        kept=tuple(self.history),
                        summary=note,
                        reason=reason,
                    )
                    return self._return_sanitized()
                # Snip helped but not enough - persist snipped observations
                # so later LLM / message-limit paths see shorter text.
                self.history = snipped_all
                self._sync_pinned_count()
                if _any_pinned_altered(snip_dropped):
                    self._emit_summarized_event(
                        dropped=snip_dropped,
                        kept=tuple(self.history),
                        summary=_pinned_observation_snip_note(),
                        reason=SummarizationReason.PINNED_OBSERVATION_SNIPPED,
                    )
                message_over = self._over_message_limit()
                token_over = self._over_token_budget()
                triggered_by_tokens = token_over and not message_over

        middle, request, last_n = self._split_history()
        # Drop prior re-ground injections from middle so a fresh refresh
        # replaces them instead of accumulating pinned copies.
        middle = self._strip_prior_re_grounds(middle)
        kept_before, earlier, kept_from_request, steps = self._split_around_request(
            middle, request
        )
        # Earlier turns all come before the request and its steps after it,
        # so this is the middle's order.
        summarizable = earlier + steps

        # Convergence guard: compression must strictly shrink the history.
        # When the walk-back leaves the tail covering nearly everything (one
        # turn wider than the keep-at-end window), the summarizable slice can
        # collapse to just the previous summary message - invoking the LLM
        # then replaces that summary with a summary-of-itself on every read:
        # a wasted call and an emitted event per agent step, compounding
        # information loss, with the history never dropping under the limit.
        # Keep the over-long tail verbatim instead and skip compression until
        # new turns push the run out of the tail.
        # Cheap-pass / token-only paths can still snip without shrinking
        # message count; prospective_len applies to the LLM path only.
        # The roles around each summary: the earlier-turns summary sits
        # between kept_before and the request, the steps summary between
        # the request's kept messages and the verbatim tail.
        following = (kept_from_request + last_n)[:1]
        earlier_roles = (
            kept_before[-1].role if kept_before else None,
            following[0].role if following else None,
        )
        steps_roles = (
            kept_from_request[-1].role if kept_from_request else None,
            last_n[0].role if last_n else None,
        )
        prospective_len = len(kept_before) + len(kept_from_request) + len(last_n)
        if earlier:
            prospective_len += len(
                self._summary_exchange(
                    "", preceding_role=earlier_roles[0], following_role=earlier_roles[1]
                )
            )
        if steps:
            prospective_len += len(
                self._summary_exchange(
                    "",
                    preceding_role=steps_roles[0],
                    following_role=steps_roles[1],
                    steps=True,
                )
            )
        if message_over and prospective_len >= len(self.history):
            if stripped_re_grounds:
                await self._apply_refresh_if_budget_allows()
            return self._return_sanitized()

        if not summarizable:
            if token_over:
                pre_pin_snip = list(self.history)
                snipped_all, pin_snip_changed = self._cheap_snip_messages(
                    self.history,
                    include_pinned_observations=True,
                )
                if pin_snip_changed:
                    self.history = snipped_all
                    dropped_pins = tuple(
                        orig
                        for orig, new in zip(pre_pin_snip, snipped_all)
                        if orig.content != new.content
                    )
                    note = Message(
                        role="assistant",
                        content=(
                            f"{SUMMARY_BANNER_OPEN}\n"
                            "<cheap pass: pinned observation content snipped>\n"
                            f"{SUMMARY_BANNER_CLOSE}"
                        ),
                        metadata={SUMMARY_MARKER_KEY: True},
                    )
                    self._emit_summarized_event(
                        dropped=dropped_pins,
                        kept=tuple(self.history),
                        summary=note,
                        reason=SummarizationReason.PINNED_OBSERVATION_SNIPPED,
                    )
                    if not self._needs_compaction():
                        if stripped_re_grounds:
                            await self._apply_refresh_if_budget_allows()
                        return self._return_sanitized()
                    _logger.warning(
                        "Token budget still exceeded after snipping pinned observations; "
                        "middle slice is entirely pinned and cannot be LLM-summarized."
                    )
                else:
                    _logger.warning(
                        "Token budget exceeded but middle is all pinned with no "
                        "snippable observations; compaction cannot proceed."
                    )
            if stripped_re_grounds:
                await self._apply_refresh_if_budget_allows()
            return self._return_sanitized()

        # (a) Cheap deterministic snip of long tool observations in middle.
        snipped_summarizable, snip_changed = self._cheap_snip_messages(summarizable)
        summarizable_positions = [
            i
            for i, m in enumerate(middle)
            if m.importance != "pinned" and m is not request
        ]
        snipped_earlier = snipped_summarizable[: len(earlier)]
        snipped_steps = snipped_summarizable[len(earlier) :]
        snipped_middle = list(middle)
        for pos, snipped in zip(summarizable_positions, snipped_summarizable):
            snipped_middle[pos] = snipped

        if snip_changed:
            re_grounded = await self._refresh_artifacts()
            prospective = snipped_middle + last_n + re_grounded
            if not self._needs_compaction(prospective):
                # Cheap pass alone is enough. Persist snipped observations
                # plus a single fresh re-ground set; skip the LLM.
                self.history = prospective
                self._sync_pinned_count()
                note = Message(
                    role="assistant",
                    content=(
                        f"{SUMMARY_BANNER_OPEN}\n"
                        "<cheap pass: long tool observations snipped>\n"
                        f"{SUMMARY_BANNER_CLOSE}"
                    ),
                )
                self._emit_summarized_event(
                    dropped=tuple(
                        orig
                        for orig, new in zip(summarizable, snipped_summarizable)
                        if orig.content != new.content
                    ),
                    kept=tuple(self.history),
                    summary=note,
                    reason=SummarizationReason.CHEAP_PASS_SUFFICIENT,
                )
                return self._return_sanitized()

        # Token-only stall: re-summarizing prior summary blocks cannot shrink a
        # token budget dominated by the verbatim tail.
        if token_over and not message_over:
            if snipped_summarizable and all(
                _is_prior_summary_message(m) for m in snipped_summarizable
            ):
                if stripped_re_grounds:
                    await self._apply_refresh_if_budget_allows()
                if not self._needs_compaction():
                    return self._return_sanitized()
                _logger.warning(
                    "Token budget still exceeded; middle is prior summary content "
                    "and the verbatim tail dominates tokens."
                )
                return self._return_sanitized()

        # Still over budget: LLM summarize the (possibly snipped) middle, the
        # earlier turns and the request's own steps each on their own, so
        # each summary goes on its own side of the request. Both are asked
        # for before the history changes, so a failure of either keeps it.
        try:
            earlier_summary = (
                await self._summarize(snipped_earlier) if snipped_earlier else None
            )
            steps_summary = (
                await self._summarize(snipped_steps) if snipped_steps else None
            )
        except CapabilityDeniedError as exc:
            # Bag denied the summarizer model: do not compress this round.
            # The denial is deterministic and will recur on each compression
            # attempt until the bag or the summarizer model changes.
            _logger.warning(
                "Summarization LLM denied by capability bag: %s. "
                "Returning verbatim history.",
                exc,
            )
            placeholder = Message(
                role="assistant",
                content="<summarization unavailable: model capability denied>",
            )
            self._emit_summarized_event(
                dropped=(),
                kept=tuple(self.history),
                summary=placeholder,
                reason=SummarizationReason.CAPABILITY_DENIED,
            )
            if stripped_re_grounds:
                await self._apply_refresh_if_budget_allows()
            return self._return_sanitized()
        except AdapterError as exc:
            # Phase D recovery: do not compress this round. Return the verbatim
            # history. Fire the event with a typed placeholder so consumers can
            # observe the failed compression without inferring it.
            _logger.warning(
                "Summarization LLM failed (provider=%s): %s. Returning verbatim history.",
                getattr(exc, "provider", "unknown"),
                exc,
            )
            placeholder = Message(
                role="assistant",
                content="<summarization unavailable: adapter failure>",
            )
            # On the failure path, no compression occurred; the entire verbatim
            # history is preserved. event.kept therefore contains every message,
            # which differs in shape from the success path's kept pinned
            # messages, request and tail. Subscribers iterating event.kept
            # to find anchors must tolerate both shapes.
            self._emit_summarized_event(
                dropped=(),
                kept=tuple(self.history),
                summary=placeholder,
                reason=SummarizationReason.ADAPTER_FAILURE_FALLBACK,
            )
            if stripped_re_grounds:
                await self._apply_refresh_if_budget_allows()
            return self._return_sanitized()

        # A summary cut off by its output budget, or one holding no text,
        # would replace the turns it was asked to keep with less than they
        # said, so neither side changes: the history stays verbatim, as on
        # the adapter-failure path, and the event names why.
        defect = _summary_defect(earlier_summary) or _summary_defect(steps_summary)
        if defect is not None:
            _logger.warning(
                "Summarization LLM returned a %s summary. Returning verbatim history.",
                "cut-off"
                if defect is SummarizationReason.SUMMARY_TRUNCATED
                else "blank",
            )
            placeholder = Message(
                role="assistant",
                content=(
                    "<summarization unavailable: summary cut off by its output budget>"
                    if defect is SummarizationReason.SUMMARY_TRUNCATED
                    else "<summarization unavailable: empty summary>"
                ),
            )
            self._emit_summarized_event(
                dropped=(),
                kept=tuple(self.history),
                summary=placeholder,
                reason=defect,
            )
            if stripped_re_grounds:
                await self._apply_refresh_if_budget_allows()
            return self._return_sanitized()

        earlier_messages: Tuple[Message, ...] = ()
        if earlier_summary is not None:
            earlier_messages = self._summary_exchange(
                earlier_summary.content or "",
                preceding_role=earlier_roles[0],
                following_role=earlier_roles[1],
            )
        steps_messages: Tuple[Message, ...] = ()
        if steps_summary is not None:
            steps_messages = self._summary_exchange(
                steps_summary.content or "",
                preceding_role=steps_roles[0],
                following_role=steps_roles[1],
                steps=True,
            )
        re_grounded = await self._refresh_artifacts()

        # Reconstruct: the kept messages (pinned, and the request of the turn
        # in progress) in original order, the earlier-turns summary before
        # the request and the steps summary after the request's kept
        # messages, then last_n. Append re-grounds only when they do not
        # push the history back over budget (otherwise every subsequent read
        # would re-LLM).
        base_history = (
            kept_before
            + list(earlier_messages)
            + kept_from_request
            + list(steps_messages)
            + last_n
        )
        if re_grounded and not self._needs_compaction(base_history + re_grounded):
            new_history = base_history + re_grounded
        else:
            if re_grounded:
                _logger.warning(
                    "Skipping %d re-ground message(s): would exceed compaction budget.",
                    len(re_grounded),
                )
            new_history = base_history
        self.history = new_history
        self._sync_pinned_count()

        if self._over_token_budget() and not self._over_message_limit():
            snipped_all, post_snip = self._cheap_snip_messages(self.history)
            if post_snip:
                self.history = snipped_all
                self._sync_pinned_count()

        if triggered_by_tokens:
            reason = SummarizationReason.TOKEN_BUDGET_EXCEEDED
        else:
            reason = SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED

        # One event per summary, each with the original messages it
        # replaced (the summarizer read their snipped copies).
        for summary_messages, dropped in (
            (earlier_messages, earlier),
            (steps_messages, steps),
        ):
            if not summary_messages:
                continue
            self._emit_summarized_event(
                dropped=tuple(dropped),
                kept=tuple(self.history),
                summary=next(
                    m for m in summary_messages if has_marker(m, SUMMARY_BODY_KEY)
                ),
                reason=reason,
            )

        return self._return_sanitized()

    async def _summarize(self, messages: Sequence[Message]) -> Message:
        """Ask the summarizer model for a summary of messages; its errors propagate.

        The transcript labels each line by what the message is
        (_transcript_label), and the request is [system, user], passed
        through coalesce_user_turns like every request fairlib composes.
        """
        summarization_content = "\n".join(
            f"{_transcript_label(m)}: {m.content}" for m in messages
        )
        return await self.llm.ainvoke(
            coalesce_user_turns(
                [
                    Message(
                        role="system",
                        content="You are a conversation summarizer. Please provide a concise summary of the following exchange.",
                    ),
                    Message(role="user", content=summarization_content),
                ]
            ),
            **self.generation_options,
        )

    def _emit_summarized_event(
        self,
        dropped: tuple[Message, ...],
        kept: tuple[Message, ...],
        summary: Message,
        reason: SummarizationReason,
    ) -> None:
        """Construct and emit the summarization event on the bus.

        No-op when no bus is wired. The bus handles subscriber-exception
        isolation itself, so a misbehaving consumer cannot break the agent loop.
        """
        if self.events is None:
            return
        event = MemorySummarizedEvent(
            dropped=dropped,
            kept=kept,
            summary=summary,
            reason=reason,
        )
        self.events.emit(event)

    def stored_history(self) -> List[Message]:
        """Return a copy of the stored history, before any compaction or sanitizing."""
        return list(self.history)

    def replace_history(self, messages: Sequence[Message]) -> None:
        """Replace the stored history with messages and recount the pinned ones."""
        history = list(messages)
        for index, item in enumerate(history):
            if not exact_isinstance(item, Message):
                raise ConfigurationError(
                    f"replace_history entry {index} is {type_name(item)}, not a Message."
                )
        self.history = history
        self._message_token_cache.clear()
        self._sync_pinned_count()

    def clear(self) -> None:
        """Clears the conversation history."""
        self.history = []
        self._message_token_cache.clear()
        self._pinned_count = 0
        self._pinning_warning_active = False
