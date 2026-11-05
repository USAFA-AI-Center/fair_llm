# <NOT_REVIEWED>
"""The compactors fairlib ships, each one change a view asks of its log."""

from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import DegradedResponseEvent
from fairlib.core.generation_options import checked_generation_options
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.memory import AbstractArtifactReGrounder
from fairlib.core.limits import (
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    DoneReason,
    Message,
    Provenance,
    coalesce_user_turns,
)
from fairlib.core.session_log import TranscriptView, ViewGroup
from fairlib.core.session_records import Compaction, RangeCause
from fairlib.modules.memory._compaction_text import (
    SUMMARY_BANNER_CLOSE,
    SUMMARY_BANNER_OPEN,
    clean_untrusted_body,
)

_logger = get_logger(__name__)


def _window(groups: Sequence[ViewGroup], max_size: int) -> Optional[Compaction]:
    """Return the trim that brings groups within max_size messages, or None.

    It drops groups oldest first and never the newest. A request or pinned
    group in the span stays in the view, which the log keeps after the trim.
    """
    size = sum(len(group.messages) for group in groups)
    stop = 0
    for index, group in enumerate(groups[:-1]):
        if size <= max_size:
            break
        if not (group.request or group.pinned):
            size -= len(group.messages)
            stop = index + 1
    if stop == 0:
        return None
    return Compaction(0, stop, cause="trim")


class WindowCompactor(Compactor):
    """Keeps a view near max_size messages by dropping its oldest groups.

    max_size is a target: a trim takes whole groups, a step with its
    observations among them, and keeps the request of the turn in progress,
    every pinned group and the newest group, so a window too small for those
    reads over its size.

    Raises:
        ConfigurationError: max_size is not a whole number of at least 2.
    """

    def __init__(self, max_size: int = 20) -> None:
        self.max_size: int = exact_int(max_size, "WindowCompactor max_size", minimum=2)

    @property
    def id(self) -> str:
        """The name "window"."""
        return "window"

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        """Return the trim that brings view within max_size, or None when it fits."""
        return _window(view.groups, self.max_size)


_PINNING_WARNING_FRACTION = 0.8

# The user turn that pairs with the summary of earlier turns, so roles
# alternate, and the acknowledgement that follows a summary the newest
# groups would otherwise meet as two assistant turns in a row.
_SUMMARY_USER_PROMPT = (
    "Please provide a brief recap of our earlier conversation turns "
    "that were compacted above."
)
_SUMMARY_ACK_PROMPT = "Understood, continuing from the compacted summary above."

# The framing of the summary of the steps already taken for the request of
# the turn in progress, which follows that request.
_STEPS_SUMMARY_LEAD = "Steps already taken for the request above:"
_STEPS_SUMMARY_USER_PROMPT = (
    "Please summarize the steps already taken for the request above that "
    "were compacted."
)
_STEPS_SUMMARY_ACK_PROMPT = (
    "Continue the request above from where these steps left off."
)

_SUMMARIZER_INSTRUCTION = (
    "You are a conversation summarizer. Please provide a concise summary of "
    "the following exchange."
)


def _flat(parts: Iterable[Sequence[Message]]) -> List[Message]:
    return [message for part in parts for message in part]


def _transcript_label(message: Message) -> str:
    """The label a message carries in the transcript the summarizer reads.

    An observation reads "observation" and a correction "correction", by
    their provenance, whatever role they are stored in; any other message
    reads as its role, so tool output is never labelled system.
    """
    if message.provenance is Provenance.OBSERVATION:
        return "observation"
    if message.provenance is Provenance.CORRECTION:
        return "correction"
    return message.role


def _snip_text(content: str, keep_chars: int) -> str:
    """Return content with its middle snipped when longer than keep_chars.

    A head and a tail stay, so a tool result's status line and final value
    survive; the middle becomes an ASCII marker naming how many characters
    went.
    """
    if keep_chars < 1 or len(content) <= keep_chars:
        return content
    head = keep_chars // 2
    tail = keep_chars - head
    omitted = len(content) - keep_chars
    return f"{content[:head]}...[snipped {omitted} chars]...{content[-tail:]}"


def _summary_refusal(reply: Message) -> Optional[DegradedResponse]:
    """The error a summarizer reply raises when it cannot replace what it summarizes.

    A reply whose usage reports done_reason LENGTH was cut off by its output
    budget, and one whose content holds no text says nothing; a reply with no
    usage is judged by its content.
    """
    usage = reply.usage
    if usage is not None and usage.done_reason is DoneReason.LENGTH:
        why = "was cut off by its output budget"
    elif not exact_str(reply.text).strip():
        why = "held no text"
    else:
        return None
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        f"The summary {why}, so the view is kept as it reads.",
    )


@dataclass
class _Call:
    """What one compact call holds: token estimates by message, the
    re-grounder's reply, and the fallbacks already published."""

    token_cache: Dict[int, Tuple[Message, int]] = field(default_factory=dict)
    refreshed: Optional[List[Message]] = None
    zero_estimate_warned: bool = False
    degraded: Set[str] = field(default_factory=set)


class _Layout(NamedTuple):
    """Where one call's summaries go: the earlier turns before the request,
    its steps after it, with the groups kept around them."""

    kept_before: List[Message]
    earlier_at: List[int]
    earlier: List[Message]
    kept_from_request: List[Message]
    steps_at: List[int]
    steps: List[Message]
    last_n: List[Message]
    earlier_roles: Tuple[Optional[str], Optional[str]]
    steps_roles: Tuple[Optional[str], Optional[str]]


class SummarizingCompactor(Compactor):
    """Replaces the older groups of a view with a summary its model writes.

    It compacts a view holding more than max_history_length messages, or,
    with max_context_tokens set, one whose estimated tokens plus
    overhead_token_count pass that budget. Each call returns one Compaction
    over the whole view holding the list the view then reads: re-ground
    messages of an earlier compaction stripped, long tool observations
    snipped, the earlier turns summarized before the request of the turn in
    progress and that request's own steps summarized after it, the newest
    groups holding at least messages_to_keep_at_end messages kept as they
    are, and the re-grounder's fresh messages appended when they fit. The
    request group and every pinned group are kept whole and verbatim, a
    pinned observation never snipped. A summary goes in as a user and
    assistant exchange with Provenance.SUMMARY, so roles keep alternating.

    compact raises, and the log records nothing, when the summarizer model
    fails (AdapterError, or CapabilityDeniedError when its capability bag
    denies it) or its summary was cut off by its output budget or held no
    text (DegradedResponse). A re-grounder or token estimate that fails
    falls back, and the fallback is published on the bound bus as a
    DegradedResponseEvent naming it.
    """

    def __init__(
        self,
        llm: ChatModel,
        max_history_length: int = 10,
        messages_to_keep_at_end: int = 4,
        *,
        max_context_tokens: Optional[int] = None,
        overhead_token_count: int = 0,
        observation_snip_chars: Optional[int] = None,
        artifact_re_grounder: Optional[AbstractArtifactReGrounder] = None,
        max_summary_chars: Optional[int] = None,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Hold the summarizer model and the limits that start a compaction.

        Args:
            llm: The chat model that writes the summaries.
            max_history_length: The messages a view may hold before it compacts.
            messages_to_keep_at_end: The newest messages kept verbatim; the
                group holding the oldest of them is kept whole.
            max_context_tokens: A token budget that also starts a compaction
                when the view's estimate plus overhead_token_count passes it.
            overhead_token_count: The tokens outside the view (system prompt,
                tool catalog) counted against max_context_tokens.
            observation_snip_chars: The characters kept, head and tail, of a
                long observation outside a pinned group; 0 never snips. None
                reads limits.memory.observation_snip_chars.
            artifact_re_grounder: Fresh artifact text appended after a
                compaction strips the earlier one.
            max_summary_chars: The cap on a summary's body; 0 is no cap. None
                reads limits.memory.max_summary_chars.
            generation_options: Provider-neutral options for the summarizer's
                own calls, each winning over the same option of a run in
                progress.

        Raises:
            ConfigurationError: When llm is not a ChatModel, a generation
                option is outside the provider-neutral vocabulary, or a limit
                is out of range.
        """
        from fairlib.core.config import resolve_setting

        self.llm = checked_chat_model(llm, "SummarizingCompactor")
        self.generation_options: Dict[str, Any] = checked_generation_options(
            generation_options
        )
        self.max_history_length = max_history_length
        self.messages_to_keep_at_end = messages_to_keep_at_end
        self.max_context_tokens = max_context_tokens
        self.overhead_token_count = overhead_token_count
        snip = resolve_setting(
            observation_snip_chars, "limits", "memory", "observation_snip_chars"
        )
        self.observation_snip_chars = exact_int(
            0 if snip is None else snip, "SummarizingCompactor observation_snip_chars"
        )
        self.artifact_re_grounder = artifact_re_grounder
        cap = resolve_setting(
            max_summary_chars, "limits", "memory", "max_summary_chars"
        )
        self.max_summary_chars = exact_int(
            0 if cap is None else cap, "SummarizingCompactor max_summary_chars"
        )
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
        self._events: Optional[AgentEventBus] = None
        # The warning on pinning is edge-triggered: it fires when the pinned
        # count reaches the threshold and again only after it falls below.
        self._pinning_warning_active = False

    @property
    def id(self) -> str:
        """The name "summarizing"."""
        return "summarizing"

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Route the summarizer model's events and the fallbacks to events; None detaches."""
        previous = self._events
        if previous is events:
            return
        if events is not None:
            self.llm.bind_event_bus(events)
        if previous is not None:
            self.llm.unbind_event_bus(previous)
        self._events = events

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        """Return the one Compaction that brings view within its limits, or None."""
        call = _Call()
        groups = view.groups
        history = _flat([group.messages for group in groups])
        self._check_pinning(history)
        if not self._needs_compaction(call, history):
            return None
        if not history:
            _logger.warning(
                "Compaction needed but the view is empty (overhead_token_count "
                "may exceed max_context_tokens)."
            )
            return None
        held = [group.request or group.pinned for group in groups]
        parts = [
            list(group.messages)
            if keep
            else [m for m in group.messages if m.provenance is not Provenance.RE_GROUND]
            for group, keep in zip(groups, held)
        ]
        stripped = len(_flat(parts)) < len(history)
        cause: Optional[RangeCause] = "re-ground" if stripped else None
        if not self._needs_compaction(call, _flat(parts)):
            return await self._settled(call, groups, parts, cause, stripped)

        message_over = self._over_message_limit(_flat(parts))
        token_over = self._over_token_budget(call, _flat(parts))
        # Over the token budget, long observations are snipped everywhere a
        # snip may reach, the newest groups included, since an oversized tool
        # result often sits there.
        if token_over:
            snipped = self._snipped(parts, held, range(len(parts)))
            if snipped != parts:
                parts, cause = snipped, "snip"
                prospective = _flat(parts) + await self._refresh(call)
                if not self._needs_compaction(call, prospective):
                    return Compaction(0, len(groups), tuple(prospective), "snip")
                message_over = self._over_message_limit(_flat(parts))
                token_over = self._over_token_budget(call, _flat(parts))

        layout = self._layout(groups, parts, held)
        if not layout.earlier and not layout.steps:
            return await self._settled(call, groups, parts, cause, stripped)
        if message_over and not self._shrinks(layout, parts):
            return await self._settled(call, groups, parts, cause, stripped)

        # The cheap pass: long observations of the groups a summary would
        # replace are snipped, and that may be enough on its own.
        summarized_at = layout.earlier_at + layout.steps_at
        snipped = self._snipped(parts, held, summarized_at)
        if snipped != parts:
            prospective = _flat(snipped) + await self._refresh(call)
            if not self._needs_compaction(call, prospective):
                return Compaction(0, len(groups), tuple(prospective), "snip")
        summarizable = _flat(snipped[i] for i in summarized_at)
        # Over the token budget alone with only summaries to summarize, the
        # newest groups hold the tokens and another summary cannot help.
        if (
            token_over
            and not message_over
            and summarizable
            and all(m.provenance is Provenance.SUMMARY for m in summarizable)
        ):
            if self._needs_compaction(call, _flat(parts)):
                _logger.warning(
                    "Token budget still exceeded; the summarizable part is "
                    "summaries already and the newest groups hold the tokens."
                )
            return await self._settled(call, groups, parts, cause, stripped)

        earlier_exchange, steps_exchange = await self._summaries(layout, snipped)
        compacted = (
            layout.kept_before
            + list(earlier_exchange)
            + layout.kept_from_request
            + list(steps_exchange)
            + layout.last_n
        )
        return await self._finished(call, len(groups), compacted, parts, held)

    def _layout(
        self,
        groups: Sequence[ViewGroup],
        parts: List[List[Message]],
        held: Sequence[bool],
    ) -> _Layout:
        """Where the summaries go: the earlier turns before the request, its steps after it."""
        tail = self._tail_start(parts)
        request = next((i for i in range(tail) if groups[i].request), None)
        split = tail if request is None else request
        kept_before = _flat(parts[i] for i in range(split) if held[i])
        kept_from_request = (
            []
            if request is None
            else _flat(parts[i] for i in range(request, tail) if held[i])
        )
        last_n = _flat(parts[tail:])
        following = (kept_from_request + last_n)[:1]
        earlier_at = [i for i in range(split) if not held[i]]
        steps_at = (
            []
            if request is None
            else [i for i in range(request + 1, tail) if not held[i]]
        )
        return _Layout(
            kept_before=kept_before,
            earlier_at=earlier_at,
            earlier=_flat(parts[i] for i in earlier_at),
            kept_from_request=kept_from_request,
            steps_at=steps_at,
            steps=_flat(parts[i] for i in steps_at),
            last_n=last_n,
            earlier_roles=(
                kept_before[-1].role if kept_before else None,
                following[0].role if following else None,
            ),
            steps_roles=(
                kept_from_request[-1].role if kept_from_request else None,
                last_n[0].role if last_n else None,
            ),
        )

    def _shrinks(self, layout: _Layout, parts: List[List[Message]]) -> bool:
        """Whether the summaries would leave fewer messages than parts holds.

        When the newest groups cover nearly all of the view, a summary would
        only replace the summary before it, so the view stays until new turns
        move groups out of the tail.
        """
        prospective_len = (
            len(layout.kept_before) + len(layout.kept_from_request) + len(layout.last_n)
        )
        if layout.earlier:
            prospective_len += len(self._exchange("", *layout.earlier_roles)[0])
        if layout.steps:
            exchange = self._exchange("", *layout.steps_roles, steps=True)
            prospective_len += len(exchange[0])
        return prospective_len < len(_flat(parts))

    async def _summaries(
        self, layout: _Layout, snipped: List[List[Message]]
    ) -> Tuple[Tuple[Message, ...], Tuple[Message, ...]]:
        """The framed summary of the earlier turns and of the request's steps.

        Both are asked for before anything changes, so a failure of either
        leaves the view as it reads.

        Raises:
            DegradedResponse: When a summary is cut off or holds no text.
        """
        earlier_reply = (
            await self._summarize(_flat(snipped[i] for i in layout.earlier_at))
            if layout.earlier
            else None
        )
        steps_reply = (
            await self._summarize(_flat(snipped[i] for i in layout.steps_at))
            if layout.steps
            else None
        )
        for reply in (earlier_reply, steps_reply):
            refusal = None if reply is None else _summary_refusal(reply)
            if refusal is not None:
                raise refusal
        earlier_exchange: Tuple[Message, ...] = ()
        if earlier_reply is not None:
            earlier_exchange, _ = self._exchange(
                earlier_reply.text or "", *layout.earlier_roles
            )
        steps_exchange: Tuple[Message, ...] = ()
        if steps_reply is not None:
            steps_exchange, _ = self._exchange(
                steps_reply.text or "", *layout.steps_roles, steps=True
            )
        return earlier_exchange, steps_exchange

    async def _finished(
        self,
        call: _Call,
        group_count: int,
        compacted: List[Message],
        parts: List[List[Message]],
        held: Sequence[bool],
    ) -> Compaction:
        """The summarized view with fresh re-grounds when they fit, snipped when still over."""
        re_grounded = await self._refresh(call)
        if re_grounded and not self._needs_compaction(call, compacted + re_grounded):
            compacted += re_grounded
        elif re_grounded:
            _logger.warning(
                "Skipping %d re-ground message(s): would exceed compaction budget.",
                len(re_grounded),
            )
        if self._over_token_budget(call, compacted) and not self._over_message_limit(
            compacted
        ):
            held_ids = {id(m) for part, keep in zip(parts, held) if keep for m in part}
            compacted = [m if id(m) in held_ids else self._snip(m) for m in compacted]
        return Compaction(0, group_count, tuple(compacted), "compaction")

    async def _settled(
        self,
        call: _Call,
        groups: Sequence[ViewGroup],
        parts: List[List[Message]],
        cause: Optional[RangeCause],
        stripped: bool,
    ) -> Optional[Compaction]:
        """The Compaction of what this call changed short of a summary, or None.

        A strip of earlier re-ground messages is followed by fresh ones when
        they fit.
        """
        history = _flat(parts)
        if stripped:
            re_grounded = await self._refresh(call)
            if re_grounded and not self._needs_compaction(call, history + re_grounded):
                history += re_grounded
            elif re_grounded:
                _logger.warning(
                    "Skipping %d re-ground message(s) after strip: would exceed budget.",
                    len(re_grounded),
                )
        if cause is None:
            return None
        return Compaction(0, len(groups), tuple(history), cause)

    def _tail_start(self, parts: Sequence[Sequence[Message]]) -> int:
        """The index of the first group of the newest messages_to_keep_at_end messages."""
        if self.messages_to_keep_at_end <= 0:
            return len(parts)
        count = 0
        for index in range(len(parts) - 1, -1, -1):
            count += len(parts[index])
            if count >= self.messages_to_keep_at_end:
                return index
        return 0

    def _snip(self, message: Message) -> Message:
        """message with its text snipped when it is a long observation."""
        if (
            self.observation_snip_chars > 0
            and message.provenance is Provenance.OBSERVATION
            and len(message.text or "") > self.observation_snip_chars
        ):
            return message.with_text(
                _snip_text(message.text or "", self.observation_snip_chars)
            )
        return message

    def _snipped(
        self,
        parts: List[List[Message]],
        held: Sequence[bool],
        reach: Sequence[int],
    ) -> List[List[Message]]:
        """parts with the long observations of the groups in reach snipped.

        A group held whole, the request's or a pinned one, is never snipped.
        """
        out = list(parts)
        for index in reach:
            if not held[index]:
                out[index] = [self._snip(message) for message in parts[index]]
        return out

    def _exchange(
        self,
        body: str,
        preceding_role: Optional[str],
        following_role: Optional[str],
        *,
        steps: bool = False,
    ) -> Tuple[Tuple[Message, ...], Message]:
        """The summary exchange for body, framed for the roles around it, and its body.

        A user and assistant exchange where alternation allows; a lone user
        summary before an assistant turn; a lone assistant summary after a
        user turn. steps frames the summary of the request's own steps, which
        follows that request. body is model output, so it is capped at
        max_summary_chars, stripped of invisible characters and of banner
        lookalikes before it is framed.
        """
        text = clean_untrusted_body(body, self.max_summary_chars)
        if steps:
            text = f"{_STEPS_SUMMARY_LEAD}\n{text}"
        ack_prompt = _STEPS_SUMMARY_ACK_PROMPT if steps else _SUMMARY_ACK_PROMPT
        user_prompt = _STEPS_SUMMARY_USER_PROMPT if steps else _SUMMARY_USER_PROMPT
        content = f"{SUMMARY_BANNER_OPEN}\n{text}\n{SUMMARY_BANNER_CLOSE}"
        origin = Provenance.SUMMARY
        if preceding_role != "user" and following_role == "assistant":
            summary = Message.user(content, provenance=origin)
            return (summary,), summary
        summary = Message.assistant(content, provenance=origin)
        if following_role == "assistant":
            return (summary, Message.user(ack_prompt, provenance=origin)), summary
        if preceding_role == "user":
            return (summary,), summary
        return (Message.user(user_prompt, provenance=origin), summary), summary

    async def _summarize(self, messages: Sequence[Message]) -> Message:
        """Ask the summarizer model for a summary of messages; its errors propagate."""
        transcript = "\n".join(f"{_transcript_label(m)}: {m.text}" for m in messages)
        return await self.llm.ainvoke(
            coalesce_user_turns(
                [Message.system(_SUMMARIZER_INSTRUCTION), Message.user(transcript)]
            ),
            **self.generation_options,
        )

    async def _refresh(self, call: _Call) -> List[Message]:
        """The re-grounder's fresh messages, asked once per call; a failure gives none."""
        if self.artifact_re_grounder is None:
            return []
        if call.refreshed is not None:
            return call.refreshed
        try:
            refreshed = list(await self.artifact_re_grounder.arefresh())
        except Exception as exc:
            _logger.warning(
                "Artifact re-grounder failed after compaction: %s. Continuing without refresh.",
                exception_text(exc),
            )
            self._degrade(call, "artifact_re_grounder", exc)
            refreshed = []
        marked: List[Message] = []
        for message in refreshed:
            if not exact_isinstance(message, Message):
                _logger.warning(
                    "Artifact re-grounder returned %s, not a Message; skipping.",
                    type_name(message),
                )
                continue
            # A re-ground message is replaced by the next compaction, so it is
            # never pinned: a pin is never dropped.
            marked.append(
                replace(message, importance="normal", provenance=Provenance.RE_GROUND)
            )
        call.refreshed = marked
        return marked

    def _degrade(self, call: _Call, plugin: str, exc: BaseException) -> None:
        """Publish, once per call, that plugin failed and its fallback ran."""
        if plugin in call.degraded:
            return
        call.degraded.add(plugin)
        if self._events is not None:
            self._events.emit(
                DegradedResponseEvent(
                    kind=DegradedResponse.Kind.UNKNOWN.value,
                    provider=None,
                    retryable=False,
                    should_compress=False,
                    retry_after=None,
                    status_code=None,
                    message=(
                        f"SummarizingCompactor {plugin} failed and its fallback "
                        f"ran: {exception_text(exc)}"
                    ),
                )
            )

    def _check_pinning(self, history: Sequence[Message]) -> None:
        """Warn once when the pinned messages reach 80 percent of max_history_length."""
        pinned = sum(1 for m in history if m.importance == "pinned")
        is_over = pinned >= _PINNING_WARNING_FRACTION * self.max_history_length
        if is_over and not self._pinning_warning_active:
            _logger.warning(
                "Pinned message count (%d) reached 80%% of max_history_length (%d). ",
                pinned,
                self.max_history_length,
            )
        self._pinning_warning_active = is_over

    def _estimate_text_tokens(self, call: _Call, text: str) -> int:
        """The model's token estimate of text, or len // 4 when it cannot give one."""
        try:
            estimated = int(self.llm.estimate_token_count(text))
        except Exception as exc:
            _logger.warning(
                "estimate_token_count failed (%s); using len//4 fallback.",
                exception_text(exc),
            )
            self._degrade(call, "estimate_token_count", exc)
            return len(text) // 4
        if estimated < 0:
            _logger.warning(
                "estimate_token_count returned %s; using len//4 fallback.", estimated
            )
            return len(text) // 4
        # Zero is valid for very short text under len//4-style estimators.
        if estimated == 0 and len(text) > 12:
            if not call.zero_estimate_warned:
                _logger.warning(
                    "estimate_token_count returned 0 for long text; using len//4 fallback."
                )
                call.zero_estimate_warned = True
            return max(1, len(text) // 4)
        return estimated

    def _message_tokens(self, call: _Call, message: Message) -> int:
        entry = call.token_cache.get(id(message))
        if entry is not None and entry[0] is message:
            return entry[1]
        tokens = self._estimate_text_tokens(call, message.text or "")
        call.token_cache[id(message)] = (message, tokens)
        return tokens

    def _over_message_limit(self, messages: Sequence[Message]) -> bool:
        return len(messages) > self.max_history_length

    def _over_token_budget(self, call: _Call, messages: Sequence[Message]) -> bool:
        if self.max_context_tokens is None:
            return False
        tokens = sum(self._message_tokens(call, m) for m in messages)
        return tokens + self.overhead_token_count > self.max_context_tokens

    def _needs_compaction(self, call: _Call, messages: Sequence[Message]) -> bool:
        return self._over_message_limit(messages) or self._over_token_budget(
            call, messages
        )
