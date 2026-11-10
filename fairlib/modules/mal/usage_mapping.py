# <NOT_REVIEWED>
# fairlib/modules/mal/usage_mapping.py
"""Provider usage blocks mapped onto the Usage record, in one place.

Each provider reports token counts and a stop reason in its own shape and
vocabulary; this module holds those vocabularies so no other layer has to.
Every mapper reads an untrusted provider body with the drop-not-coerce
primitives from core/limits.py: a field is kept only when it already is
its slot's type, and a body carrying no usable field maps to None so an
absent usage block reads as absent. The overflow family (OpenAI "length",
Anthropic "max_tokens", Gemini "MAX_TOKENS", Ollama "length") maps to the
one DoneReason.LENGTH sentinel a caller branches on; the raw provider
string rides along.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Mapping, Optional

from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    optional_float,
    optional_int,
    optional_str,
)
from fairlib.core.message import DoneReason, Usage

__all__ = [
    "ANTHROPIC_STOP_REASONS",
    "GEMINI_FINISH_REASONS",
    "LOCAL_DONE_REASONS",
    "OLLAMA_DONE_REASONS",
    "OPENAI_FINISH_REASONS",
    "build_usage",
    "finished_usage",
    "stream_partial_usage",
    "usage_from_anthropic_response",
    "usage_from_gemini_response",
    "usage_from_local_counts",
    "usage_from_ollama_json",
    "usage_from_openai_json",
    "usage_from_openai_response",
]

OPENAI_FINISH_REASONS: Dict[str, DoneReason] = {
    "stop": DoneReason.STOP,
    "length": DoneReason.LENGTH,
    "tool_calls": DoneReason.TOOL_CALLS,
    "function_call": DoneReason.TOOL_CALLS,
    "content_filter": DoneReason.CONTENT_FILTER,
}

ANTHROPIC_STOP_REASONS: Dict[str, DoneReason] = {
    "end_turn": DoneReason.STOP,
    "stop_sequence": DoneReason.STOP,
    "max_tokens": DoneReason.LENGTH,
    "tool_use": DoneReason.TOOL_CALLS,
    "refusal": DoneReason.CONTENT_FILTER,
}

# Gemini reports its finish reason as an upper-case enum name. The safety
# family (blocked for safety, recitation, a blocklist, prohibited content
# or sensitive personal information) is the provider filtering content;
# a tool-call anomaly or any other name maps to OTHER with the raw name kept.
GEMINI_FINISH_REASONS: Dict[str, DoneReason] = {
    "STOP": DoneReason.STOP,
    "MAX_TOKENS": DoneReason.LENGTH,
    "SAFETY": DoneReason.CONTENT_FILTER,
    "RECITATION": DoneReason.CONTENT_FILTER,
    "BLOCKLIST": DoneReason.CONTENT_FILTER,
    "PROHIBITED_CONTENT": DoneReason.CONTENT_FILTER,
    "SPII": DoneReason.CONTENT_FILTER,
    "IMAGE_SAFETY": DoneReason.CONTENT_FILTER,
    "IMAGE_PROHIBITED_CONTENT": DoneReason.CONTENT_FILTER,
    "IMAGE_RECITATION": DoneReason.CONTENT_FILTER,
}

OLLAMA_DONE_REASONS: Dict[str, DoneReason] = {
    "stop": DoneReason.STOP,
    "length": DoneReason.LENGTH,
}

# The words an in-process runtime emits for its own stop reason.
LOCAL_DONE_REASONS: Dict[str, DoneReason] = {
    "stop": DoneReason.STOP,
    "length": DoneReason.LENGTH,
}


def build_usage(
    *,
    prompt_tokens: object = None,
    completion_tokens: object = None,
    total_duration_ms: object = None,
    model: object = None,
    raw_done_reason: object = None,
    vocabulary: Mapping[str, DoneReason],
) -> Optional[Usage]:
    """Build a Usage from untrusted scalars, or None when none is usable.

    Each value is kept only when it already is its slot's type (bool is
    never a count, an int wider than a machine word or a non-finite float
    is dropped); a raw stop reason is normalized through the provider's
    vocabulary, an unknown string mapping to OTHER with the raw text kept.
    """
    prompt = optional_int(prompt_tokens)
    completion = optional_int(completion_tokens)
    duration = optional_float(total_duration_ms)
    model_name = optional_str(model)
    raw_done = optional_str(raw_done_reason)
    if all(
        value is None for value in (prompt, completion, duration, model_name, raw_done)
    ):
        return None
    done_reason: Optional[DoneReason] = None
    if raw_done is not None:
        # The lookup key is the base str, so a subclass's own __hash__ or
        # __eq__ never runs inside the vocabulary lookup.
        done_reason = vocabulary.get(exact_str(raw_done), DoneReason.OTHER)
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_duration_ms=duration,
        model=model_name,
        done_reason=done_reason,
        raw_done_reason=raw_done,
    )


def finished_usage(usage: Optional[Usage]) -> Usage:
    """The Usage a finished reply states: a reason the provider left absent reads as OTHER.

    A mapper keeps an absent reason absent, since a mid-stream usage has none. A
    reply that has finished ended somehow, so its Usage always names a reason, and
    its raw reason stays None.
    """
    if usage is None:
        return Usage(done_reason=DoneReason.OTHER)
    if usage.done_reason is not None:
        return usage
    return replace(usage, done_reason=DoneReason.OTHER)


def _attr(obj: object, name: str) -> object:
    """Read an attribute off an SDK object without trusting it to exist."""
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - a provider object is untrusted
        return None


def _item(mapping: object, key: str) -> object:
    """Read a key off a JSON body only when the body really is a dict."""
    if not exact_isinstance(mapping, dict):
        return None
    return mapping.get(key)


def _first_choice(response: object) -> object:
    """Return choices[0] of an OpenAI-shaped response, object or dict."""
    choices = (
        _item(response, "choices")
        if exact_isinstance(response, dict)
        else _attr(response, "choices")
    )
    # Length and the first item are read through the base list, so a list
    # subclass cannot lie about either.
    if exact_isinstance(choices, list) and list.__len__(choices) > 0:
        return list.__getitem__(choices, 0)
    return None


def usage_from_openai_response(response: object) -> Optional[Usage]:
    """Map an OpenAI SDK chat completion (usage, finish_reason, model)."""
    usage = _attr(response, "usage")
    choice = _first_choice(response)
    return build_usage(
        prompt_tokens=_attr(usage, "prompt_tokens"),
        completion_tokens=_attr(usage, "completion_tokens"),
        model=_attr(response, "model"),
        raw_done_reason=_attr(choice, "finish_reason"),
        vocabulary=OPENAI_FINISH_REASONS,
    )


class OpenAIStreamTally:
    """What an OpenAI chunk stream reports along the way: text, finish reason, usage.

    With stream_options include_usage the API sends the usage record on a
    final chunk with no choices, after the chunk that carries the finish
    reason; the tally keeps both so the stream's last Message carries one
    Usage. Every read goes through the same guarded accessors as a one-shot
    response.
    """

    def __init__(self) -> None:
        self._finish: object = None
        self._usage: object = None
        self._model: object = None
        self._refusal: list[str] = []

    def text(self, chunk: object) -> str:
        """The chunk's content delta ("" for none), recording what else it reports."""
        model = _attr(chunk, "model")
        if model is not None:
            self._model = model
        usage = _attr(chunk, "usage")
        if usage is not None:
            self._usage = usage
        choice = _first_choice(chunk)
        if choice is None:
            return ""
        finish = _attr(choice, "finish_reason")
        if finish is not None:
            self._finish = finish
        delta = _attr(choice, "delta")
        refusal = _attr(delta, "refusal")
        if exact_isinstance(refusal, str):
            self._refusal.append(exact_str(refusal))
        content = _attr(delta, "content")
        return exact_str(content) if exact_isinstance(content, str) else ""

    def refusal(self) -> Optional[str]:
        """The refusal text the stream's deltas carried, or None when they carried none."""
        return "".join(self._refusal) or None

    def usage(self) -> Optional[Usage]:
        """The stream's Usage, or None when it reported nothing usable."""
        return build_usage(
            prompt_tokens=_attr(self._usage, "prompt_tokens"),
            completion_tokens=_attr(self._usage, "completion_tokens"),
            model=self._model,
            raw_done_reason=self._finish,
            vocabulary=OPENAI_FINISH_REASONS,
        )


def usage_from_openai_json(body: Any) -> Optional[Usage]:
    """Map an OpenAI-shaped JSON body, as an OpenAI-compatible server returns it."""
    usage = _item(body, "usage")
    choice = _first_choice(body)
    return build_usage(
        prompt_tokens=_item(usage, "prompt_tokens"),
        completion_tokens=_item(usage, "completion_tokens"),
        model=_item(body, "model"),
        raw_done_reason=_item(choice, "finish_reason"),
        vocabulary=OPENAI_FINISH_REASONS,
    )


def usage_from_anthropic_response(response: object) -> Optional[Usage]:
    """Map an Anthropic SDK message (usage.input_tokens/output_tokens, stop_reason, model)."""
    usage = _attr(response, "usage")
    return build_usage(
        prompt_tokens=_attr(usage, "input_tokens"),
        completion_tokens=_attr(usage, "output_tokens"),
        model=_attr(response, "model"),
        raw_done_reason=_attr(response, "stop_reason"),
        vocabulary=ANTHROPIC_STOP_REASONS,
    )


def _enum_name(value: object) -> object:
    """The plain string behind an SDK enum member, or the value itself.

    A str-valued Enum member would ride into the Usage record as the member
    object; its value attribute is the plain str the record carries and
    the vocabulary is keyed by. A value with no such attribute is returned
    as it is.
    """
    name = _attr(value, "value")
    return value if name is None else name


def _first_candidate(response: object) -> object:
    """Return candidates[0] of a Gemini response, read through the base list."""
    candidates = _attr(response, "candidates")
    if exact_isinstance(candidates, list) and list.__len__(candidates) > 0:
        return list.__getitem__(candidates, 0)
    return None


def usage_from_gemini_response(response: object) -> Optional[Usage]:
    """Map a google-genai response (usage_metadata, finish_reason, model_version).

    Completion tokens are the candidate tokens plus any thinking tokens
    the model spent, since both are generated output the provider bills;
    a response that reports neither maps completion to None.
    """
    usage = _attr(response, "usage_metadata")
    candidate_tokens = optional_int(_attr(usage, "candidates_token_count"))
    thought_tokens = optional_int(_attr(usage, "thoughts_token_count"))
    completion: Optional[int] = None
    if candidate_tokens is not None or thought_tokens is not None:
        # optional_int admits an int subclass, whose own operators must not
        # run here; the sum is computed on the base ints.
        candidates = 0 if candidate_tokens is None else int.__index__(candidate_tokens)
        thoughts = 0 if thought_tokens is None else int.__index__(thought_tokens)
        completion = candidates + thoughts
    return build_usage(
        prompt_tokens=_attr(usage, "prompt_token_count"),
        completion_tokens=completion,
        model=_attr(response, "model_version"),
        raw_done_reason=_enum_name(_attr(_first_candidate(response), "finish_reason")),
        vocabulary=GEMINI_FINISH_REASONS,
    )


def usage_from_ollama_json(body: Any) -> Optional[Usage]:
    """Map an Ollama chat body (prompt_eval_count, eval_count, total_duration ns, done_reason).

    The body is the one-shot reply or the terminal chunk of a stream; both
    carry the same top-level fields. Ollama reports nanoseconds; the
    record carries milliseconds.
    """
    total_duration = optional_float(_item(body, "total_duration"))
    return build_usage(
        prompt_tokens=_item(body, "prompt_eval_count"),
        completion_tokens=_item(body, "eval_count"),
        total_duration_ms=(
            total_duration / 1e6 if total_duration is not None else None
        ),
        model=_item(body, "model"),
        raw_done_reason=_item(body, "done_reason"),
        vocabulary=OLLAMA_DONE_REASONS,
    )


def usage_from_local_counts(
    *,
    prompt_tokens: object,
    completion_tokens: object,
    max_new_tokens: object,
    model: object,
    ended_on_its_own: bool = False,
) -> Optional[Usage]:
    """Build the Usage of a model run in-process, from the runtime's own counts.

    A local runtime is its own provider: the counts come from the model's
    tokenizer, and the stop reason is LENGTH when the completion filled the
    configured generation budget and STOP otherwise; ended_on_its_own (the
    last generated id ends a reply) makes it STOP even at the budget. The
    raw reason is the same word, since there is no provider string to
    preserve.
    """
    completion = optional_int(completion_tokens)
    budget = optional_int(max_new_tokens)
    raw_done: Optional[str] = None
    if completion is not None:
        hit_budget = (
            not ended_on_its_own
            and budget is not None
            and budget > 0
            and completion >= budget
        )
        raw_done = "length" if hit_budget else "stop"
    elif ended_on_its_own:
        # Known to have ended on its own (a stop string or an end id) even
        # when the completion could not be counted.
        raw_done = "stop"
    return build_usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion,
        model=model,
        raw_done_reason=raw_done,
        vocabulary=LOCAL_DONE_REASONS,
    )


def stream_partial_usage(
    reported: Optional[Usage], previous: Optional[Usage]
) -> Optional[Usage]:
    """The partial usage a stream yields for a mid-stream provider chunk, or None.

    A streaming adapter yields the usage it has read so far, on a chunk
    with empty content, so a stream that fails before its end is charged
    what the provider counted. reported is the usage one provider chunk
    carries and previous the last partial already yielded. reported is a
    partial when it names no stop reason (the terminal chunk's usage is
    the final record, never a partial), holds at least one token count, and
    changed a count since previous without breaking the cumulative rule: a
    count that was an int stays an int and never decreases.
    """
    if reported is None:
        return None
    if reported.done_reason is not None or reported.raw_done_reason is not None:
        return None
    counts = (reported.prompt_tokens, reported.completion_tokens)
    if counts == (None, None):
        return None
    if previous is not None:
        before = (previous.prompt_tokens, previous.completion_tokens)
        if counts == before:
            return None
        for now, then in zip(counts, before):
            if then is not None and (now is None or now < then):
                return None
    return reported
