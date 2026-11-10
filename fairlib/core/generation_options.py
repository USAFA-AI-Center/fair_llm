# <NOT_REVIEWED>
# fairlib/core/generation_options.py
"""The provider-neutral generation options an agent run may carry.

A run's generation options travel from SimpleAgent.arun through the planner
into every adapter's keyword arguments, so the names that may travel are a
contract of the agent channel, not of any one provider: the sampling,
budget, stop, and seed options every adapter aliases onto its own request.
Anything else (an SDK's transport or header parameters among them) is
refused at the channel's entry with a typed error, before any model call.
Keys are read through the base str type so a subclass cannot pass the
check under one name and travel under another; canonical_option_names is
that one reader, shared with every chat model's call entry. Adapters keep
their own per-call vocabularies for direct callers.

A call also takes the call-only neutral options of CALL_ONLY_OPTION_NAMES
(response_schema): a model declares and aliases them like the run names,
but a run's options and a model's construction options refuse them, since
a value there would apply to every model call the run or the model makes.
"""

from __future__ import annotations

import heapq
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any, Dict, Generator, Mapping, Optional, Sequence

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)

__all__ = [
    "CALL_ONLY_OPTION_NAMES",
    "CALL_OPTION_NAMES",
    "GENERATION_OPTION_NAMES",
    "canonical_option_names",
    "checked_generation_options",
    "current_generation_options",
    "generation_options_scope",
    "option_name_labels",
]

GENERATION_OPTION_NAMES: frozenset[str] = frozenset(
    {
        "frequency_penalty",
        "max_tokens",
        "presence_penalty",
        "seed",
        "stop",
        "temperature",
        "top_k",
        "top_p",
    }
)

# The neutral options one model call may carry and a run or a construction
# may not. response_schema is a JSON Schema (a dict whose root type is
# object) the reply is constrained to; a planner sets it for the call it
# makes, and nothing else may apply it to a model's every call.
CALL_ONLY_OPTION_NAMES: frozenset[str] = frozenset({"response_schema"})

# The neutral names a model may declare and a call may carry: the run's
# generation options and the call-only ones.
CALL_OPTION_NAMES: frozenset[str] = GENERATION_OPTION_NAMES | CALL_ONLY_OPTION_NAMES

_OPTION_LABEL_CAP = 80
_OPTION_LIST_CAP = 5


def _option_label(name: object) -> str:
    """Render one offending option entry without running its methods."""
    if type(name) is str:
        return repr(bounded(name, _OPTION_LABEL_CAP))
    return f"<{type_name(name)}>"


def option_name_labels(entries: Sequence[object]) -> str:
    """Render offending option entries with a fixed cap on how many are shown.

    A refusal's size stays independent of how many names the caller
    supplied: each label is bounded, only the first few in sorted order
    are rendered, and the rest are counted rather than listed. A str is
    quoted through repr, so a control character shows escaped; anything
    else is named by its type, never rendered.
    """
    shown = heapq.nsmallest(_OPTION_LIST_CAP, (_option_label(e) for e in entries))
    rest = len(entries) - _OPTION_LIST_CAP
    listed = ", ".join(shown)
    return f"{listed} (+{rest} more)" if rest > 0 else listed


def canonical_option_names(
    options: Mapping[str, Any], owner: str = "options"
) -> Dict[str, Any]:
    """Return the options as a plain dict keyed by base str names.

    This is the one place a caller's option names are read. Each name is
    read through the base str type, so every later check, alias, and lookup
    sees the same name the provider is sent, whatever the key object's own
    equality says. Two keys that read as the same name are refused rather
    than letting insertion order pick the value that travels.

    Args:
        options: The caller's option mapping.
        owner: What the options belong to, for the refusal message.

    Raises:
        ConfigurationError: When the mapping's iteration raises or yields
            something that is not a name and a value, a key is not a str,
            or two keys read as the same name.
    """
    # The mapping is the caller's object: its own iteration may raise and
    # the entries it yields may not be pairs, and a raw exception must not
    # cross this boundary, so the unpacking happens inside the guard too.
    try:
        items = [(key, value) for key, value in options.items()]
    except Exception as exc:  # noqa: BLE001 - the mapping is caller data
        raise ConfigurationError(
            f"{owner} could not be read: {exception_text(exc)}"
        ) from exc
    canonical: Dict[str, Any] = {}
    for key, value in items:
        if not exact_isinstance(key, str):
            raise ConfigurationError(f"{owner} keys must be str; got {type_name(key)}.")
        name = exact_str(key)
        if name in canonical:
            raise ConfigurationError(f"{owner} name the option {name} twice.")
        canonical[name] = value
    return canonical


def checked_generation_options(
    options: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return a plain dict of the run's generation options, or refuse them.

    Raises:
        ConfigurationError: When options is not a mapping, its iteration
            raises or yields something that is not a name and a value, a
            key is not a str, two keys read as the same name, or a name is
            outside GENERATION_OPTION_NAMES.
    """
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise ConfigurationError(
            "generation_options must be a mapping of option names to values; "
            f"got {type_name(options)}."
        )
    checked = canonical_option_names(options, "generation_options")
    refused = [name for name in checked if name not in GENERATION_OPTION_NAMES]
    if refused:
        raise ConfigurationError(
            "generation_options may carry provider-neutral generation options "
            f"only ({', '.join(sorted(GENERATION_OPTION_NAMES))}); refused: "
            f"{option_name_labels(refused)}."
        )
    return checked


_EMPTY: Mapping[str, Any] = MappingProxyType({})

_RUN_OPTIONS: ContextVar[Mapping[str, Any]] = ContextVar(
    "fairlib_run_generation_options", default=_EMPTY
)


def current_generation_options() -> Mapping[str, Any]:
    """The generation options of the run in progress, read-only; empty outside a run.

    ChatModel applies them under each call's own keyword arguments,
    so every model call a run causes carries them without its caller
    reading anything.
    """
    return _RUN_OPTIONS.get()


@contextmanager
def generation_options_scope(
    options: Optional[Mapping[str, Any]],
) -> Generator[Mapping[str, Any], None, None]:
    """Make options the current run's generation options for the block.

    None keeps the enclosing scope's options, so an agent run inside another
    (a delegated worker) carries its parent's. A mapping is checked by
    checked_generation_options and replaces them for the block. The scope
    is a context variable: it follows the block's tasks and the threads the
    framework starts for it, and is restored on exit. A thread started
    without a copy of the context (a bare threading.Thread, an executor
    submit) runs outside the scope, so asyncio.to_thread or
    contextvars.copy_context carries it there. A list value is copied on
    entry, so a caller changing its list afterwards does not change the run.

    Raises:
        ConfigurationError: When options is not a mapping of names in
            GENERATION_OPTION_NAMES.
    """
    if options is None:
        yield _RUN_OPTIONS.get()
        return
    checked = MappingProxyType(
        {
            name: list(value) if exact_isinstance(value, list) else value
            for name, value in checked_generation_options(options).items()
        }
    )
    token = _RUN_OPTIONS.set(checked)
    try:
        yield checked
    finally:
        _RUN_OPTIONS.reset(token)
