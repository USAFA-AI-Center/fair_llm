"""The provider-neutral generation options an agent run may carry.

A run's generation options travel from SimpleAgent.arun through the planner
into every adapter's keyword arguments, so the names that may travel are a
contract of the agent channel, not of any one provider: the sampling,
budget, stop, and seed options every adapter aliases onto its own request.
Anything else (an SDK's transport or header parameters among them) is
refused at the channel's entry with a typed error, before any model call.
Keys are read through the base str type so a subclass cannot pass the
check under one name and travel under another. Adapters keep their own
per-call vocabularies for direct callers; this module governs the agent
channel alone.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exact_isinstance, exact_str, exception_text

__all__ = ["GENERATION_OPTION_NAMES", "checked_generation_options"]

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


def checked_generation_options(
    options: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return a plain dict of the run's generation options, or refuse them.

    Raises:
        ConfigurationError: When options is not a mapping, its iteration
            raises or yields something that is not a name and a value, a
            key is not a str, or a name is outside GENERATION_OPTION_NAMES.
    """
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise ConfigurationError(
            "generation_options must be a mapping of option names to values; "
            f"got {type(options).__name__}."
        )
    # The mapping is the caller's object: its own iteration may raise and
    # the entries it yields may not be pairs, and a raw exception must not
    # cross this boundary, so the unpacking happens inside the guard too.
    try:
        items = [(key, value) for key, value in options.items()]
    except Exception as exc:  # noqa: BLE001 - the mapping is caller data
        raise ConfigurationError(
            f"generation_options could not be read: {exception_text(exc)}"
        ) from exc
    checked: Dict[str, Any] = {}
    refused = []
    for key, value in items:
        if not exact_isinstance(key, str):
            raise ConfigurationError(
                f"generation_options keys must be str; got {type(key).__name__}."
            )
        name = exact_str(key)
        if name not in GENERATION_OPTION_NAMES:
            refused.append(name)
            continue
        checked[name] = value
    if refused:
        raise ConfigurationError(
            "generation_options may carry provider-neutral generation options "
            f"only ({', '.join(sorted(GENERATION_OPTION_NAMES))}); refused: "
            f"{', '.join(sorted(refused))}."
        )
    return checked
