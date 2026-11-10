# <NOT_REVIEWED>
# fairlib/core/_option_values.py
"""The checks on a model option that read no adapter: its shape, and what it may hold.

A stop value, a response_schema value and the credential scan of construction
options. The option rule in model_options applies them to what an adapter declares,
and nothing here reaches the public surface.
"""

import json
import math
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, cast

from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import (
    CALL_ONLY_OPTION_NAMES,
    canonical_option_names,
    option_name_labels,
)
from fairlib.core.limits import exact_isinstance, exception_type_name, type_name
from fairlib.core.types import ModelCapabilities


def _normalize_option_key(key: str) -> str:
    """Collapse user spellings (apiKey, api-key, api.key) to one alphanumeric token."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", key).casefold() if ch.isalnum()
    )


_CREDENTIAL_OPTION_KEYS = frozenset(
    {
        "apikey",
        "authorization",
        "authtoken",
        "accesstoken",
        "bearer",
        "bearertoken",
        "cookie",
        "credentials",
        "credential",
        "hmackey",
        "proxyauthorization",
        "refreshtoken",
        "secret",
        "secretkey",
        "signingkey",
        "privatekey",
        "password",
        "passwd",
        "token",
        "auth",
    }
)


# Unambiguous credential tokens matched anywhere in the normalized key.
_CREDENTIAL_OPTION_TOKENS = (
    "secret",
    "password",
    "passwd",
    "apikey",
    "authorization",
    "credential",
)


_CREDENTIAL_OPTION_SUFFIXES = (
    "apikey",
    "authorization",
    "credentials",
    "credential",
    "password",
    "passwd",
    "token",
    "secretkey",
    "privatekey",
    "auth",
)


# Output / JSON schemas describe field names; they do not carry field values.
# Skipping the key skips the whole subtree (including nested credential-named
# values under a schema), so schema field names like properties.api_key stay
# exportable while a top-level authorization header is still refused.
_CREDENTIAL_OPTION_SKIP_KEYS = frozenset(
    {"responseschema", "responsejsonschema", "jsonschema", "schema"}
)


_MAX_OPTION_DEPTH = 64


_MAX_OPTION_NODES = 10_000


def credential_option_path(
    value: object,
    path: str = "options",
    stack: Optional[set[int]] = None,
    done: Optional[set[int]] = None,
    *,
    depth: int = 0,
    nodes: Optional[list] = None,
) -> Optional[str]:
    """Return the first nested option path whose key names a credential."""
    if type(value) not in {dict, list, tuple, str, int, float, bool, type(None)}:
        raise ConfigurationError(
            f"Persisted model option {path!r} must use plain JSON-compatible values."
        )
    if depth > _MAX_OPTION_DEPTH:
        raise ConfigurationError(
            f"Persisted model option {path!r} exceeds nesting depth {_MAX_OPTION_DEPTH}."
        )
    if stack is None:
        stack = set()
    if done is None:
        done = set()
    if nodes is None:
        nodes = [0]
    if type(value) is dict:
        oid = id(value)
        if oid in stack:
            raise ConfigurationError(f"Persisted model option {path!r} is cyclic.")
        if oid in done:
            return None
        stack.add(oid)
        nodes[0] += 1
        if nodes[0] > _MAX_OPTION_NODES:
            stack.remove(oid)
            raise ConfigurationError(
                f"Persisted model option {path!r} exceeds {_MAX_OPTION_NODES} nodes."
            )
        try:
            for key, nested in value.items():
                if type(key) is not str:
                    raise ConfigurationError(
                        f"Persisted model option {path!r} must use exact string keys."
                    )
                nested_path = f"{path}.{key}"
                normalized = _normalize_option_key(key)
                if normalized in _CREDENTIAL_OPTION_SKIP_KEYS:
                    # Schema subtrees hold field names, not secret values.
                    continue
                if (
                    normalized in _CREDENTIAL_OPTION_KEYS
                    or any(token in normalized for token in _CREDENTIAL_OPTION_TOKENS)
                    or any(
                        normalized.endswith(suffix)
                        for suffix in _CREDENTIAL_OPTION_SUFFIXES
                    )
                ):
                    return nested_path
                found = credential_option_path(
                    nested,
                    nested_path,
                    stack,
                    done,
                    depth=depth + 1,
                    nodes=nodes,
                )
                if found is not None:
                    return found
        finally:
            stack.remove(oid)
            done.add(oid)
    elif type(value) is list or type(value) is tuple:
        oid = id(value)
        if oid in stack:
            raise ConfigurationError(f"Persisted model option {path!r} is cyclic.")
        if oid in done:
            return None
        stack.add(oid)
        nodes[0] += 1
        if nodes[0] > _MAX_OPTION_NODES:
            stack.remove(oid)
            raise ConfigurationError(
                f"Persisted model option {path!r} exceeds {_MAX_OPTION_NODES} nodes."
            )
        try:
            for index, nested in enumerate(value):
                found = credential_option_path(
                    nested,
                    f"{path}[{index}]",
                    stack,
                    done,
                    depth=depth + 1,
                    nodes=nodes,
                )
                if found is not None:
                    return found
        finally:
            stack.remove(oid)
            done.add(oid)
    return None


def check_stop_value(adapter: str, value: object, name: str = "stop") -> None:
    """Refuse a stop value that is not a non-empty str or list of non-empty str."""
    if type(value) is str:
        if value:
            return
    elif type(value) is list or type(value) is tuple:
        items = cast(Sequence[object], value)
        if items and all(type(item) is str and item for item in items):
            return
    raise ConfigurationError(
        f"{adapter} refuses the {stop_label(name)} option: a stop value is a "
        f"non-empty str or a non-empty list of non-empty str, got {type_name(value)}."
    )


def stop_label(name: str) -> str:
    """The option name a stop refusal names: stop, or a synonym spelled as one.

    A synonym is a declared name, so it is rendered bounded and quoted like
    every other option name a refusal shows.
    """
    return "stop" if name == "stop" else f"{option_name_labels([name])} (stop)"


def schema_label(name: str) -> str:
    """The option name a response_schema refusal names, as stop_label does for stop."""
    if name == "response_schema":
        return name
    return f"{option_name_labels([name])} (response_schema)"


_JSON_LEAF_TYPES = (str, int, bool, type(None))


def check_response_schema_value(
    adapter: str, value: object, name: str = "response_schema"
) -> None:
    """Refuse a response_schema that is not a JSON Schema object made of JSON values.

    The value is an exact dict whose root type is the exact text object,
    built only of exact dicts with str keys, lists, str, int, bool, None and
    finite floats, at most _MAX_OPTION_DEPTH containers deep and
    _MAX_OPTION_NODES containers in all, with no container inside itself,
    that json.dumps writes with allow_nan=False. Every value is read by its
    exact type, so no method of the caller's objects runs. A refusal names
    the option and what is wrong, never the value.
    """
    label = schema_label(name)

    def refuse(reason: str) -> ConfigurationError:
        return ConfigurationError(
            f"{adapter} refuses the {label} option: a response_schema is a JSON "
            f"Schema dict whose root type is object; {reason}."
        )

    if type(value) is not dict:
        raise refuse(f"got {type_name(value)}")
    root = cast(Dict[object, object], value)
    root_type = root.get("type")
    if type(root_type) is not str or root_type != "object":
        raise refuse("its root type is not object")
    containers = [0]
    # The ids of the containers open on the path to the value read now, so
    # a container inside itself is refused rather than walked forever; a
    # container held at two places is read at each.
    path: Set[int] = set()

    def walk(item: object, depth: int) -> None:
        kind = type(item)
        if kind is dict or kind is list:
            if id(item) in path:
                raise refuse("a container holds itself")
            containers[0] += 1
            if depth > _MAX_OPTION_DEPTH:
                raise refuse(f"it nests deeper than {_MAX_OPTION_DEPTH} containers")
            if containers[0] > _MAX_OPTION_NODES:
                raise refuse(f"it holds more than {_MAX_OPTION_NODES} containers")
            path.add(id(item))
            try:
                if kind is dict:
                    for key, nested in cast(Dict[object, object], item).items():
                        if type(key) is not str:
                            raise refuse(f"a key is {type_name(key)}, not str")
                        walk(nested, depth + 1)
                else:
                    for nested in cast(List[object], item):
                        walk(nested, depth + 1)
            finally:
                path.discard(id(item))
        elif kind is float:
            if not math.isfinite(cast(float, item)):
                raise refuse("a number is not finite")
        elif kind not in _JSON_LEAF_TYPES:
            raise refuse(f"a value is {type_name(item)}, not a JSON value")

    walk(value, 1)
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise refuse(
            f"it cannot be written as JSON ({exception_type_name(exc)})"
        ) from exc


def check_stop_count(
    adapter: str, value: object, capabilities: ModelCapabilities, name: str = "stop"
) -> None:
    """Refuse a stop value holding more sequences than the model declares it takes."""
    limit = capabilities.max_stop_sequences
    if limit is None:
        return
    count = 1 if type(value) is str else len(cast(Sequence[object], value))
    if count > limit:
        noun = "sequence" if limit == 1 else "sequences"
        raise ConfigurationError(
            f"{adapter} refuses the {stop_label(name)} option: the model takes at "
            f"most {limit} stop {noun} per request, got {count}."
        )


def _stop_entries(value: object) -> List[str]:
    """The sequences of a stop value whose shape was checked: a str is one."""
    if type(value) is str:
        return [value]
    return list(cast(Sequence[str], value))


def merged_stop(
    adapter: str,
    values: Sequence[object],
    capabilities: ModelCapabilities,
    name: str = "stop",
) -> List[str]:
    """The stop layers combined in order, each sequence kept once at its first position.

    Each layer's value is checked for shape first; the merged list is then
    held to the record's max_stop_sequences, so stops configured on a model
    count against the limit together with a call's.

    Raises:
        ConfigurationError: When a layer's stop value has the wrong shape,
            or the merged list holds more sequences than the model takes.
    """
    merged: List[str] = []
    # The entries are exact str once their shape is checked, so a set keeps
    # the dedup linear in the total length rather than rescanning the list.
    seen: Set[str] = set()
    for value in values:
        check_stop_value(adapter, value, name)
        for entry in _stop_entries(value):
            if entry not in seen:
                seen.add(entry)
                merged.append(entry)
    limit = capabilities.max_stop_sequences
    if limit is not None and len(merged) > limit:
        noun = "sequence" if limit == 1 else "sequences"
        raise ConfigurationError(
            f"{adapter} refuses the {stop_label(name)} option: the model takes at "
            f"most {limit} stop {noun} per request, got {len(merged)} once the "
            "stops configured on the model, the run and the call are combined."
        )
    return merged


def checked_option_shape(owner: str, options: object) -> Dict[str, Any]:
    """Return construction options as a plain dict, refusing what needs no adapter to see.

    None is no options. owner names what the options belong to, for the refusal.
    A call-only option under its neutral name is refused first: options set at
    construction apply to every call of the model, and a response_schema is one
    call's. The credential scan comes next, so a credential spelled as an option is
    named as one.

    Raises:
        ConfigurationError: When options is not a mapping, its names cannot be read,
            or an option is call-only or names a credential.
    """
    if options is None:
        return {}
    if not exact_isinstance(options, Mapping):
        raise ConfigurationError(
            f"{owner} options must be a mapping or None; got {type_name(options)}."
        )
    canonical = canonical_option_names(options, f"{owner} options")
    refuse_call_only(owner, canonical, {})
    credential_path = credential_option_path(canonical)
    if credential_path is not None:
        raise ConfigurationError(
            f"{owner} options must not contain credential field "
            f"{credential_path!r}; configure credentials through the adapter's "
            "dedicated constructor argument."
        )
    return canonical


def refuse_call_only(
    owner: str, options: Mapping[str, Any], aliases: Mapping[str, str]
) -> None:
    """Refuse a call-only option, read through aliases, as a construction option."""
    call_only = sorted(
        name for name in options if aliases.get(name, name) in CALL_ONLY_OPTION_NAMES
    )
    if call_only:
        raise ConfigurationError(
            f"{owner} refuses {option_name_labels(call_only)} as a "
            "construction option: it is a per-call option, passed with the "
            "one call it shapes, never applied to every call of a model."
        )
