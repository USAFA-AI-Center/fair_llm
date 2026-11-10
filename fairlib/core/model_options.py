# <NOT_REVIEWED>
# fairlib/core/model_options.py
"""The option rule: which options a call or a construction carries, by what an adapter declares.

ChatModel runs these on each entry, and nothing here reaches the public surface.
"""

from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple, cast

from fairlib.core._model_gates import declared_capabilities
from fairlib.core._option_values import (
    check_response_schema_value,
    check_stop_count,
    check_stop_value,
    merged_stop,
    refuse_call_only,
    schema_label,
)
from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.generation_options import (
    CALL_OPTION_NAMES,
    canonical_option_names,
    current_generation_options,
    option_name_labels,
)
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)

# The most of a model's response_schema refusal reason a refusal quotes.
_SCHEMA_REASON_CHARS = 500


# Transport settings an SDK takes beside the generation options. They
# change where or how a request travels, not what the model generates, so
# no adapter accepts them as options, whatever it declares.
_TRANSPORT_OPTION_NAMES = frozenset(
    {
        "base_url",
        "extra_body",
        "extra_headers",
        "extra_query",
        "headers",
        "http_options",
        "timeout",
    }
)


def provider_option_names(model: AbstractModelAdapter) -> frozenset[str]:
    """The model's declared provider option names, read by exact type.

    Anything but a frozenset of exact str declares none, and a transport
    setting is never a provider name.
    """
    names: object = type(model).provider_option_names
    if type(names) is not frozenset:
        return frozenset()
    return frozenset(
        exact_str(name)
        for name in names
        if type(name) is str and name not in _TRANSPORT_OPTION_NAMES
    )


def provider_option_aliases(
    model: AbstractModelAdapter, provider_names: frozenset[str]
) -> Dict[str, str]:
    """The model's declared provider synonyms of neutral options, read by exact type.

    A declaration is a dict or a read-only mapping proxy of exact str to
    exact str. Each synonym is one of the model's provider option names and
    not a neutral name; each target is a neutral option name a call may
    carry (a generation option or a call-only one). A
    declaration that breaks this is refused rather than read as none, since
    a synonym dropped here would carry its value past the neutral option's
    checks.

    Raises:
        ConfigurationError: Naming the adapter class and the broken entry.
    """
    declared: object = type(model).provider_option_aliases
    adapter = type_name(model)
    if type(declared) is not dict and type(declared) is not MappingProxyType:
        raise ConfigurationError(
            f"{adapter} provider_option_aliases must be a mapping of provider "
            f"option names to neutral option names, got {type_name(declared)}."
        )
    try:
        # A proxy's read runs the wrapped mapping's own methods, which a
        # declaration may define to raise; that is refused typed, never
        # raised raw out of the option check.
        entries = list(dict(cast(Mapping[object, object], declared)).items())
    except Exception as exc:  # noqa: BLE001 - a hostile declaration is refused
        raise ConfigurationError(
            f"{adapter} provider_option_aliases could not be read: "
            f"{exception_type_name(exc)}."
        ) from exc
    aliases: Dict[str, str] = {}
    for synonym, target in entries:
        if type(synonym) is not str or type(target) is not str:
            raise ConfigurationError(
                f"{adapter} provider_option_aliases must map a str provider name "
                f"to a str neutral option name, got {type_name(synonym)} -> "
                f"{type_name(target)}."
            )
        if synonym in CALL_OPTION_NAMES:
            raise ConfigurationError(
                f"{adapter} provider_option_aliases declares the neutral name "
                f"{option_name_labels([synonym])} as a synonym; a synonym is a "
                "provider name."
            )
        if synonym not in provider_names:
            raise ConfigurationError(
                f"{adapter} provider_option_aliases declares "
                f"{option_name_labels([synonym])}, which is not one of its "
                "provider_option_names."
            )
        if target not in CALL_OPTION_NAMES:
            raise ConfigurationError(
                f"{adapter} provider_option_aliases maps "
                f"{option_name_labels([synonym])} to {option_name_labels([target])}, "
                "which is not a neutral option name."
            )
        aliases[exact_str(synonym)] = exact_str(target)
    return aliases


def checked_call_options(
    model: AbstractModelAdapter, kwargs: Mapping[str, Any]
) -> Dict[str, Any]:
    """Return a call's options keyed by base str names, or refuse them.

    Every call entry rebinds its keyword arguments to this result
    before reading them, so each alias, lookup, and SDK argument that
    follows sees the name the check saw, whatever the caller's key
    object says about its own equality. The options of the run in
    progress (current_generation_options) are applied under the call's
    own keywords through merged_option_layers, a call keyword winning
    per name except stop, whose sequences add to the run's in one list
    (the call's own after the run's, each kept once), so every model
    call a run causes carries them. The call's own options and the
    merged ones are each held to the option rule of
    checked_option_names, so a run option this model does not carry is
    refused, never dropped.

    Raises:
        ConfigurationError: When a key is not a str, two keys read as
            the same name, or a name breaks the option rule.
    """
    options = canonical_option_names(kwargs, f"{type_name(model)} call options")
    checked_option_names(model, options)
    # A run's options are neutral names only, so its stop is spelled stop
    # and the layer rule adds a call's stop to it.
    merged = checked_option_names(
        model, merged_option_layers(model, current_generation_options(), options)
    )
    schema = _response_schema_entry(model, merged)
    if schema is not None:
        _refuse_inexpressible_schema(model, schema[0], schema[1])
    return merged


def _response_schema_entry(
    model: AbstractModelAdapter, options: Mapping[str, Any]
) -> Optional[Tuple[str, Any]]:
    """The name and value of the response_schema options carry, under any spelling.

    The option rule allows one spelling per call, so the first name
    that is response_schema or a declared synonym of it is the one.
    """
    aliases = provider_option_aliases(model, provider_option_names(model))
    for name, value in options.items():
        if aliases.get(name, name) == "response_schema":
            return name, value
    return None


def _refuse_inexpressible_schema(
    model: AbstractModelAdapter, name: str, schema: Any
) -> None:
    """Refuse a call's schema when response_schema_refusal gives a reason.

    The reason is the model's own text, read as an exact str and
    bounded; a refusal method that raises anything but a fairlib error,
    or returns anything but None or a str, is refused typed too.

    Raises:
        ConfigurationError: Naming the option and the model's reason.
    """
    adapter = type_name(model)
    try:
        reason = model.response_schema_refusal(schema)
    except Exception as exc:  # noqa: BLE001 - a refusal method is adapter code
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"{adapter} could not judge the {schema_label(name)} option: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if reason is None:
        return
    text = (
        bounded(exact_str(reason), _SCHEMA_REASON_CHARS)
        if exact_isinstance(reason, str)
        else f"its refusal check returned {type_name(reason)}"
    )
    raise ConfigurationError(
        f"{adapter} refuses the {schema_label(name)} option: {text}"
    )


def call_response_schema(
    model: AbstractModelAdapter, options: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Pop the call's response_schema from options, under any spelling, and return it.

    options are a call's checked options (checked_call_options), so the
    schema is held to its value rule and to response_schema_refusal
    already, and at most one spelling (the neutral name or a declared
    synonym) is present. It is returned as passed, and the request event states
    the call carried it. None when the call carries none.
    """
    entry = _response_schema_entry(model, options)
    if entry is None:
        return None
    return cast(Dict[str, Any], options.pop(entry[0]))


def merged_option_layers(
    model: AbstractModelAdapter, *layers: Mapping[str, Any], stop_name: str = "stop"
) -> Dict[str, Any]:
    """Merge option layers given earliest first; stop sequences add up.

    Construction options merge with a call's checked options through this one
    rule: a later layer's value wins per name, except the stop entry (named
    stop_name, the spelling each layer carries it under), which is every layer's stop
    sequences combined in layer order, each kept once at its first
    position. The layers are construction (options or a constructor
    keyword), then the call's checked options, which already carry the
    run's (checked_call_options). Each layer's stop is checked for
    shape and the merged list is held to max_stop_sequences, so a stop
    configured on the model counts against the limit with the call's.

    Raises:
        ConfigurationError: When a layer's stop value has the wrong shape,
            or the merged stop list holds more sequences than the model
            declares it takes. Nothing has been sent.
    """
    merged: Dict[str, Any] = {}
    stops: List[object] = []
    for layer in layers:
        merged.update(layer)
        if stop_name in layer:
            stops.append(layer[stop_name])
    if stops:
        merged[stop_name] = merged_stop(
            type_name(model), stops, declared_capabilities(model), stop_name
        )
    return merged


def checked_persisted_options(
    model: AbstractModelAdapter, options: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate the options checked_option_shape returned, by what model declares.

    A call-only option under a declared synonym is refused, since that is what the
    shape's check cannot see; persisted options are the constructor's own and never
    take a run's options.

    Raises:
        ConfigurationError: When an option is call-only or breaks the option rule.
    """
    aliases = provider_option_aliases(model, provider_option_names(model))
    refuse_call_only(type_name(model), options, aliases)
    return checked_option_names(model, options)


def checked_option_names(
    model: AbstractModelAdapter, options: Dict[str, Any]
) -> Dict[str, Any]:
    """Return options whose names the model carries, or refuse them.

    A name is carried when it is a neutral generation option the model
    declares in its capabilities (the way it declares input_media), or a
    provider-specific name in provider_option_names. A neutral option
    the model does not declare, a transport setting (headers, a request
    body, a base URL, a call-time timeout), and any other name are
    refused on the typed channel, so a wiring error surfaces here
    rather than as a raw SDK error, a provider degradation, or a value
    the provider quietly ignores. A synonym of a neutral option the model
    does not declare is refused the same way, in the neutral option's name.
    A stop value is a non-empty str or a non-empty list of non-empty str,
    and holds at most the record's max_stop_sequences entries. A
    response_schema value is a JSON Schema dict whose root type is object
    (check_response_schema_value). A provider synonym declared in
    provider_option_aliases gets its neutral option's value checks, and a
    neutral option named together with a synonym of it, or two synonyms of
    one neutral option, are refused. A refusal names the option, never its
    value.

    Raises:
        ConfigurationError: When a name is not carried, a stop value
            has the wrong shape, it holds more stop sequences than the
            model declares it takes, a response_schema value is not a
            JSON Schema object, one generation option is spelled twice,
            or provider_option_aliases is malformed.
    """
    adapter = type_name(model)
    provider_names = provider_option_names(model)
    capabilities = declared_capabilities(model)
    carried = capabilities.generation_options
    transport = sorted(name for name in options if name in _TRANSPORT_OPTION_NAMES)
    if transport:
        raise ConfigurationError(
            f"{adapter} refuses the transport setting(s) "
            f"{option_name_labels(transport)} as options; a transport setting "
            "is not a generation option (timeout is a constructor argument)."
        )
    aliases = provider_option_aliases(model, provider_names)
    named = {aliases.get(name, name) for name in options} & CALL_OPTION_NAMES
    uncarried = named - carried
    if uncarried:
        raise ConfigurationError(
            f"{adapter} does not carry the generation "
            f"option(s) {', '.join(sorted(uncarried))}; it carries "
            f"{', '.join(sorted(carried)) or 'none'}."
        )
    unknown = sorted(
        name
        for name in options
        if name not in CALL_OPTION_NAMES and name not in provider_names
    )
    if unknown:
        raise ConfigurationError(
            f"{adapter} does not accept the option(s) "
            f"{option_name_labels(unknown)}; it accepts the generation options "
            "it declares and the provider names in its provider_option_names "
            f"({', '.join(sorted(provider_names)) or 'none'})."
        )
    spelled: Dict[str, List[str]] = {}
    for name in options:
        target = aliases.get(name, name)
        if target in CALL_OPTION_NAMES:
            spelled.setdefault(target, []).append(name)
    for target, names in sorted(spelled.items()):
        if len(names) > 1:
            # The neutral name leads, then the synonyms in sorted order.
            ordered = sorted(names, key=lambda name: (name != target, name))
            labels = " and ".join(option_name_labels([name]) for name in ordered)
            raise ConfigurationError(
                f"{adapter} refuses the options {labels} in one call: each "
                f"spells the generation option {target}; name one of them."
            )
    stop_names = spelled.get("stop", [])
    if stop_names:
        name = stop_names[0]
        check_stop_value(adapter, options[name], name)
        check_stop_count(adapter, options[name], capabilities, name)
    schema_names = spelled.get("response_schema", [])
    if schema_names:
        name = schema_names[0]
        check_response_schema_value(adapter, options[name], name)
    return options


def options_under_neutral_names(
    model: AbstractModelAdapter, options: Mapping[str, Any]
) -> Dict[str, Any]:
    """Return checked options with each declared synonym under the neutral name it spells.

    The option rule refuses two spellings of one option in one mapping, so no
    two names land on one. ChatModel holds every layer this way, so a layer's
    synonym outranks another layer's neutral name and stops add up across
    spellings, and an adapter's prepare reads one name for each neutral option.
    """
    aliases = provider_option_aliases(model, provider_option_names(model))
    return {aliases.get(name, name): value for name, value in options.items()}
