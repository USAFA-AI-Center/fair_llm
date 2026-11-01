# <NOT_REVIEWED>
"""The checks every model call passes before it reaches a provider.

ChatModel runs them on each of its entries, in the order a request is settled:
the context-window warning, the capability gate, the call's options, the
response schema, the merge with the construction options, the message roles and
tool turns, the media, and the control-token neutralizing. Each function takes
the model or adapter whose declarations it reads, and nothing here reaches the
public surface.
"""

import dataclasses
import json
import math
import re
import unicodedata
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Pattern,
    Protocol,
    Sequence,
    Set,
    Tuple,
    TypeGuard,
    cast,
)

from fairlib.core._tool_call_data import plain_tool_call_data
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    FairlibError,
)
from fairlib.core.events import CapabilityDeniedEvent, FairlibEvent
from fairlib.core.generation_options import (
    CALL_ONLY_OPTION_NAMES,
    GENERATION_OPTION_NAMES,
    canonical_option_names,
    current_generation_options,
    option_name_labels,
)
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    ROLE_VOCABULARY,
    Block,
    MediaBlock,
    Message,
    Role,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    tool_turn_violation,
)
from fairlib.core.security_context import enforce_model_capability_for_llm
from fairlib.core.types import ModelCapabilities

if TYPE_CHECKING:
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.event_bus import AgentEventBus

logger = get_logger(__name__)


class _Declaring(Protocol):
    """What the gates read of a model or an adapter; class declarations are read by type."""

    def get_model_capabilities(self) -> ModelCapabilities: ...

    def control_token_texts(self) -> frozenset[str]: ...

    def estimate_token_count(self, text: str) -> int: ...

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]: ...


# The neutral names a model may declare and a call may carry: the run's
# generation options and the call-only ones.
_CALL_OPTION_NAMES: frozenset[str] = GENERATION_OPTION_NAMES | CALL_ONLY_OPTION_NAMES


def _is_role(name: str) -> TypeGuard[Role]:
    """Whether name is one of fairlib's Role names."""
    return name in ROLE_VOCABULARY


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
# The most of a model's response_schema refusal reason a refusal quotes.
_SCHEMA_REASON_CHARS = 500


def _credential_option_path(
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
                found = _credential_option_path(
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
                found = _credential_option_path(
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


def provider_option_names(model: object) -> frozenset[str]:
    """The model's declared provider option names, read by exact type.

    Anything but a frozenset of exact str declares none, and a transport
    setting is never a provider name.
    """
    names = getattr(type(model), "provider_option_names", frozenset())
    if type(names) is not frozenset:
        return frozenset()
    return frozenset(
        exact_str(name)
        for name in names
        if type(name) is str and name not in _TRANSPORT_OPTION_NAMES
    )


def provider_option_aliases(
    model: object, provider_names: frozenset[str]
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
    declared = getattr(type(model), "provider_option_aliases", None)
    if declared is None:
        return {}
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
        if synonym in _CALL_OPTION_NAMES:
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
        if target not in _CALL_OPTION_NAMES:
            raise ConfigurationError(
                f"{adapter} provider_option_aliases maps "
                f"{option_name_labels([synonym])} to {option_name_labels([target])}, "
                "which is not a neutral option name."
            )
        aliases[exact_str(synonym)] = exact_str(target)
    return aliases


def _check_stop_value(adapter: str, value: object, name: str = "stop") -> None:
    """Refuse a stop value that is not a non-empty str or list of non-empty str."""
    if type(value) is str:
        if value:
            return
    elif type(value) is list or type(value) is tuple:
        items = cast(Sequence[object], value)
        if items and all(type(item) is str and item for item in items):
            return
    raise ConfigurationError(
        f"{adapter} refuses the {_stop_label(name)} option: a stop value is a "
        f"non-empty str or a non-empty list of non-empty str, got {type_name(value)}."
    )


def _stop_label(name: str) -> str:
    """The option name a stop refusal names: stop, or a synonym spelled as one.

    A synonym is a declared name, so it is rendered bounded and quoted like
    every other option name a refusal shows.
    """
    return "stop" if name == "stop" else f"{option_name_labels([name])} (stop)"


def _schema_label(name: str) -> str:
    """The option name a response_schema refusal names, as _stop_label does for stop."""
    if name == "response_schema":
        return name
    return f"{option_name_labels([name])} (response_schema)"


_JSON_LEAF_TYPES = (str, int, bool, type(None))


def _check_response_schema_value(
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
    label = _schema_label(name)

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


def _stop_sequence_limit(capabilities: object) -> Optional[int]:
    """The record's max_stop_sequences when it is an exact positive int, else None.

    Read by exact type, so a forged record's value never runs its own
    methods and a value the constructor would refuse reads as no limit, the
    way a forged generation_options reads as no declaration.
    """
    limit = getattr(capabilities, "max_stop_sequences", None)
    if type(limit) is int and limit > 0:
        return limit
    return None


def concurrency_floor(capabilities: object) -> Optional[int]:
    """The record's guaranteed_concurrent_calls when it is an exact positive int, None when None.

    Read by exact type, like _stop_sequence_limit, so a forged record's
    value never runs its own methods. A value the constructor would refuse
    (not an int, not positive, wider than 64 bits) is not read as a floor
    or as no floor: it is refused, so a forged declaration is reported
    rather than taken at its word.

    Raises:
        ConfigurationError: When the value is neither a positive int of at
            most 64 bits nor None.
    """
    floor = getattr(capabilities, "guaranteed_concurrent_calls", None)
    if floor is None:
        return None
    if type(floor) is int and floor > 0 and int.bit_length(floor) <= 64:
        return floor
    raise ConfigurationError(
        "guaranteed_concurrent_calls is not a positive int or None"
    )


def _check_stop_count(
    adapter: str, value: object, capabilities: object, name: str = "stop"
) -> None:
    """Refuse a stop value holding more sequences than the model declares it takes."""
    limit = _stop_sequence_limit(capabilities)
    if limit is None:
        return
    count = 1 if type(value) is str else len(cast(Sequence[object], value))
    if count > limit:
        noun = "sequence" if limit == 1 else "sequences"
        raise ConfigurationError(
            f"{adapter} refuses the {_stop_label(name)} option: the model takes at "
            f"most {limit} stop {noun} per request, got {count}."
        )


def _stop_entries(value: object) -> List[str]:
    """The sequences of a stop value whose shape was checked: a str is one."""
    if type(value) is str:
        return [value]
    return list(cast(Sequence[str], value))


def _merged_stop(
    adapter: str, values: Sequence[object], capabilities: object, name: str = "stop"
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
        _check_stop_value(adapter, value, name)
        for entry in _stop_entries(value):
            if entry not in seen:
                seen.add(entry)
                merged.append(entry)
    limit = _stop_sequence_limit(capabilities)
    if limit is not None and len(merged) > limit:
        noun = "sequence" if limit == 1 else "sequences"
        raise ConfigurationError(
            f"{adapter} refuses the {_stop_label(name)} option: the model takes at "
            f"most {limit} stop {noun} per request, got {len(merged)} once the "
            "stops configured on the model, the run and the call are combined."
        )
    return merged


# A prefix-tree node: each next character maps to the node after it, or to
# _TEXT_END where a declared text ends.
_TEXT_END: Dict[str, Any] = {}
# The deepest nesting of branches the prefix-tree pattern is built with; a
# declaration that would nest deeper is matched by one flat alternation,
# which finds the same starts.
_PREFIX_TREE_DEPTH = 64


def _text_start_pattern(declared: frozenset[str]) -> Pattern[str]:
    """A lookahead that matches at every position where a declared text starts.

    The texts are laid out as a prefix tree, so the alternatives tried at a
    position are the next characters of the texts that share the prefix
    read so far: the cost at a position follows how many texts share a
    prefix there, not how many are declared. A text that a shorter declared
    text begins with is left out, because the lookahead asks only whether
    some text starts at a position and the shorter one already answers it.
    The positions it matches are those of one alternation of every
    declared text, which is used as it is for a declaration whose tree
    would nest deeper than _PREFIX_TREE_DEPTH branches.
    """
    tree: Dict[str, Any] = {}
    for text in sorted(declared, key=len):
        node = tree
        for index, character in enumerate(text):
            child = node.get(character)
            if child is _TEXT_END:
                break
            if index == len(text) - 1:
                node[character] = _TEXT_END
            else:
                if child is None:
                    child = node[character] = {}
                node = child

    def branches(node: Dict[str, Any], depth: int) -> Optional[str]:
        if depth > _PREFIX_TREE_DEPTH:
            return None
        alternatives = []
        for character in sorted(node):
            written = re.escape(character)
            child = node[character]
            while child is not _TEXT_END and len(child) == 1:
                ((character, child),) = child.items()
                written += re.escape(character)
            if child is not _TEXT_END:
                below = branches(child, depth + 1)
                if below is None:
                    return None
                written += below
            alternatives.append(written)
        if len(alternatives) == 1:
            return alternatives[0]
        return "(?:" + "|".join(alternatives) + ")"

    body = branches(tree, 1)
    if body is None:
        body = "(?:" + "|".join(map(re.escape, sorted(declared))) + ")"
    return re.compile("(?=" + body + ")")


def _space_after_first_characters(value: str, pattern: Pattern[str]) -> str:
    """Return value with an ASCII space after the first character of every text pattern finds.

    pattern matches, by a lookahead, at every position where a declared
    control-token text starts, nested and overlapping ones included.
    """
    cuts = sorted({match.start() + 1 for match in pattern.finditer(value)})
    if not cuts:
        return value
    return " ".join(
        value[start:end] for start, end in zip([0, *cuts], [*cuts, len(value)])
    )


def control_text_pattern(
    model: _Declaring,
    cached: Optional[Tuple[frozenset, Optional[Pattern[str]]]],
) -> Tuple[frozenset, Optional[Pattern[str]]]:
    """The declared control-token texts and their pattern; the pattern is None for none.

    The declaration is read on every call and checked: an exact frozenset of
    exact str, each holding at least two characters and no whitespace character
    (str.isspace). The pattern is a lookahead that matches at every position
    where a declared text starts, nested and overlapping ones included
    (_text_start_pattern, a prefix tree whose cost at a position does not grow
    with the number of declared texts, except a declaration nesting deeper than
    _PREFIX_TREE_DEPTH branches, which uses one flat alternation whose cost
    does). cached is the pair this returned before, returned again when the
    declaration has the same value, so an adapter that returns a fresh equal
    frozenset on every call compiles once.

    Raises:
        ConfigurationError: When the declaration refuses or breaks that shape,
            naming the adapter.
    """
    declared = model.control_token_texts()
    if cached is not None and type(declared) is frozenset and declared == cached[0]:
        return cached
    adapter = type_name(model)
    if type(declared) is not frozenset:
        raise ConfigurationError(
            f"{adapter}.control_token_texts returned a {type_name(declared)}; "
            "the control-token declaration is a frozenset of str."
        )
    for text in declared:
        if (
            type(text) is not str
            or len(text) < 2
            or any(character.isspace() for character in text)
        ):
            raise ConfigurationError(
                f"{adapter}.control_token_texts holds "
                f"{bounded(repr(text), _SCHEMA_REASON_CHARS)}; each control-token "
                "text is a str of at least two characters holding no whitespace."
            )
    return declared, _text_start_pattern(declared) if declared else None


def neutral_messages(
    model: _Declaring, pattern: Optional[Pattern[str]], messages: Sequence[Message]
) -> List[Message]:
    """Return messages with every declared control-token text made inert.

    Every occurrence of every declared text, nested and overlapping
    ones included, in a message's content, name and tool_call_id, and
    in a tool call's id, function name and every string of its
    arguments, keys included, gets an ASCII space after its first
    character (<|im_end|> becomes < |im_end|>), in one pass. A tool
    call is read as plain JSON data (plain_tool_call_data): a str
    subclass is read as its text, any mapping as a dict and any list or
    tuple as a tuple, and a value of any other type is refused rather
    than passed to the template.

    One pass leaves no declared text. A declared text found in the
    result holds no whitespace, so no written space: it lies within one
    stretch of the input between two neighbouring cuts (an end of the
    input counting as a cut) and starts there
    at some position s. The input holds it at s as well, so the pass
    cut at s + 1, which lies inside that stretch because the text holds
    at least two characters; but no cut lies inside a stretch between
    neighbouring cuts, so no such text exists. The result is scanned
    once more all the same, and a text that still holds a declared
    text is refused rather than sent. That proof is about one text.
    Message.text joins a message's blocks with nothing between them, so
    a declared text split across two blocks is whole only in the join;
    each rebuilt message's text is scanned too and such a message is
    refused, its blocks never merged. Text holding no declared text is
    returned byte for byte, and with no declared text the messages
    come back unchanged. pattern is what control_text_pattern read. It runs
    after checked_messages.

    Raises:
        ConfigurationError: When a tool call holds data that
            is not JSON data or two keys that read alike once
            neutralized, naming the message and the field, or when a text
            or a message's joined text still holds a declared text after
            its pass.
    """
    if pattern is None:
        return list(messages)

    def refuse_declared(value: str) -> str:
        if pattern.search(value) is not None:
            raise ConfigurationError(
                f"{type_name(model)}: a text still holds a declared control-token "
                "text after its pass; it is refused rather than sent."
            )
        return value

    def text(value: str) -> str:
        return refuse_declared(_space_after_first_characters(value, pattern))

    def optional(value: Optional[str]) -> Optional[str]:
        return None if value is None else text(value)

    neutral: List[Message] = []
    for index, message in enumerate(messages):
        blocks: List[Block] = []
        calls = 0
        for block in message.content:
            if isinstance(block, TextBlock):
                blocks.append(TextBlock(text(block.text)))
            elif isinstance(block, ThinkingBlock):
                blocks.append(dataclasses.replace(block, text=text(block.text)))
            elif isinstance(block, ToolResultBlock):
                blocks.append(
                    ToolResultBlock(
                        optional(block.tool_call_id),
                        optional(block.name),
                        text(block.content),
                    )
                )
            elif isinstance(block, ToolCallBlock):
                walked = plain_tool_call_data(
                    plain_data(
                        {
                            "id": block.id,
                            "function": {
                                "name": block.name,
                                "arguments": block.arguments,
                            },
                        }
                    ),
                    f"message {index} tool_calls[{calls}]",
                    text,
                )
                calls += 1
                function = walked["function"]
                blocks.append(
                    ToolCallBlock(walked["id"], function["name"], function["arguments"])
                )
            else:
                blocks.append(block)
        rebuilt = dataclasses.replace(message, content=tuple(blocks))
        refuse_declared(rebuilt.text)
        neutral.append(rebuilt)
    return neutral


def enforce_model_capability(
    model: "ChatModel",
    bound_buses: Optional[Dict[int, Tuple["AgentEventBus", int]]],
    emit: Callable[[FairlibEvent], None],
) -> None:
    """Deny the call when the bound capability bag does not grant this model.

    It runs at the start of invoke / ainvoke / stream / astream so every LLM
    entry point (planner, agent rewrite, summarizer, grading tools, direct
    acall) shares one seam. A denial is published
    as one CapabilityDeniedEvent (tool_name "") on every bus bound to
    this model, inside an agent run or outside one, and then raised; the
    error records those buses, so a dispatcher that catches it publishes
    only on a bus the model did not.
    """
    try:
        enforce_model_capability_for_llm(model)
    except CapabilityDeniedError as exc:
        buses = [bus for bus, _count in list((bound_buses or {}).values())]
        if buses:
            emit(
                CapabilityDeniedEvent(
                    grant_kind=exact_str(exc.grant_kind),
                    resource=exact_str(exc.resource),
                    tool_name="",
                    reason=exception_text(exc),
                )
            )
            exc._record_published(buses)
        raise


def refuse_images_without_vision(
    model: _Declaring, messages: Sequence[Message]
) -> None:
    """Raise when a message carries images this model cannot deliver.

    Image bytes are refused on the typed channel instead of silently
    dropped. input_media, when the
    capabilities declare it, names the media types the payload path
    carries, and any other is refused. Otherwise a model whose capabilities
    declare vision never refuses here; its payload path carries the images.

    Raises:
        ConfigurationError: When a message carries media the capabilities
            do not declare. The caller fixes the setup: a model that carries
            that media, or messages without it. Also when reading a
            message's media raises anything other than a fairlib error,
            which passes unchanged.
    """
    capabilities = model.get_model_capabilities()
    # Only an exact frozenset declares media and an exact True declares
    # vision, so a forged record's value never has its own methods run here.
    declared = capabilities.input_media
    if type(declared) is not frozenset:
        declared = None
    if declared is None and capabilities.vision is True:
        return
    for message in messages:
        try:
            if declared is not None:
                for block in message.content:
                    if exact_isinstance(block, MediaBlock) and (
                        block.media_type not in declared
                    ):
                        raise ConfigurationError(
                            f"{type(model).__name__} received a message carrying "
                            f"{bounded(block.media_type, 80)} media, which its "
                            "input_media does not declare; use a model that "
                            "carries it or send messages without it."
                        )
                continue
            images = message.images
        except Exception as exc:  # noqa: BLE001 - a Message subclass is caller code
            # A fairlib error from the read is trusted as it is; anything
            # else is refused typed, never raised raw out of the check.
            if exact_isinstance(exc, FairlibError):
                raise
            raise ConfigurationError(
                f"{type(model).__name__} could not read a message's images: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        # A Message stores images as a tuple; anything else was forged
        # past its constructor, and its own methods are not run to ask
        # whether it is empty.
        if type(images) is not tuple or tuple.__len__(images) > 0:
            raise ConfigurationError(
                f"{type(model).__name__} received a message carrying images "
                "but does not declare the vision capability; use a "
                "vision-capable model or send messages without images."
            )


def checked_messages(
    model: _Declaring, messages: Sequence[Message]
) -> Sequence[Message]:
    """Return messages unchanged when they keep the message-role contract, or refuse them.

    It runs on every entry, before any transport call. In order: every role is one of
    fairlib's Role names; only an assistant message carries tool_calls,
    so tool_calls on any other role is refused whatever the capabilities
    declare; system messages form a leading run only, so a system message
    after any non-system message is refused, never moved or sent in
    place; and the tool-turn rule of the model's capabilities holds.

    A model whose tool_results is False or None refuses every role "tool"
    message and every assistant message carrying tool_calls, and the
    refusal says which of the two it is; a model that declares it True
    refuses what tool_turn_violation reports (an
    unkeyed or unpaired tool turn, a malformed tool_calls entry).
    Nothing is reordered, merged or dropped. Adjacent same-role turns, a
    history ending on an assistant turn and an assistant call left
    unanswered are not refused here; the provider or the template
    refuses those, and the adapter types that refusal.

    Raises:
        ConfigurationError: Naming the adapter class, the index of the
            offending message and the rule. The caller fixes the request:
            system text mid-conversation goes in a user turn, and a tool
            result for a model without tool_results goes in a user turn.
    """
    adapter = type_name(model)
    began = False
    tool_messages_seen = False
    for index, message in enumerate(messages):
        role = message.role
        if type(role) is not str or not _is_role(role):
            raise ConfigurationError(
                f"{adapter} refused message {index}: its role is not one of "
                f"{', '.join(sorted(ROLE_VOCABULARY))}."
            )
        if role != "assistant" and message.tool_calls:
            raise ConfigurationError(
                f"{adapter} refused message {index}: a {role} message carrying "
                "tool_calls; only an assistant message carries tool_calls, "
                "whatever the model declares."
            )
        if role == "system":
            if began:
                raise ConfigurationError(
                    f"{adapter} refused message {index}: a system message after "
                    "a non-system message; system messages form a leading run "
                    "only, so send this text as a user turn."
                )
            continue
        began = True
        if role == "tool" or (role == "assistant" and message.tool_calls):
            tool_messages_seen = True
    if not tool_messages_seen:
        return messages
    # Only an exact True declares native tool results, so a forged
    # record's value never has its own truth method run here.
    declared = model.get_model_capabilities().tool_results
    if declared is not True:
        stated = (
            "has not yet stated whether it carries tool results, so until it "
            "does it takes"
            if declared is None
            else "does not declare the tool_results capability, so it carries"
        )
        for index, message in enumerate(messages):
            if message.role == "tool" or (
                message.role == "assistant" and message.tool_calls
            ):
                raise ConfigurationError(
                    f"{adapter} refused message {index}: the model {stated} "
                    "no role 'tool' message and no assistant tool_calls; send "
                    "the result as user text."
                )
    violation = tool_turn_violation(messages)
    if violation is not None:
        raise ConfigurationError(f"{adapter} refused {violation}.")
    return messages


def checked_call_options(
    model: _Declaring, kwargs: Mapping[str, Any]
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
    model: _Declaring, options: Mapping[str, Any]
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


def _refuse_inexpressible_schema(model: _Declaring, name: str, schema: Any) -> None:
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
            f"{adapter} could not judge the {_schema_label(name)} option: "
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
        f"{adapter} refuses the {_schema_label(name)} option: {text}"
    )


def call_response_schema(
    model: _Declaring, options: Dict[str, Any]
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
    model: _Declaring, *layers: Mapping[str, Any], stop_name: str = "stop"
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
        merged[stop_name] = _merged_stop(
            type_name(model), stops, model.get_model_capabilities(), stop_name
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
    _refuse_call_only(owner, canonical, {})
    credential_path = _credential_option_path(canonical)
    if credential_path is not None:
        raise ConfigurationError(
            f"{owner} options must not contain credential field "
            f"{credential_path!r}; configure credentials through the adapter's "
            "dedicated constructor argument."
        )
    return canonical


def _refuse_call_only(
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


def checked_persisted_options(
    model: _Declaring, options: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate the options checked_option_shape returned, by what model declares.

    A call-only option under a declared synonym is refused, since that is what the
    shape's check cannot see; persisted options are the constructor's own and never
    take a run's options.

    Raises:
        ConfigurationError: When an option is call-only or breaks the option rule.
    """
    aliases = provider_option_aliases(model, provider_option_names(model))
    _refuse_call_only(type_name(model), options, aliases)
    return checked_option_names(model, options)


def checked_option_names(model: _Declaring, options: Dict[str, Any]) -> Dict[str, Any]:
    """Return options whose names the model carries, or refuse them.

    A name is carried when it is a neutral generation option the model
    declares in its capabilities (the way it declares vision), or a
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
    (_check_response_schema_value). A provider synonym declared in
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
    capabilities = model.get_model_capabilities()
    declared = capabilities.generation_options
    # A record built by the constructor declares a frozenset of neutral
    # names. Anything else is a forged record that declares none, so no
    # neutral name is policed; the provider-name rule below still holds.
    forged = type(declared) is not frozenset
    carried = (
        set()
        if forged
        else {
            exact_str(name)
            for name in declared
            if type(name) is str and name in _CALL_OPTION_NAMES
        }
    )
    transport = sorted(name for name in options if name in _TRANSPORT_OPTION_NAMES)
    if transport:
        raise ConfigurationError(
            f"{adapter} refuses the transport setting(s) "
            f"{option_name_labels(transport)} as options; a transport setting "
            "is not a generation option (timeout is a constructor argument)."
        )
    aliases = provider_option_aliases(model, provider_names)
    named = {aliases.get(name, name) for name in options} & _CALL_OPTION_NAMES
    uncarried = set() if forged else named - carried
    if uncarried:
        raise ConfigurationError(
            f"{adapter} does not carry the generation "
            f"option(s) {', '.join(sorted(uncarried))}; it carries "
            f"{', '.join(sorted(carried)) or 'none'}."
        )
    unknown = sorted(
        name
        for name in options
        if name not in _CALL_OPTION_NAMES and name not in provider_names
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
        if target in _CALL_OPTION_NAMES:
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
        _check_stop_value(adapter, options[name], name)
        _check_stop_count(adapter, options[name], capabilities, name)
    schema_names = spelled.get("response_schema", [])
    if schema_names:
        name = schema_names[0]
        _check_response_schema_value(adapter, options[name], name)
    return options


def options_under_neutral_names(
    model: _Declaring, options: Mapping[str, Any]
) -> Dict[str, Any]:
    """Return checked options with each declared synonym under the neutral name it spells.

    The option rule refuses two spellings of one option in one mapping, so no
    two names land on one. ChatModel holds every layer this way, so a layer's
    synonym outranks another layer's neutral name and stops add up across
    spellings, and an adapter's prepare reads one name for each neutral option.
    """
    aliases = provider_option_aliases(model, provider_option_names(model))
    return {aliases.get(name, name): value for name, value in options.items()}


def check_context_window_usage(
    model: _Declaring, messages: List[Message], threshold: float = 0.5
) -> None:
    """
    Logs a warning if the messages consume a large portion of the model's
    context window.

    Args:
        messages: The messages about to be sent to the model.
        threshold: The fraction (0.0 to 1.0) of the context window at or
            above which a warning is emitted. Defaults to 0.5.
    """
    # A record built by the constructor never carries anything but None
    # or a positive int of at most 64 bits. The reader applies the
    # constructor's own rule (exactly int, then int's own bit length and
    # sign) before any comparison, so a forged record's value of another
    # type, an int subclass, or a non-positive int is an unknown window
    # that is never compared or divided by and never runs its own methods.
    max_context = model.get_model_capabilities().max_context_window
    if (
        type(max_context) is not int
        or int.bit_length(max_context) > 64
        or max_context <= 0
    ):
        return

    total_tokens = sum(model.estimate_token_count(msg.text or "") for msg in messages)

    usage_ratio = total_tokens / max_context
    if usage_ratio < threshold:
        return

    pct = usage_ratio * 100
    warning = (
        f"Context window usage is high: ~{total_tokens} tokens of "
        f"{max_context} ({pct:.1f}%)."
    )

    system_tokens = sum(
        model.estimate_token_count(msg.text or "")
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
