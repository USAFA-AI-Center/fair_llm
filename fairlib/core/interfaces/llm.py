# <NOT_REVIEWED>
"""
Abstract interfaces for language models in the Model Abstraction Layer.

AbstractLanguageModel covers text-completion models (text in, text out).
AbstractChatModel covers chat models that operate on a structured list of
messages and is the primary interface for agentic workflows.
"""

import abc
import dataclasses
import json
import math
import re
import threading
import unicodedata
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Pattern,
    Sequence,
    Set,
    Tuple,
    TypeGuard,
    cast,
)

from fairlib.core._tool_call_data import plain_tool_call_data
from fairlib.core.budget import CostBudget, require_cost_budget
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    FairlibError,
)
from fairlib.core.events import CapabilityDeniedEvent, FairlibEvent, ModelRequestEvent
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
    limit,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.model_invocation import (
    ModelIdentity,
    ModelInvocation,
    request_digest,
    resolve_model_identity,
    response_schema_digest,
)
from fairlib.core.security_context import enforce_model_capability_for_llm

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus

from ..message import ROLE_VOCABULARY, Message, Role, tool_turn_violation

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelDescription:
    """Serializable model identity for agent config export."""

    adapter: str
    model_name: str
    provider: str
    adapter_kwargs: Dict[str, Any]


_CAPABILITY_FLAGS = ("streaming", "tool_calling", "vision", "tool_results")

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


# Guards the replace of a model's bound bus set; delivery reads the set
# without it, since a replace never mutates a set a reader holds.
_BUS_BINDING_LOCK = threading.Lock()


def _provider_option_names(model: object) -> frozenset[str]:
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


def _provider_option_aliases(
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


def _concurrency_floor(capabilities: object) -> Optional[int]:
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


@dataclass(frozen=True)
class ModelCapabilities:
    """What a chat model can do, declared by its adapter in provider-neutral terms.

    Every field is required, so an adapter states the whole vocabulary and
    a consumer branches on the record without knowing which provider it
    holds. streaming is whether stream and astream deliver the reply as it
    is generated rather than in one piece; tool_calling whether the
    provider takes native tool definitions; vision whether the payload
    path carries a message's images; max_context_window the model's
    context length in tokens, or None when the adapter cannot know it;
    generation_options the provider-neutral option names the adapter
    carries to the provider (a subset of GENERATION_OPTION_NAMES and
    CALL_ONLY_OPTION_NAMES; a model declares response_schema only when it
    constrains its reply to the schema a call passes).

    tool_results is whether the model carries a native tool-result turn.
    True means a role "tool" message whose tool_call_id equals the id of a
    tool_calls entry on the nearest preceding assistant message (with only
    role "tool" messages between them) reaches the provider as its
    tool-result turn in position, after that assistant turn rendered with
    its calls. False means the model refuses a role "tool" message and an
    assistant message carrying tool_calls: such a message is never dropped
    and never sent as text. The field has no default, so an adapter decides
    it. A value may settle while the model is in use (a local server whose
    template is read on the first request that carries a tool turn), so a
    caller reads the record for each decision and never caches it.

    max_stop_sequences is the most stop sequences the provider takes in one
    request, or None when it states no limit. The field has no default, so
    an adapter decides it; a model that carries stop and declares a limit
    refuses a longer stop list with ConfigurationError before any transport
    call (the option check every entry runs), never sends it for the
    provider to reject. The list counted is the stops configured on the
    model, the run's and the call's combined (_merged_option_layers). A
    caller that adds stops of its own, as the text planners add their
    action boundary, reads the limit first.

    guaranteed_concurrent_calls is a floor: invoke and ainvoke each serve
    at least that many calls in flight at once (the largest count so
    guaranteed) before any call can wait on a bound of the adapter's client
    side, such as a local model's one generation at a time or a transport's
    connection pool; more may run. None declares no such bound. The field
    has no default, so an adapter decides it, and a call that waits on the
    bound ends in a typed outcome within its timeout.

    A value of the wrong type, a window, a stop limit or a concurrency
    floor that is not a positive int, or an option name outside the neutral
    vocabulary is refused with ConfigurationError at construction; an
    unknown field is refused by the dataclass itself. Each field must be
    exactly its declared type (a subclass is refused), so the record never
    runs a value's own methods while it is checked or rendered.
    """

    streaming: bool
    tool_calling: bool
    vision: bool
    max_context_window: Optional[int]
    generation_options: frozenset[str]
    tool_results: bool
    max_stop_sequences: Optional[int]
    guaranteed_concurrent_calls: Optional[int]

    def __post_init__(self) -> None:
        for name in _CAPABILITY_FLAGS:
            value = getattr(self, name)
            if type(value) is not bool:
                raise ConfigurationError(
                    f"ModelCapabilities.{name} must be a bool, got {type_name(value)}"
                )
        window = self.max_context_window
        if window is not None and type(window) is not int:
            raise ConfigurationError(
                "ModelCapabilities.max_context_window must be a positive int or "
                f"None, got {type_name(window)}"
            )
        # The magnitude is read through int's own bit_length, as optional_int
        # does, so a window a later render could not format is refused here;
        # the refusal names the size, never the value, for the same reason.
        if window is not None and (window <= 0 or int.bit_length(window) > 64):
            raise ConfigurationError(
                "ModelCapabilities.max_context_window must be a positive int of "
                f"at most 64 bits or None, got a {int.bit_length(window)}-bit "
                f"{'negative' if window < 0 else 'non-negative'} int"
            )
        limit = self.max_stop_sequences
        if limit is not None and type(limit) is not int:
            raise ConfigurationError(
                "ModelCapabilities.max_stop_sequences must be a positive int or "
                f"None, got {type_name(limit)}"
            )
        # Bounded and named by size like the window, never by value.
        if limit is not None and (limit <= 0 or int.bit_length(limit) > 64):
            raise ConfigurationError(
                "ModelCapabilities.max_stop_sequences must be a positive int of "
                f"at most 64 bits or None, got a {int.bit_length(limit)}-bit "
                f"{'negative' if limit < 0 else 'non-negative'} int"
            )
        floor = self.guaranteed_concurrent_calls
        if floor is not None and type(floor) is not int:
            raise ConfigurationError(
                "ModelCapabilities.guaranteed_concurrent_calls must be a positive "
                f"int or None, got {type_name(floor)}"
            )
        # Bounded and named by size like the window, never by value.
        if floor is not None and (floor <= 0 or int.bit_length(floor) > 64):
            raise ConfigurationError(
                "ModelCapabilities.guaranteed_concurrent_calls must be a positive "
                f"int of at most 64 bits or None, got a {int.bit_length(floor)}-bit "
                f"{'negative' if floor < 0 else 'non-negative'} int"
            )
        options = self.generation_options
        if type(options) is not frozenset:
            raise ConfigurationError(
                "ModelCapabilities.generation_options must be a frozenset of "
                f"str, got {type_name(options)}"
            )
        unknown = [
            name
            for name in options
            if type(name) is not str or name not in _CALL_OPTION_NAMES
        ]
        if unknown:
            raise ConfigurationError(
                "ModelCapabilities.generation_options names outside the neutral "
                f"vocabulary ({', '.join(sorted(_CALL_OPTION_NAMES))}): "
                f"{option_name_labels(unknown)}"
            )


def declares_response_schema(model: "AbstractChatModel") -> bool:
    """Whether model's capability record declares the response_schema option.

    The one reading of that declaration: a record whose generation_options
    is not a frozenset declares nothing.
    """
    declared = model.get_model_capabilities().generation_options
    return type(declared) is frozenset and "response_schema" in declared


class AbstractLanguageModel(abc.ABC):
    """
    An abstract interface for a text-completion language model: a single
    string prompt in, a single string completion out.
    """

    @abc.abstractmethod
    def invoke(self, prompt: str, **kwargs: Any) -> str:
        """Makes a single, synchronous call to the language model."""
        ...

    @abc.abstractmethod
    async def ainvoke(self, prompt: str, **kwargs: Any) -> str:
        """Makes a single, asynchronous call to the language model."""
        ...

    @abc.abstractmethod
    def stream(self, prompt: str, **kwargs: Any) -> Iterator[str]:
        """
        Creates a synchronous generator that streams chunks of the model's response.
        """
        ...

    @abc.abstractmethod
    def astream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str]:
        """
        Creates an asynchronous generator that streams chunks of the model's response.

        Declared as a plain method returning the generator; an implementation
        written as an async generator (async def with yield) conforms, and
        callers iterate the result with async for rather than awaiting it.
        """
        ...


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


class AbstractChatModel(abc.ABC):
    """
    An abstract interface for a chat-based language model.

    This is the primary interface for building agents. It operates on a list
    of Message objects carrying conversational history and roles (system,
    user, assistant, tool). Each contract below names the conformance check
    (fairlib.conformance.check_chat_model_conformance) that proves it on an
    implementation.

    Surface and construction: the call methods, get_model_capabilities,
    describe_config and estimate_token_count are present (declared_surface);
    describe_config returns a ModelDescription with a non-empty adapter,
    model_name and provider (describe_config); the class accepts model_name,
    timeout and options by keyword, the names ModelManager builds it with
    (construction); get_model_capabilities returns a ModelCapabilities record
    (capabilities); estimate_token_count is a non-negative int that does not
    shrink as text grows (token_estimate).

    Replies: ainvoke returns one assistant Message
    (ainvoke_returns_assistant_message), and invoke agrees with it on the
    same request (sync_async_parity); stream and astream yield Message chunks that join
    to ainvoke's content (streaming_consistency); ainvoke yields to the event
    loop while it waits (ainvoke_cooperates_with_the_loop) and runs a bound
    CostBudget's reserve and settle off the event-loop thread
    (ainvoke_budget_steps_off_loop); identical calls
    send identical payloads, with no state carried between calls
    (stateless_calls). A provider failure raises a provider-tagged
    AdapterError (typically DegradedResponse), never a raw exception
    (typed_failure). A reply the provider billed that the implementation
    refuses (a refusal, a body with no text) raises a DegradedResponse
    carrying that reply's usage, so a bound CostBudget is charged for it
    once (billed_failure_accounting).

    Concurrency: one instance serves concurrent calls from several tasks,
    several threads, or both. Each call sends its own request and returns
    or raises its own outcome; each invoke or ainvoke publishes exactly one
    ModelInvocationEvent and each stream consumed through
    consume_model_stream one ModelStreamStartEvent / ModelStreamEndEvent
    pair; no call is lost or duplicated, and each takes its own budget
    step. get_model_capabilities().guaranteed_concurrent_calls is a floor:
    invoke and ainvoke each serve at least that many calls in flight at
    once (the largest count so guaranteed) before any call can wait on a
    bound of the implementation's client side (a local model's one
    generation at a time, a transport's connection pool); more may run, and
    None declares no such bound. A call that waits on a bound ends in a
    typed outcome within its timeout (concurrent_calls, which runs invoke
    and ainvoke).

    Message roles: an implementation sends the messages as given. The
    leading run of system messages is the system instruction and reaches the
    provider (system_message_delivery); every other message reaches it once,
    in order (message_order_delivery). A system message after any
    non-system message is refused with ConfigurationError naming its index,
    never moved, merged or sent in place; a role outside the Role vocabulary
    is refused the same way (non_leading_system_refusal). Only an assistant
    message carries tool_calls: tool_calls on any other role is refused the
    same way, whatever the model declares (tool_calls_role_refusal). Every
    entry checks this through _checked_messages before any transport call.

    Control tokens: message text is text. A span of a message's content,
    name or tool_call_id, or of a tool call's id, function name or any
    string of its arguments, that spells one of the model's control-token
    texts never reaches the model as that token. control_token_texts
    declares those texts: the model's control tokens and the added tokens
    its prompt formatter frames turns, tool calls or tool results with, or
    frozenset() when the provider's wire carries roles as structure and
    never as text. The default refuses, so an adapter that has not declared
    is never read as having none (control_token_texts_declared). An adapter
    that formats a templated prompt passes the messages through
    _neutral_messages, which writes an ASCII space after the first
    character of every declared text it finds, in one pass that leaves
    none; the suite forges every declared
    text into those fields and fails a request that carries one verbatim
    (control_token_text_inert). An adapter that never calls the
    helper is caught by that check only when it declares a non-empty
    vocabulary or its case states the model's real one
    (ChatModelConformanceCase.expected_control_texts); an empty declaration
    for a templated model with no expected set is the adapter author's
    word and goes unchecked.

    Tool turns: a model whose capabilities declare tool_results True carries
    a role "tool" message only when its tool_call_id equals the id of a
    tool_calls entry on the nearest preceding assistant message, and sends
    it as the provider's tool-result turn in position after that assistant
    turn rendered with its calls; a tool_calls entry is the mapping
    {"id": str, "type": "function", "function": {"name": str, "arguments":
    mapping}}, converted to the provider's wire shape by the adapter. A
    model that declares False refuses every role "tool" message and every
    assistant message carrying tool_calls. Both are checked by
    _checked_messages through tool_turn_violation (tool_result_handling).
    Adjacent same-role turns, a history ending on an assistant turn and an
    assistant call left unanswered are not refused by the check; the
    provider or the template refuses them, typed.

    Options: a call option or a constructor option is a neutral generation
    option the model declares in its capabilities, carried under the
    provider's own name where it differs, or a provider name in
    provider_option_names; every other name (a transport setting included)
    is refused with ConfigurationError, never dropped or echoed, and the
    options of a run in progress (current_generation_options) are applied
    under each call's own keywords (generation_option_handling). A stop
    list longer than the model's declared max_stop_sequences is refused the
    same way, and one of that length is carried (stop_sequence_limit). A
    call's stop adds to a stop the model was built with, both reach the
    request, and the combined list counts against that limit
    (construction_stop_merge, through _merged_option_layers). A provider
    name declared in provider_option_aliases as a synonym of a neutral
    option gets that option's checks, and a call naming both is refused the
    same way (option_synonym_handling). max_tokens, the output budget,
    reaches every request (output_budget_accepted). A message carrying
    images reaches the payload on a model that declares vision and is
    refused typed otherwise (vision_image_handling).

    A call may carry response_schema, a JSON Schema whose root type is
    object, that the reply is constrained to; it is a call-only option
    (CALL_ONLY_OPTION_NAMES), so a run's options and a model's construction
    options refuse it. A model that declares it in its capabilities carries
    it, under any declared synonym alike, and names its schema dialect by
    overriding response_schema_refusal; a schema the model cannot express,
    and any schema on a model that does not declare it, is refused with
    ConfigurationError before transport. The ModelRequestEvent of a call
    that carried one states its digest (response_schema_handling).

    Every input-side refusal (role, tool turn, the capability gate of
    _enforce_model_capability (model_capability_gating), the options of
    _checked_call_options, the images of _refuse_images_without_vision) runs
    on each of invoke, ainvoke, stream and astream, and a refused request
    reaches no transport and publishes no ModelRequestEvent. A request the
    capability gate refuses publishes one CapabilityDeniedEvent on every
    bound bus instead.

    Usage: every one-shot reply carries the provider's Usage
    (usage_reporting), and the last chunk of a stream carries it, with a
    done_reason. A stream that receives usage before its end yields it as
    it arrives, on a chunk whose content is empty and whose Usage names no
    done_reason, and only when a token count changed; the terminal provider
    chunk's usage is the final one, never a partial. Partials are
    cumulative: each carries at least one token count, a count that was an
    int stays an int and never decreases (None may come before an int), and
    the final Usage is no smaller on every count present in both. No chunk
    with content carries a Usage before the last (streaming_usage).
    consume_model_stream charges the last usage seen when the stream ends
    in a DegradedResponse that carries none, so a stream that fails after
    the provider reported usage is charged it once; a cancelled stream is
    charged nothing (billed_failure_accounting, through
    billed_stream_failure_mode).

    Events: every call an implementation sends is observable on every bound
    bus: one ModelRequestEvent (published through _emit_request, after the
    provider payload is built) carries the role sequence the provider
    receives (request_event), and one-shot calls also emit one
    ModelInvocationEvent (through _invocation) carrying the accounting
    (model_invocation_event); the two share request_digest. bind_event_bus
    adds a bus and unbind_event_bus removes one binding; each bound bus hears
    every event once (bus_fan_out). An adapter publishes through these
    helpers and overrides neither bind method.
    """

    @abc.abstractmethod
    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, synchronous call to the chat model with a list of messages.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Returns:
            A single Message object containing the assistant's complete response.

        Raises:
            DegradedResponse: when the provider call fails. Carries the
                classification (kind) and recovery policy (retryable,
                should_compress, retry_after) so callers react to typed
                fields, never to error prose.
        """
        ...

    @abc.abstractmethod
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, asynchronous call to the chat model with a list of messages.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Returns:
            A single Message object containing the assistant's complete response.

        Raises:
            DegradedResponse: when the provider call fails (see invoke).
        """
        ...

    @abc.abstractmethod
    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Creates a synchronous iterator that streams chunks of the model's response.

        Each yielded item is a Message object so content can be built up
        incrementally. Yielded chunks are response content only: provider
        failures raise rather than appearing as an error-prose chunk spliced
        into the stream.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Yields:
            Message objects representing chunks of the response.

        Raises:
            DegradedResponse: when the provider call fails, before or during
                iteration. Consumers that render streams wrap iteration in a
                try/except rather than expecting an error message chunk.
        """
        ...

    @abc.abstractmethod
    def astream(self, messages: List[Message], **kwargs: Any) -> AsyncIterator[Message]:
        """
        Creates an asynchronous iterator that streams chunks of the model's response.

        Declared as a plain method returning the iterator; an implementation
        written as an async generator (async def with yield) conforms, and
        callers iterate the result with async for rather than awaiting it.
        An async generator raises its failures at the first __anext__, not at
        the call.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Yields:
            Message objects representing chunks of the response.

        Raises:
            DegradedResponse: when the provider call fails, before or
                during iteration (see stream).
        """
        ...

    @abc.abstractmethod
    def get_model_capabilities(self) -> ModelCapabilities:
        """Return the model's capabilities as a ModelCapabilities record.

        The framework and its consumers branch on the record (streaming,
        tool_calling, vision, max_context_window, generation_options), never
        on the provider behind it. Every adapter declares the whole
        vocabulary; the record refuses a partial or ill-typed declaration.
        """
        ...

    @abc.abstractmethod
    def describe_config(self) -> ModelDescription:
        """Return serializable model identity and generation kwargs for export."""
        ...

    provider_option_names: frozenset[str] = frozenset()
    """The provider-specific option names this adapter accepts.

    A call option or a constructor options entry is either a neutral
    generation option the model declares in its capabilities or one of these
    names. The empty default accepts no provider name, so an adapter declares
    every provider-specific name it passes through; a transport setting
    (headers, a request body, a base URL, a timeout) is never one of them.
    """

    provider_option_aliases: Mapping[str, str] = MappingProxyType({})
    """The provider synonyms of neutral generation options, synonym -> neutral name.

    A provider name the adapter accepts that spells a neutral option (a
    stop_sequences that is stop, a max_output_tokens that is max_tokens) is
    declared here. Each synonym is one of provider_option_names and each
    target is a name in GENERATION_OPTION_NAMES or CALL_ONLY_OPTION_NAMES;
    the declaration is a dict
    or a read-only mapping proxy of exact str, and one that breaks this is
    refused with ConfigurationError on every option check, never read as
    none. The option rule (_checked_option_names) applies the neutral
    option's value checks to a synonym's value, and refuses a call that
    names a neutral option together with a synonym of it, or two synonyms
    of one neutral option, so an adapter maps at most one of them onto its
    wire name. The empty default declares no synonym.
    """

    def control_token_texts(self) -> frozenset[str]:
        """The texts of the model's control tokens, which message text never reaches it as.

        An adapter returns its model's control-token texts (the turn,
        tool-call and tool-result markers its prompt formatter writes, and
        the special tokens of its vocabulary), or frozenset() when the
        provider's wire carries roles as structure and never as text, as
        the hosted chat APIs do. Each text holds at least two characters
        and no whitespace character: _neutral_messages writes an ASCII
        space after its first character, which breaks no shorter text, and
        a text holding whitespace could be completed by a space it writes.
        An adapter that reads its vocabulary from its server may raise
        ConfigurationError until that read has happened; the conformance
        check sends one request and asks again.

        Raises:
            ConfigurationError: By default, naming the adapter: an adapter
                that has not declared is never read as having no control
                tokens.
        """
        raise ConfigurationError(
            f"{type_name(self)} declares no control-token texts: return the "
            "model's control-token texts, or frozenset() when the provider's wire "
            "carries roles as structure and never as text."
        )

    def _control_text_pattern(self) -> Optional[Pattern[str]]:
        """The pattern for the declared control-token texts; None for none.

        The declaration is read on every call and checked: an exact
        frozenset of exact str, each holding at least two characters and no
        whitespace character (str.isspace). The pattern is a lookahead that
        matches at every position where a declared text starts, nested and
        overlapping ones included (_text_start_pattern, a prefix tree whose
        cost at a position does not grow with the number of declared texts,
        except a declaration nesting deeper than _PREFIX_TREE_DEPTH branches,
        which uses one flat alternation whose cost does).
        It is cached per instance and built again
        only when the declaration changes value, so an adapter that returns
        a fresh equal frozenset on every call compiles once.

        Raises:
            ConfigurationError: When the declaration refuses or breaks that
                shape, naming the adapter.
        """
        declared = self.control_token_texts()
        cached = self._control_text_cache
        if cached is not None and type(declared) is frozenset and declared == cached[0]:
            return cached[1]
        adapter = type_name(self)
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
        found = _text_start_pattern(declared) if declared else None
        self._control_text_cache = (declared, found)
        return found

    def _neutral_messages(self, messages: Sequence[Message]) -> List[Message]:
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
        text is refused rather than sent. Text holding no declared text is
        returned byte for byte, and with no declared text the messages
        come back unchanged. An adapter calls this where it builds a
        templated prompt, after _checked_messages.

        Raises:
            ConfigurationError: When the declaration refuses or is malformed
                (see _control_text_pattern), when a tool call holds data that
                is not JSON data or two keys that read alike once
                neutralized, naming the message and the field, or when a text
                still holds a declared text after its pass.
        """
        pattern = self._control_text_pattern()
        if pattern is None:
            return list(messages)

        def text(value: str) -> str:
            neutral = _space_after_first_characters(value, pattern)
            if pattern.search(neutral) is not None:
                raise ConfigurationError(
                    f"{type_name(self)}: a text still holds a declared control-token "
                    "text after its pass; it is refused rather than sent."
                )
            return neutral

        neutral: List[Message] = []
        for index, message in enumerate(messages):
            changes: Dict[str, Any] = {"content": text(message.content)}
            if message.name is not None:
                changes["name"] = text(message.name)
            if message.tool_call_id is not None:
                changes["tool_call_id"] = text(message.tool_call_id)
            if message.tool_calls:
                changes["tool_calls"] = tuple(
                    plain_tool_call_data(
                        plain_data(call), f"message {index} tool_calls[{number}]", text
                    )
                    for number, call in enumerate(message.tool_calls)
                )
            neutral.append(dataclasses.replace(message, **changes))
        return neutral

    def estimate_token_count(self, text: str) -> int:
        """
        Estimates the number of tokens in a text string.

        The default heuristic is len(text) // 4. Subclasses with a real
        tokenizer override it for accuracy.
        """
        return len(text) // 4

    def _enforce_model_capability(self) -> None:
        """Deny the call when the bound capability bag does not grant this model.

        Concrete adapters call this at the start of invoke / ainvoke / stream /
        astream so every LLM entry point (planner, agent rewrite, summarizer,
        grading tools, direct acall) shares one seam. A denial is published
        as one CapabilityDeniedEvent (tool_name "") on every bus bound to
        this model, inside an agent run or outside one, and then raised; the
        error records those buses, so a dispatcher that catches it publishes
        only on a bus the model did not.
        """
        try:
            enforce_model_capability_for_llm(self)
        except CapabilityDeniedError as exc:
            buses = [bus for bus, _count in list((self._bound_buses or {}).values())]
            if buses:
                self._emit_event(
                    CapabilityDeniedEvent(
                        grant_kind=exact_str(exc.grant_kind),
                        resource=exact_str(exc.resource),
                        tool_name="",
                        reason=exception_text(exc),
                    )
                )
                exc._record_published(buses)
            raise

    def _refuse_images_without_vision(self, messages: List[Message]) -> None:
        """Raise when a message carries images this model cannot deliver.

        An adapter whose payload path cannot place images calls this where
        it builds provider messages, so image bytes are refused on the
        typed channel instead of silently dropped. A model whose
        capabilities declare vision never refuses here; its payload path
        carries the images instead.

        Raises:
            ConfigurationError: When a message carries images and the
                capabilities do not declare vision. The caller fixes the
                setup: a vision-capable model, or messages without images.
                Also when reading a message's images raises anything other
                than a fairlib error, which passes unchanged.
        """
        # Only an exact True declares vision, so a forged record's value
        # never has its own truth method run here.
        if self.get_model_capabilities().vision is True:
            return
        for message in messages:
            try:
                images = message.images
            except Exception as exc:  # noqa: BLE001 - a Message subclass is caller code
                # A fairlib error from the read is trusted as it is; anything
                # else is refused typed, never raised raw out of the check.
                if exact_isinstance(exc, FairlibError):
                    raise
                raise ConfigurationError(
                    f"{type(self).__name__} could not read a message's images: "
                    f"{exception_type_name(exc)}: {exception_text(exc)}"
                ) from exc
            # A Message stores images as a tuple; anything else was forged
            # past its constructor, and its own methods are not run to ask
            # whether it is empty.
            if type(images) is not tuple or tuple.__len__(images) > 0:
                raise ConfigurationError(
                    f"{type(self).__name__} received a message carrying images "
                    "but does not declare the vision capability; use a "
                    "vision-capable model or send messages without images."
                )

    def _checked_messages(self, messages: Sequence[Message]) -> Sequence[Message]:
        """Return messages unchanged when they keep the message-role contract, or refuse them.

        An adapter calls this where it builds provider messages, on every
        entry, before any transport call. In order: every role is one of
        fairlib's Role names; only an assistant message carries tool_calls,
        so tool_calls on any other role is refused whatever the capabilities
        declare; system messages form a leading run only, so a system message
        after any non-system message is refused, never moved or sent in
        place; and the tool-turn rule of the model's capabilities holds.

        A model that declares tool_results False refuses every role "tool"
        message and every assistant message carrying tool_calls; a model
        that declares it True refuses what tool_turn_violation reports (an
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
        adapter = type_name(self)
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
        if self.get_model_capabilities().tool_results is not True:
            for index, message in enumerate(messages):
                if message.role == "tool" or (
                    message.role == "assistant" and message.tool_calls
                ):
                    raise ConfigurationError(
                        f"{adapter} refused message {index}: the model does not "
                        "declare the tool_results capability, so it carries no role "
                        "'tool' message and no assistant tool_calls; send the "
                        "result as user text."
                    )
        violation = tool_turn_violation(messages)
        if violation is not None:
            raise ConfigurationError(f"{adapter} refused {violation}.")
        return messages

    def _checked_call_options(self, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        """Return a call's options keyed by base str names, or refuse them.

        Every call entry rebinds its keyword arguments to this result
        before reading them, so each alias, lookup, and SDK argument that
        follows sees the name the check saw, whatever the caller's key
        object says about its own equality. The options of the run in
        progress (current_generation_options) are applied under the call's
        own keywords through _merged_option_layers, a call keyword winning
        per name except stop, whose sequences add to the run's in one list
        (the call's own after the run's, each kept once), so every model
        call a run causes carries them. The call's own options and the
        merged ones are each held to the option rule of
        _checked_option_names, so a run option this model does not carry is
        refused, never dropped.

        Raises:
            ConfigurationError: When a key is not a str, two keys read as
                the same name, or a name breaks the option rule.
        """
        options = canonical_option_names(kwargs, f"{type_name(self)} call options")
        self._checked_option_names(options)
        # A run's options are neutral names only, so its stop is spelled stop
        # and the layer rule adds a call's stop to it.
        merged = self._checked_option_names(
            self._merged_option_layers(current_generation_options(), options)
        )
        schema = self._response_schema_entry(merged)
        if schema is not None:
            self._refuse_inexpressible_schema(schema[0], schema[1])
        return merged

    def _response_schema_entry(
        self, options: Mapping[str, Any]
    ) -> Optional[Tuple[str, Any]]:
        """The name and value of the response_schema options carry, under any spelling.

        The option rule allows one spelling per call, so the first name
        that is response_schema or a declared synonym of it is the one.
        """
        aliases = _provider_option_aliases(self, _provider_option_names(self))
        for name, value in options.items():
            if aliases.get(name, name) == "response_schema":
                return name, value
        return None

    def _refuse_inexpressible_schema(self, name: str, schema: Any) -> None:
        """Refuse a call's schema when response_schema_refusal gives a reason.

        The reason is the model's own text, read as an exact str and
        bounded; a refusal method that raises anything but a fairlib error,
        or returns anything but None or a str, is refused typed too.

        Raises:
            ConfigurationError: Naming the option and the model's reason.
        """
        adapter = type_name(self)
        try:
            reason = self.response_schema_refusal(schema)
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

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why this model cannot constrain its reply to schema, or None when it can.

        A planner asks before it sends a schema, and every call entry asks
        again through _checked_call_options, so a schema the model cannot
        express is refused with ConfigurationError before any transport
        call, never sent for the provider to reject or to ignore in part.
        The reason names the JSON Schema keyword and where it sits, never a
        value. A model that declares response_schema in its capabilities
        overrides this with its own schema dialect: the keywords its
        provider enforces are sent, a value constraint the provider cannot
        enforce but validation still judges (a numeric or length bound,
        maxItems, a pattern) is left out of what is sent, and anything else
        is refused. The default refuses: a model that does not declare
        response_schema answers that it does not, and one that declares it
        without overriding this method answers that it names no schema
        dialect (conformance check response_schema_handling).

        Args:
            schema: The JSON Schema a call would carry as response_schema.

        Returns:
            None when the model carries schema; otherwise the reason it
            cannot.
        """
        adapter = type_name(self)
        if not declares_response_schema(self):
            return f"{adapter} does not declare response_schema"
        return (
            f"{adapter} declares response_schema but names no schema dialect; "
            "a model that declares it overrides response_schema_refusal"
        )

    def _call_response_schema(
        self, options: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Pop the call's response_schema from options, under any spelling, and return it.

        options are a call's checked options (_checked_call_options), so the
        schema is held to its value rule and to response_schema_refusal
        already, and at most one spelling (the neutral name or a declared
        synonym) is present. The adapter maps the schema it returns onto its
        provider's request field, and passes it to _emit_request so the
        event states the call carried it. None when the call carries none.
        """
        entry = self._response_schema_entry(options)
        if entry is None:
            return None
        return cast(Dict[str, Any], options.pop(entry[0]))

    def _merged_option_layers(
        self, *layers: Mapping[str, Any], stop_name: str = "stop"
    ) -> Dict[str, Any]:
        """Merge option layers given earliest first; stop sequences add up.

        Every adapter that holds construction options merges them with a
        call's checked options through this one rule: a later layer's value
        wins per name, except the stop entry (named stop_name, the spelling
        the adapter carries each layer under), which is every layer's stop
        sequences combined in layer order, each kept once at its first
        position. The layers are construction (options or a constructor
        keyword), then the call's checked options, which already carry the
        run's (_checked_call_options). Each layer's stop is checked for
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
                type_name(self), stops, self.get_model_capabilities(), stop_name
            )
        return merged

    def _checked_persisted_options(self, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate constructor options that describe_config may persist.

        A call-only option (CALL_ONLY_OPTION_NAMES, under its neutral name or
        a declared synonym) is refused first: options set at construction
        apply to every call of the model, and a response_schema is one
        call's. The credential scan runs before the option rule, so a
        credential spelled as an option is named as one; persisted options
        are the constructor's own and never take a run's options.

        Raises:
            ConfigurationError: When an option is call-only, names a
                credential, or breaks the option rule.
        """
        options = canonical_option_names(kwargs, f"{type_name(self)} options")
        aliases = _provider_option_aliases(self, _provider_option_names(self))
        call_only = sorted(
            name
            for name in options
            if aliases.get(name, name) in CALL_ONLY_OPTION_NAMES
        )
        if call_only:
            raise ConfigurationError(
                f"{type_name(self)} refuses {option_name_labels(call_only)} as a "
                "construction option: it is a per-call option, passed with the "
                "one call it shapes, never applied to every call of a model."
            )
        credential_path = _credential_option_path(options)
        if credential_path is not None:
            raise ConfigurationError(
                f"{type(self).__name__} options must not contain credential field "
                f"{credential_path!r}; configure credentials through the adapter's "
                "dedicated constructor argument."
            )
        return self._checked_option_names(options)

    def _checked_option_names(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """Return options whose names the model carries, or refuse them.

        A name is carried when it is a neutral generation option the model
        declares in its capabilities (the way it declares vision), or a
        provider-specific name in provider_option_names. A neutral option
        the model does not declare, a transport setting (headers, a request
        body, a base URL, a call-time timeout), and any other name are
        refused on the typed channel, so a wiring error surfaces here
        rather than as a raw SDK error, a provider degradation, or a value
        the provider quietly ignores. A stop value is a non-empty str or a
        non-empty list of non-empty str, and holds at most the record's
        max_stop_sequences entries. A response_schema value is a JSON Schema
        dict whose root type is object (_check_response_schema_value). A
        provider synonym declared in
        provider_option_aliases gets its neutral option's value checks, and
        a neutral option named together with a synonym of it, or two
        synonyms of one neutral option, are refused. A refusal names the
        option, never its value.

        Raises:
            ConfigurationError: When a name is not carried, a stop value
                has the wrong shape, it holds more stop sequences than the
                model declares it takes, a response_schema value is not a
                JSON Schema object, one generation option is spelled twice,
                or provider_option_aliases is malformed.
        """
        adapter = type_name(self)
        provider_names = _provider_option_names(self)
        capabilities = self.get_model_capabilities()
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
        neutral_refused = sorted(
            name
            for name in options
            if name in _CALL_OPTION_NAMES and not forged and name not in carried
        )
        if neutral_refused:
            raise ConfigurationError(
                f"{adapter} does not carry the generation "
                f"option(s) {', '.join(neutral_refused)}; it carries "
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
        aliases = _provider_option_aliases(self, provider_names)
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

    def _check_context_window_usage(
        self, messages: List[Message], threshold: float = 0.5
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
        max_context = self.get_model_capabilities().max_context_window
        if (
            type(max_context) is not int
            or int.bit_length(max_context) > 64
            or max_context <= 0
        ):
            return

        total_tokens = sum(
            self.estimate_token_count(msg.content or "") for msg in messages
        )

        usage_ratio = total_tokens / max_context
        if usage_ratio < threshold:
            return

        pct = usage_ratio * 100
        warning = (
            f"Context window usage is high: ~{total_tokens} tokens of "
            f"{max_context} ({pct:.1f}%)."
        )

        system_tokens = sum(
            self.estimate_token_count(msg.content or "")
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

    # id(bus) -> (bus, bind count). The bus is held, so its id cannot be
    # reused while it is bound; built at the first bind.
    _bound_buses: Optional[Dict[int, Tuple["AbstractEventBus", int]]] = None
    _invocation_identity: Optional[ModelIdentity] = None
    _cost_budget: Optional["CostBudget"] = None
    # The last control-token declaration read, and the pattern built from it.
    _control_text_cache: Optional[Tuple[frozenset, Optional[Pattern[str]]]] = None

    capture_rendered_prompt: bool = False
    """Whether ModelRequestEvent.rendered carries the text the model reads.

    Off by default, and _emit_request publishes rendered as None unless this
    is exactly True: the text carries tool output and user data to every
    subscriber and into any trace export. An adapter that can render its
    prompt takes the flag as a constructor argument (settings
    models.<alias>.kwargs.capture_rendered_prompt), sets it through
    _init_capture_rendered_prompt, and reports it in describe_config through
    _capture_rendered_prompt_kwargs; that argument is the one opt-in. On a
    model shared by concurrently running agents, the rendered prompt of
    every call reaches every bound bus, so each agent's subscribers read the
    others' prompts too.
    """

    def _init_capture_rendered_prompt(self, value: object) -> None:
        """Set capture_rendered_prompt from the adapter's constructor argument.

        Raises:
            ConfigurationError: When value is not a bool; the message names
                the adapter class.
        """
        if type(value) is not bool:
            raise ConfigurationError(
                f"{type(self).__name__} capture_rendered_prompt must be a bool; "
                f"got {type_name(value)}."
            )
        self.capture_rendered_prompt = value

    def _capture_rendered_prompt_kwargs(self) -> Dict[str, Any]:
        """The describe_config adapter_kwargs entry for the capture flag.

        It names the flag only when it is on, so a description of an adapter
        built without it rebuilds one without it.
        """
        if self.capture_rendered_prompt is True:
            return {"capture_rendered_prompt": True}
        return {}

    @property
    def cost_budget(self) -> Optional["CostBudget"]:
        """CostBudget bound via bind_cost_budget, or None when unbound."""
        return self._cost_budget

    def bind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Add a bus that receives this model's events.

        A model delivers each of its events (ModelRequestEvent,
        ModelInvocationEvent, the stream events, a circuit breaker's state
        changes) once to every bound bus, in bind order. Binding adds, never
        replaces: a bus bound twice is delivered to once and stays bound
        until it is unbound twice. Whoever binds a bus unbinds it with
        unbind_event_bus; SimpleAgent binds its bus for the duration of each
        run, so a consumer that wants the events of an agent's model
        subscribes to the agent's bus, and a model call made outside a run
        reaches a bus only if the caller bound it. An adapter publishes
        through the base class and overrides neither method (conformance
        check bus_fan_out).

        The model identity the events carry is resolved here from
        describe_config, so a call body never touches the adapter's own
        description and a description that cannot be read fails at wiring
        time.

        Binding and unbinding are safe from several threads: each replaces
        the bound set under one lock, and delivery reads a snapshot.

        Raises:
            ConfigurationError: When describe_config cannot supply a
                non-empty model_name and provider, or bus has no callable
                emit.
        """
        if not callable(getattr(bus, "emit", None)):
            raise ConfigurationError(
                f"{type_name(self)}: a bound event bus needs a callable emit; "
                f"got {type_name(bus)}."
            )
        self._invocation_identity = resolve_model_identity(
            lambda: self.describe_config()
        )
        with _BUS_BINDING_LOCK:
            buses = dict(self._bound_buses or {})
            held = buses.get(id(bus))
            buses[id(bus)] = (bus, held[1] + 1 if held is not None else 1)
            self._bound_buses = buses

    def unbind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Remove one binding of a bus; unbinding a bus never bound does nothing.

        A bus bound twice stays bound after one unbind. Unbinding the last
        bus leaves the resolved identity in place: it is the adapter's static
        configuration.
        """
        with _BUS_BINDING_LOCK:
            buses = dict(self._bound_buses or {})
            held = buses.get(id(bus))
            if held is None or held[0] is not bus:
                return
            if held[1] > 1:
                buses[id(bus)] = (bus, held[1] - 1)
            else:
                del buses[id(bus)]
            self._bound_buses = buses

    def bind_cost_budget(self, budget: Optional["CostBudget"]) -> None:
        """Bind one CostBudget for pre-transport reserve on this model.

        ModelInvocation and consume_model_stream reserve against the exact
        messages about to be sent, then settle via consume_reservation on
        exit (or release on failure). Pass None to clear.

        One model shares one budget: two SimpleAgents on the same LLM must
        share that CostBudget (as AgentFactory / build_worker_manager already
        do). Binding a second, different budget without clearing first is
        refused so agents cannot silently steal one model's spend slot.

        Raises:
            ConfigurationError: If budget is neither None nor a CostBudget
                (including subclasses), or a different budget is already bound.
        """
        budget = require_cost_budget(budget)
        current = self._cost_budget
        if budget is not None and current is not None and current is not budget:
            raise ConfigurationError(
                "a CostBudget is already bound to this model; share that one "
                "budget across agents that share the model (as the factory "
                "does), or bind_cost_budget(None) first."
            )
        self._cost_budget = budget

    def _invocation(self, messages: List[Message]) -> ModelInvocation:
        """Return the with-block an adapter wraps around one transport call.

        Concrete adapters open it around the body of invoke (with) and
        ainvoke (async with, so a bound CostBudget's day-ledger work runs on
        the ledger's own thread, never on the event loop; the conformance
        check ainvoke_budget_steps_off_loop pins it, and a ledger write on
        an event-loop thread logs a warning) - only the one that actually
        reaches the provider when one delegates to the other - and pass the
        reply through completed(), so every one-shot call emits exactly one
        ModelInvocationEvent on the bound bus. Streams keep the ModelStream
        events instead.
        """
        # ModelInvocation itself refuses an emit target without an identity,
        # before any transport call.
        return ModelInvocation(
            self._emit_event if self._observed() else None,
            identity=self._invocation_identity,
            messages=messages,
            budget=self._cost_budget,
            llm=self,
        )

    def _observed(self) -> bool:
        """Whether at least one bound bus receives this model's events."""
        return bool(self._bound_buses) and self._invocation_identity is not None

    def _emit_event(self, event: FairlibEvent) -> None:
        """Deliver one event of this model to every bound bus, in bind order.

        Publishing is observability, so a bus that raises is logged and
        never fails the call or keeps the event from the other buses. With no
        bus bound nothing is delivered.
        """
        for bus, _count in list((self._bound_buses or {}).values()):
            try:
                bus.emit(event)
            except Exception as exc:  # noqa: BLE001 - a bus is consumer code
                logger.warning(
                    "%s was not delivered: %s: %s",
                    type_name(event),
                    exception_type_name(exc),
                    exception_text(exc),
                )

    def _emit_request(
        self,
        messages: Sequence[Message],
        roles: Sequence[Role],
        rendered: Optional[str] = None,
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Publish the request an adapter built as one ModelRequestEvent on every bound bus.

        Concrete adapters call it once per call they send (a one-shot call
        or a stream; a transport retry inside that call is not another
        request), after turning messages into the provider's payload and
        before the transport call, with roles as the provider receives them
        in fairlib's Role vocabulary (system, user, assistant, tool): a
        provider's own role name is mapped back, a system instruction sent
        outside the message list is one leading system, and a message folded
        into another is left out. messages are the fairlib messages of the
        call, so the event's request_digest equals the ModelInvocationEvent
        digest of the same call. rendered is the exact text a local model
        reads; it is published only when capture_rendered_prompt is True
        (otherwise the event carries None whatever is passed) and is
        bounded by limits.mal.max_rendered_prompt_chars. response_schema is
        the schema the call carries (_call_response_schema), as the caller
        passed it; the event carries its digest, never the schema, and None
        when the call carries none. With no bus bound
        nothing is computed. Publishing is observability, so a failure to
        build or deliver the event is logged and never fails the call; a
        role outside the vocabulary is logged and the event is not
        published, since it would misstate the request.
        """
        identity = self._invocation_identity
        if not self._observed() or identity is None:
            return
        try:
            model_name, provider = identity
            names = tuple(exact_str(role) for role in roles)
            vocabulary: List[Role] = []
            foreign: List[str] = []
            for name in names:
                if _is_role(name):
                    vocabulary.append(name)
                else:
                    foreign.append(name)
            if foreign:
                # The event promises fairlib's vocabulary; an adapter that
                # passes a provider's own name has a defect of its own. The
                # conformance check request_event sees no event for the call
                # and points at this warning.
                logger.warning(
                    "%s published roles outside fairlib's Role vocabulary (%s); "
                    "the ModelRequestEvent was not published",
                    type(self).__name__,
                    ", ".join(foreign),
                )
                return
            text = (
                None
                if rendered is None or self.capture_rendered_prompt is not True
                else bounded(
                    rendered, limit("limits", "mal", "max_rendered_prompt_chars")
                )
            )
            self._emit_event(
                ModelRequestEvent(
                    model_name=model_name,
                    provider=provider,
                    request_digest=request_digest(messages),
                    roles=tuple(vocabulary),
                    rendered=text,
                    response_schema_digest=(
                        None
                        if response_schema is None
                        else response_schema_digest(response_schema)
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001 - a bus is consumer code
            logger.warning(
                "ModelRequestEvent was not delivered: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )

    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """A simplified chat method that returns the response content as a string."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content
