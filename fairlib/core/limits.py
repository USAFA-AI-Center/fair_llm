# <REVIEWED_APPROVED>
# fairlib/core/limits.py
"""Read the opt-in caps and hygiene switches from central settings.

Every cap in fairlib defaults to 0, which means unlimited, and every
hygiene switch defaults to off. This module is the one place that reads
those values for callers in core that cannot import fairlib.core.config
at module scope (config imports errors, which imports text_hygiene).
The settings import happens inside each call, so the values track
configure_settings() at any time. Components with a constructor
override keep using resolve_setting instead.

It also holds the small helpers a boundary depends on, kept here because
they import nothing: exact_str and exact_bytes materialize text and
buffers from objects a tool, a plugin, or a provider handed in, bounded,
exception_text, exception_type_name, and type_name render such objects for
display,
exact_isinstance classifies them, and optional_int, optional_float, and
optional_str keep an untrusted scalar only when it already is that type,
dropping it to None otherwise, all without trusting the object to
describe itself. exact_int reads an integer setting or argument the same
way, refusing what it does not keep, and checked refuses an argument whose
real type is not the one its taker takes.
"""

import math
from typing import Callable, Mapping, Optional, TypeGuard, TypeVar, cast, overload

__all__ = [
    "bounded",
    "clamp_retry_after_seconds",
    "exact_bytes",
    "exact_int",
    "exact_isinstance",
    "exact_str",
    "exception_text",
    "exception_type_name",
    "limit",
    "limit_float",
    "named_limits",
    "object_text",
    "optional_float",
    "optional_int",
    "optional_str",
    "switch",
    "type_name",
    "unlimited",
]


_N = TypeVar("_N", int, float)

# The largest value an integer cap may hold: the largest a signed 64-bit
# kernel or C long argument carries.
_COUNT_CEILING = 2**63 - 1

# The largest number of seconds a seconds cap may hold. A bounded child adds
# a grace period to its wall clock and rounds CPU seconds up before the
# kernel calls that apply them, so the ceiling sits far below what those
# calls overflow at.
_SECONDS_CEILING = 2**31 - 1


def _read(path: tuple[str, ...]) -> object:
    try:
        from fairlib.core.config import settings
    except ImportError:
        # Settings are not importable yet (partial package import). None
        # reads as 0 or off below, which is every knob's shipped default;
        # tests/core/test_limits.py pins the shipped defaults to exactly
        # that, so the two cannot drift apart unnoticed.
        return None
    from fairlib.core.errors import ConfigurationError

    value: object = settings
    for attr in path:
        try:
            value = getattr(value, attr)
        except AttributeError as exc:
            raise ConfigurationError(
                "Setting path '"
                + ".".join(path)
                + "' does not exist: "
                + exception_text(exc)
            ) from exc
    return value


def _renders_safely(number: "int | float") -> bool:
    """True for a finite float, or an int no wider than a machine word.

    The two checks are total: neither can raise for its type. An int past
    64 bits is no usable cap, and the next message that renders it would hit
    the integer-string-conversion limit, the bound optional_int keeps too.
    """
    if isinstance(number, float):
        return math.isfinite(number)
    return int.bit_length(number) <= 64


def _read_number(path: tuple[str, ...], convert: "type[_N]") -> "Optional[_N]":
    """Return the number convert reads at path, or None when unset or zero.

    Raises ConfigurationError for a value no usable number can be read from:
    a settings group, text that is not numeric, NaN, an infinity, or an int
    wider than a machine word.
    """
    value = _read(path)
    if not value:
        return None
    if isinstance(value, (int, float, str)):
        try:
            number = convert(value)
        except (ValueError, OverflowError):
            number = None
        if number is not None and _renders_safely(number):
            return number
    from fairlib.core.errors import ConfigurationError

    where = "Setting path '" + ".".join(path) + "'"
    if exact_isinstance(value, int) and not exact_isinstance(value, bool):
        raise ConfigurationError(
            where + " holds an int wider than 64 bits, which no cap can hold."
        )
    raise ConfigurationError(
        where + " holds a value of type " + type_name(value) + " that is not a "
        "finite number."
    )


def limit(*path: str) -> int:
    """Return the integer cap at path under settings; 0 means unlimited."""
    value = _read_number(path, int)
    return value if value is not None else 0


def limit_float(*path: str) -> float:
    """Return the float cap at path under settings; 0 means unlimited."""
    value = _read_number(path, float)
    return value if value is not None else 0.0


def named_limits(*path: str) -> Mapping[str, object]:
    """Return the mapping of named entries at path under settings; unset reads as empty.

    A settings group that holds one entry per name (limits.compute.tools) is
    read as a mapping from the name to its entry, which is the pydantic
    model the schema declares or, under a test that patched the setting, a
    plain mapping. Anything that is not a mapping is a ConfigurationError.
    """
    value = _read(path)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        from fairlib.core.errors import ConfigurationError

        raise ConfigurationError(
            "Setting path '"
            + ".".join(path)
            + "' holds a "
            + type(value).__name__
            + " where a mapping of named entries was expected."
        )
    return value


def clamp_retry_after_seconds(value: float, cap: float) -> float:
    """Clamp a finite retry-after duration by cap when cap > 0; else unbound."""
    return min(value, cap) if cap > 0 else value


def switch(*path: str) -> bool:
    """Return the boolean switch at path under settings; missing means off."""
    return bool(_read(path))


def unlimited(cap: Optional[int]) -> bool:
    """Whether a cap value means no bound (None or non-positive)."""
    return cap is None or cap <= 0


def exact_str(value: object) -> str:
    """Return value as an exact str, ignoring every subclass override.

    Text that a bound or a decision depends on comes from tools, plugins,
    and models, and a str subclass can lie in __len__, __getitem__, or
    __str__ (returning itself). str.__str__ is the base implementation and
    does not dispatch to the override, so the result is a plain str with
    the true length; a non-str value is converted first.
    """
    if not isinstance(value, str):
        value = str(value)
    return str.__str__(value)


def exact_int(value: object, name: str, *, minimum: int = 0) -> int:
    """Return value when it is an exact int of at least minimum, else raise ConfigurationError naming name.

    For an integer setting or argument (a cap, a ceiling, a count). The
    value is never converted: a str, a float, a bool, None or an int
    subclass is refused by its type, as int() would have turned "2", 2.0
    or True into a number. An int below minimum is refused by its value,
    and one wider than 64 bits, which no cap uses and which every later
    render of it would fail on, by its width.
    """
    from fairlib.core.errors import ConfigurationError

    wanted = "a non-negative int" if minimum == 0 else f"an int of at least {minimum}"
    if type(value) is not int:
        raise ConfigurationError(f"{name} must be {wanted}; got {type_name(value)}.")
    if int.bit_length(value) > 64:
        raise ConfigurationError(
            f"{name} must be {wanted}; got an int wider than 64 bits."
        )
    if value < minimum:
        raise ConfigurationError(f"{name} must be {wanted}; got {value}.")
    return value


def optional_int(value: object) -> Optional[int]:
    """Return value when its real type is int and its magnitude is safe, else None.

    For a field a provider body or a persisted record types as an
    optional int. A value of any other type is dropped to None rather
    than stored, so a malformed or hostile scalar cannot ride into a
    field later code trusts to be an int. bool is an int subclass but
    never a count, so it is dropped too. An int wider than a machine word
    is dropped as well: a thousands-of-digits int crashes every later
    int-to-decimal render (json.dumps on save, an f-string in a report or
    demo) with CPython's integer-string-conversion limit, so keeping only
    a value that renders safely is part of the same promise optional_float
    keeps by returning only finite floats. A real counter is far under 64
    bits, so the bound never drops a legitimate value, and bit_length
    never builds the string, so the guard cannot trip the limit it guards.
    The magnitude is read through int's own bit_length, not the value's,
    so a subclass overriding it to understate its size cannot slip a
    DoS-magnitude int past the bound, the same way exact_str and
    exact_bytes read through the base type.
    """
    if exact_isinstance(value, bool):
        return None
    if exact_isinstance(value, int) and int.bit_length(value) <= 64:
        # An int subclass (an IntEnum member, or a class overriding
        # __int__) is read through int's own conversion, so the result is
        # exactly int whatever the subclass defines.
        return int.__index__(value)
    return None


def optional_float(value: object) -> Optional[float]:
    """Return value as a finite float when its real type is int or float, else None.

    The same drop-not-coerce rule as optional_int for a field typed as an
    optional real number; bool is excluded. A value that is not a finite
    number is dropped too: an int too large for a C double (the conversion
    raises OverflowError) and NaN or an infinity (which break equality and
    serialize as non-standard JSON tokens) are not usable measurements.
    The value is converted through int's and float's own __float__, not the
    value's, so a subclass cannot raise from the conversion or answer with
    another number, and the result is an exact float whose comparisons and
    arithmetic are float's own, the same way optional_int reads bit_length
    through the base type.
    """
    if exact_isinstance(value, bool):
        return None
    if exact_isinstance(value, float):
        number = float.__float__(value)
    elif exact_isinstance(value, int):
        try:
            number = int.__float__(value)
        except OverflowError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def optional_str(value: object) -> Optional[str]:
    """Return value when its real type is str, else None.

    The same drop-not-coerce rule as optional_int for a field typed as an
    optional str, so a non-text value cannot smuggle into it.
    """
    return value if exact_isinstance(value, str) else None


def exact_bytes(value: "bytes | bytearray | memoryview") -> bytes:
    """Return the value's true buffer as plain bytes, ignoring subclass hooks.

    bytes(x) on a bytes or bytearray subclass consults the object's own
    materialization hooks - a __bytes__ override, and on Python 3.12 and
    later a __buffer__ override (which memoryview construction also
    dispatches to) - so a hostile subclass can raise or substitute
    content. The base type's unbound __buffer__ is the C implementation
    and never dispatches to the override, the same way exact_str reads
    through str.__str__. Where the base slot is not exposed (Python
    3.11), no Python-level override exists either, and a plain memoryview
    reads the true buffer. The value's real type must be bytes,
    bytearray, or memoryview, or a subclass of one; classify with
    exact_isinstance before calling.
    """
    # Dispatch on the real type, so a lying __class__ property cannot
    # pick the branch; the casts only carry that judgment to the type
    # checker, which cannot narrow through type().
    kind = type(value)
    if issubclass(kind, bytes):
        if hasattr(bytes, "__buffer__"):
            return bytes(bytes.__buffer__(cast(bytes, value), 0))
        return bytes(memoryview(value))
    if issubclass(kind, bytearray):
        if hasattr(bytearray, "__buffer__"):
            return bytes(bytearray.__buffer__(cast(bytearray, value), 0))
        return bytes(memoryview(value))
    return bytes(value)


_T = TypeVar("_T")


@overload
def exact_isinstance(value: object, types: "type[_T]") -> "TypeGuard[_T]": ...


@overload
def exact_isinstance(value: object, types: "tuple[type, ...]") -> bool: ...


def exact_isinstance(value: object, types: "type | tuple[type, ...]") -> bool:
    """isinstance by the real type only, so a __class__ property cannot lie or raise.

    The builtin consults value.__class__, which an object can define as a
    property that raises or returns something else; except clauses match
    on type(value), and so does this. Use it to classify a caught exception
    that a plugin, a provider, or a tool raised. Anything that still raises
    reads as not an instance, except RecursionError: an exhausted stack says
    nothing of the type, and a walker over nested data has to see it.
    """
    try:
        return issubclass(type(value), types)
    except RecursionError:
        raise
    except Exception:
        return False


def type_name(value: object, fallback: str = "object") -> str:
    """Return the name of value's type as an exact str, never raising an Exception.

    The type belongs to whoever built the object: a metaclass whose
    __name__ raises reads as the fallback word.
    """
    try:
        return exact_str(type(value).__name__)
    except Exception:  # a hostile metaclass must not break the caller's error path
        return fallback


def checked(value: object, kind: "type[_T]", owner: str, hint: str = "") -> _T:
    """Return value when its real type is kind or a subclass, else raise ConfigurationError.

    The refusal names owner, kind and the type got, followed by hint, which
    says how to make one when the type alone does not.
    """
    from fairlib.core.errors import ConfigurationError

    if exact_isinstance(value, kind):
        return value
    article = "an" if kind.__name__[0] in "AEIOU" else "a"
    raise ConfigurationError(
        f"{owner} takes {article} {kind.__name__}; got {type_name(value)}.{hint}"
    )


def exception_type_name(exc: BaseException) -> str:
    """Return the type name of exc as an exact str, never raising an Exception.

    The type is the raiser's too: a metaclass whose __name__ raises reads
    as the fixed word "exception".
    """
    return type_name(exc, "exception")


# The most characters exception_text returns; a longer message is cut and marked.
_EXCEPTION_TEXT_CHARS = 16 * 1024


def exception_text(exc: BaseException) -> str:
    """Return the message of exc as an exact str, never raising an Exception.

    A caught exception can come from a plugin, a provider SDK, or a tool,
    and its __str__ is theirs: one that raises or returns a lying str
    subclass would turn the typed error being built from it into an
    untyped one. Use this wherever a raw exception becomes message text.
    The text is at most 16384 characters, cut by bounded, so a message the
    raiser made arbitrarily long cannot carry that length into a log line,
    an event or an error built from it. A BaseException raised by the
    message itself (a process signal such as KeyboardInterrupt) propagates,
    as it would from any call.
    """
    try:
        text = exact_str(str(exc))
    except Exception:  # a hostile __str__ must not break the caller's error path
        return f"<unrenderable {exception_type_name(exc)}>"
    return bounded(text, _EXCEPTION_TEXT_CHARS)


def object_text(value: object, convert: Callable[[object], str] = exact_str) -> str:
    """Return convert(value) as an exact str, never raising an Exception.

    An object a plugin, a tool or a worker hands over renders through its own
    __str__, __repr__ or __format__, and one of those can raise. Such an
    object reads as "<unrenderable T>", T being its type's name (type_name).
    convert is exact_str unless the caller names another conversion, such as
    repr. The text is not bounded; a caller that caps it uses bounded.
    """
    try:
        return exact_str(convert(value))
    except Exception:  # a hostile conversion must not break the caller's error path
        return f"<unrenderable {type_name(value)}>"


def bounded(text: object, cap: Optional[int]) -> str:
    """Return text bounded to cap characters, marking the cut with an ellipsis.

    The text is measured and sliced as an exact str (exact_str), so a cap
    holds whatever object the caller was handed. Unchanged when cap is
    unlimited or the text fits. Otherwise the result is exactly cap
    characters and ends with "..." so a reader of a trace, an event, or a
    report can tell a cut string from a complete one; a cap of three or
    fewer characters has no room for the marker and is a plain cut. Every
    plain head cut in fairlib goes through here so cuts look the same
    everywhere; the compaction paths that keep a head and a tail of a body
    write their own marker naming how many characters they dropped, and
    ToolExecutor marks an observation cut with its own marker.
    """
    text = exact_str(text)
    if unlimited(cap) or cap is None or len(text) <= cap:
        return text
    if cap > 3:
        return text[: cap - 3] + "..."
    return text[:cap]
