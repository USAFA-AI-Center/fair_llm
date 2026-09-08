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
exception_text, and exception_type_name render such objects for display,
exact_isinstance classifies them, and optional_int, optional_float, and
optional_str keep an untrusted scalar only when it already is that type,
dropping it to None otherwise, all without trusting the object to
describe itself.
"""

import math
import re
from typing import Optional, TypeGuard, TypeVar, cast, overload

__all__ = [
    "bounded",
    "exact_bytes",
    "exact_isinstance",
    "exact_str",
    "exception_text",
    "exception_type_name",
    "is_sensitive_query_key",
    "limit",
    "limit_float",
    "optional_float",
    "optional_int",
    "optional_str",
    "redact_path_secrets",
    "scrub_provider_text",
    "switch",
    "unlimited",
]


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
                "Setting path '" + ".".join(path) + "' does not exist: " + str(exc)
            ) from exc
    return value


def limit(*path: str) -> int:
    """Return the integer cap at path under settings; 0 means unlimited."""
    value = _read(path)
    return int(value) if value else 0


def limit_float(*path: str) -> float:
    """Return the float cap at path under settings; 0 means unlimited."""
    value = _read(path)
    return float(value) if value else 0.0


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
        return value
    return None


def optional_float(value: object) -> Optional[float]:
    """Return value as a finite float when its real type is int or float, else None.

    The same drop-not-coerce rule as optional_int for a field typed as an
    optional real number; bool is excluded. A value that is not a finite
    number is dropped too: an int too large for a C double (float() would
    raise OverflowError) and NaN or an infinity (which break equality and
    serialize as non-standard JSON tokens) are not usable measurements.
    """
    if exact_isinstance(value, bool):
        return None
    if exact_isinstance(value, float):
        return value if math.isfinite(value) else None
    if exact_isinstance(value, int):
        try:
            number = float(value)
        except OverflowError:
            return None
        return number if math.isfinite(number) else None
    return None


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
    reads as not an instance.
    """
    try:
        return issubclass(type(value), types)
    except Exception:
        return False


def exception_type_name(exc: BaseException) -> str:
    """Return the type name of exc as an exact str, never raising an Exception.

    The type is the raiser's too: a metaclass whose __name__ raises reads
    as the fixed word "exception".
    """
    try:
        return exact_str(type(exc).__name__)
    except Exception:  # a hostile metaclass must not break the caller's error path
        return "exception"


def exception_text(exc: BaseException) -> str:
    """Return the message of exc as an exact str, never raising an Exception.

    A caught exception can come from a plugin, a provider SDK, or a tool,
    and its __str__ is theirs: one that raises or returns a lying str
    subclass would turn the typed error being built from it into an
    untyped one. Use this wherever a raw exception becomes message text.
    A BaseException raised by the message itself (a process signal such
    as KeyboardInterrupt) propagates, as it would from any call.
    """
    try:
        return exact_str(str(exc))
    except Exception:  # a hostile __str__ must not break the caller's error path
        return f"<unrenderable {exception_type_name(exc)}>"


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


# Folded credential query keys (lower, no _/-). Not open suffix classes.
_EXACT_SENSITIVE_FOLDED = frozenset(
    {
        "key",
        "apikey",
        "accesskey",
        "accesskeyid",
        "awsaccesskeyid",
        "awssecretaccesskey",
        "secretaccesskey",
        "token",
        "accesstoken",
        "authtoken",
        "idtoken",
        "refreshtoken",
        "sessiontoken",
        "secret",
        "secretkey",
        "clientsecret",
        "privatekey",
        "password",
        "passwd",
        "pwd",
        "passcode",
        "credential",
        "sig",
        "signature",
        "jwt",
        "auth",
        "authorization",
        "oauthtoken",
        "oauthsignature",
        "oauthtokensecret",
        "oauthconsumerkey",
        "samlresponse",
        "samlrequest",
        "sessionid",
        "phpsessid",
        "jsessionid",
        "xapikey",
    }
)
_SENSITIVE_QUERY_PREFIXES = ("x-amz-", "x-goog-", "oauth")
_QUERY_PAIR_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])([^=\s&?#;,/:@]{1,128})=([^\s&?#;,]+)"
)


def _fold_query_key(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "")


def is_sensitive_query_key(name: str) -> bool:
    """True when a query parameter name is a credential key, not author/page_token."""
    raw = name.lower()
    folded = _fold_query_key(name)
    if folded in _EXACT_SENSITIVE_FOLDED:
        return True
    if raw.startswith(_SENSITIVE_QUERY_PREFIXES) or folded.startswith("oauth"):
        return True
    return folded.startswith("x") and folded.endswith("apikey")


def _redact_sensitive_query_pairs(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        if is_sensitive_query_key(match.group(1)):
            return f"{match.group(1)}=[REDACTED]"
        return match.group(0)

    return _QUERY_PAIR_RE.sub(repl, text)


_USERINFO_RE = re.compile(r"(?i)(://)[^/?#@\s]+@")
# Dict-repr ('X-Goog-Api-Key': '...') and header-line (Name: value) forms only;
# query ?key=... stays with _redact_sensitive_query_pairs so we do not re-touch it.
_HEADER_API_KEY_RE = re.compile(
    r"(?i)("
    r"['\"](?:x-[-a-z0-9]{0,64}api[-_]?key|api[-_]?key)['\"]\s*[:=]\s*['\"]?"
    r"|(?:x-[-a-z0-9]{0,64}api[-_]?key|api[-_]?key)\s*:\s*['\"]?"
    r")[^'\"\s,}\]]+"
)
_BEARER_RE = re.compile(r"(?i)(bearer\s+)\S+")
_PATH_KEY_RE = re.compile(r"(?i)(/keys/)[^/\s?#]+")
# Google API keys appear as free text in vendor error.message (AIzaSy...).
_GOOGLE_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{10,}")
# OpenAI-style secret keys (sk-..., sk-proj-..., sk-svcacct-...) as free text.
_OPENAI_API_KEY_RE = re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}")
# Hugging Face user access tokens and Tavily API keys as free text.
_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{16,}")
_TAVILY_API_KEY_RE = re.compile(r"tvly-[A-Za-z0-9_-]{16,}")
_FIRECRAWL_KEY_RE = re.compile(r"fc-[a-f0-9]{16,}", re.IGNORECASE)
_AWS_ACCESS_KEY_RE = re.compile(r"AKIA[0-9A-Z]{16}")
_SCRUB_INPUT_CAP = 2000
# Cap scan length so a huge provider dump cannot dominate regex time.
_SCRUB_SCAN_CAP = 100_000


def redact_path_secrets(path: str) -> str:
    """Redact /keys/<secret> path segments without bounding or rewriting the rest."""
    return _PATH_KEY_RE.sub(r"\1[REDACTED]", path)


def scrub_provider_text(value: object) -> str:
    """Render provider or exception text with credential-like substrings redacted."""
    if isinstance(value, BaseException):
        text = exception_text(value)
    else:
        text = exact_str(value)
    if len(text) > _SCRUB_SCAN_CAP:
        text = text[:_SCRUB_SCAN_CAP]
    text = _redact_sensitive_query_pairs(text)
    text = _USERINFO_RE.sub(r"\1[REDACTED]@", text)
    text = _HEADER_API_KEY_RE.sub(r"\1[REDACTED]", text)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    text = _PATH_KEY_RE.sub(r"\1[REDACTED]", text)
    text = _GOOGLE_API_KEY_RE.sub("[REDACTED]", text)
    text = _OPENAI_API_KEY_RE.sub("[REDACTED]", text)
    text = _HF_TOKEN_RE.sub("[REDACTED]", text)
    text = _TAVILY_API_KEY_RE.sub("[REDACTED]", text)
    text = _FIRECRAWL_KEY_RE.sub("[REDACTED]", text)
    text = _AWS_ACCESS_KEY_RE.sub("[REDACTED]", text)
    return bounded(text, _SCRUB_INPUT_CAP)
