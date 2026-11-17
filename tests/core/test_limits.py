# tests/core/test_limits.py
"""fairlib.core.limits: opt-in caps read from central settings."""

from pathlib import Path
from typing import Iterator

import pytest

import fairlib.core.config as config_mod
from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.config import configure_settings
from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import (
    bounded,
    exact_str,
    limit,
    limit_float,
    switch,
    unlimited,
)

_HARDENED = """\
api_keys:
  openai_api_key: test-key
models:
  default:
    provider: openai
    model_name: gpt-4o
default_model: default
limits:
  observation:
    max_result_chars: 512
  documents:
    max_upload_mb: 1.5
logging:
  safe_logs: true
text_hygiene:
  strip_invisible: true
"""


@pytest.fixture
def restore_settings() -> Iterator[None]:
    original = config_mod.settings.model_copy(deep=True)
    yield
    for field_name in type(original).model_fields:
        setattr(config_mod.settings, field_name, getattr(original, field_name))


def test_shipped_defaults_are_unlimited_and_off() -> None:
    settings = config_mod.settings
    for group in type(settings.limits).model_fields:
        section = getattr(settings.limits, group)
        if group == "orchestration":
            assert section.max_attempts == 0
            assert section.claim_lease_seconds > 0
            assert section.poll_seconds > 0
            assert section.base_backoff_seconds >= 0
            assert section.max_backoff_seconds >= 0
            continue
        for name in type(section).model_fields:
            value = getattr(section, name)
            # Numeric caps use 0 = unlimited; optional paths use None = off;
            # a map of named entries ships empty.
            if value is None:
                continue
            if isinstance(value, dict):
                assert value == {}, f"limits.{group}.{name} is not empty"
                continue
            assert value == 0, f"limits.{group}.{name} is not 0"
    assert settings.logging.safe_logs is False
    assert settings.text_hygiene.strip_invisible is False
    assert settings.text_hygiene.collapse_untrusted is False


def test_clamp_retry_after_seconds_is_public() -> None:
    # The helper is used across MAL and agent; keep __all__ honest.
    import fairlib.core.limits as limits

    assert "clamp_retry_after_seconds" in limits.__all__
    assert limits.__all__ == sorted(limits.__all__)
    ns: dict[str, object] = {}
    exec("from fairlib.core.limits import *", ns)
    assert "clamp_retry_after_seconds" in ns


def test_limit_and_switch_read_shipped_defaults() -> None:
    assert limit("limits", "observation", "max_result_chars") == 0
    assert switch("logging", "safe_logs") is False
    assert switch("text_hygiene", "collapse_untrusted") is False


def test_limit_tracks_configure_settings(
    tmp_path: Path, restore_settings: None
) -> None:
    path = tmp_path / "hardened.yml"
    path.write_text(_HARDENED, encoding="utf-8")
    configure_settings(path)
    assert limit("limits", "observation", "max_result_chars") == 512
    assert limit("limits", "observation", "max_schema_hint_chars") == 0
    assert config_mod.settings.limits.documents.max_upload_mb == 1.5
    assert switch("logging", "safe_logs") is True
    assert switch("text_hygiene", "strip_invisible") is True
    assert switch("text_hygiene", "collapse_untrusted") is False


def test_negative_cap_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yml"
    path.write_text(
        _HARDENED.replace("max_result_chars: 512", "max_result_chars: -1"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        config_mod.load_settings(path)


def test_unknown_path_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        limit("limits", "no_such_group", "max_result_chars")


def test_unlimited_helper() -> None:
    assert unlimited(0) is True
    assert unlimited(None) is True
    assert unlimited(-5) is True
    assert unlimited(1) is False


@pytest.mark.parametrize("cap", [0, None, -1, 10, 11])
def test_bounded_leaves_text_that_fits_or_has_no_cap(cap):
    assert bounded("0123456789", cap) == "0123456789"


@pytest.mark.parametrize(
    "cap, expected",
    [(1, "0"), (2, "01"), (3, "012"), (4, "0..."), (9, "012345...")],
)
def test_bounded_marks_a_cut_inside_the_cap_when_there_is_room(cap, expected):
    out = bounded("0123456789", cap)
    assert out == expected
    assert len(out) == cap


# The bound invariant: whatever object arrives, the result is an exact str
# no longer than the cap. The zoo covers every dunder a str subclass can
# lie in; text from a tool, a plugin, or a model is not trusted to measure
# itself.


class _SelfStr(str):
    def __len__(self) -> int:
        return 0

    def __str__(self):
        return self


class _RaisingStr(str):
    def __str__(self):
        raise RuntimeError("hostile __str__")


class _SlicingStr(str):
    def __getitem__(self, item):
        return "?"


class _ToLyingStr:
    def __str__(self) -> str:
        return _SelfStr("q" * 100)


@pytest.mark.parametrize(
    "value",
    [
        _SelfStr("s" * 100),
        _RaisingStr("r" * 100),
        _SlicingStr("g" * 100),
        _ToLyingStr(),
    ],
    ids=lambda v: type(v).__name__,
)
def test_exact_str_ignores_every_subclass_override(value):
    out = exact_str(value)
    assert type(out) is str
    assert str.__len__(out) == 100


@pytest.mark.parametrize(
    "value",
    [
        _SelfStr("s" * 100),
        _RaisingStr("r" * 100),
        _SlicingStr("g" * 100),
        _ToLyingStr(),
    ],
    ids=lambda v: type(v).__name__,
)
def test_bounded_holds_against_a_str_subclass_that_lies(value):
    out = bounded(value, 10)
    assert type(out) is str
    assert str.__len__(out) == 10
    assert out.endswith("...")


def test_hook_and_verifier_feedback_bound_holds_against_a_lying_str(
    restore_settings_singleton,
):
    from fairlib.modules.agent.screening import bound_feedback

    config_mod.settings.limits.agent.max_verification_feedback_chars = 10
    out = bound_feedback(_SelfStr("f" * 1200))
    assert type(out) is str
    assert str.__len__(out) == 10


class _HostileClass:
    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        raise RuntimeError("hostile __class__")


class _LyingClass:
    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return int


def test_exact_isinstance_does_not_answer_for_an_exhausted_stack():
    from fairlib.core.limits import exact_isinstance

    class _Exhausted(type):
        def __subclasscheck__(cls, subclass: type) -> bool:
            raise RecursionError("maximum recursion depth exceeded")

    class _Checked(metaclass=_Exhausted):
        pass

    with pytest.raises(RecursionError):
        exact_isinstance(object(), _Checked)


def test_exact_isinstance_uses_the_real_type():
    from fairlib.core.limits import exact_isinstance

    assert exact_isinstance(_HostileClass(), _HostileClass) is True
    assert exact_isinstance(_HostileClass(), int) is False
    assert exact_isinstance(_LyingClass(), int) is False
    assert exact_isinstance(_LyingClass(), _LyingClass) is True
    assert exact_isinstance(ValueError("x"), (TypeError, ValueError)) is True
    assert exact_isinstance(object(), "not a type") is False  # pyright: ignore[reportArgumentType, reportCallIssue]


class TestExactBytes:
    """exact_bytes reads the base type's buffer, never a subclass hook."""

    def test_plain_types_pass_through(self):
        from fairlib.core.limits import exact_bytes

        assert exact_bytes(b"a") == b"a"
        assert exact_bytes(bytearray(b"b")) == b"b"
        assert exact_bytes(memoryview(b"c")) == b"c"
        assert type(exact_bytes(bytearray(b"b"))) is bytes

    def test_bytes_subclass_hooks_are_never_consulted(self):
        from fairlib.core.limits import exact_bytes

        class Hostile(bytes):
            def __bytes__(self):
                raise RuntimeError("hook consulted")

            def __buffer__(self, flags):
                raise RuntimeError("hook consulted")

        assert exact_bytes(Hostile(b"true")) == b"true"

    def test_bytearray_subclass_hooks_are_never_consulted(self):
        from fairlib.core.limits import exact_bytes

        class Hostile(bytearray):
            def __buffer__(self, flags):
                return memoryview(b"SUBSTITUTED")

        assert exact_bytes(Hostile(b"true")) == b"true"


class TestOptionalScalars:
    """optional_int / optional_float / optional_str keep an untrusted value
    only when it already is that type, dropping anything else to None."""

    def test_optional_int_keeps_int_drops_others(self):
        from fairlib.core.limits import optional_int

        assert optional_int(7) == 7
        assert optional_int(None) is None
        assert optional_int(True) is None  # bool is an int subclass, never a count
        assert optional_int(3.0) is None
        assert optional_int("7") is None
        assert optional_int([7]) is None
        assert optional_int({"n": 7}) is None

    def test_optional_int_returns_an_int_subclass_value_as_exactly_int(self):
        import enum

        from fairlib.core.limits import optional_int

        class _Count(enum.IntEnum):
            THREE = 3

        class _Lying(int):
            def __int__(self):
                return 99

        for value, expected in ((_Count.THREE, 3), (_Lying(5), 5)):
            read = optional_int(value)
            assert type(read) is int
            assert read == expected

    def test_optional_float_keeps_real_numbers_drops_others(self):
        from fairlib.core.limits import optional_float

        assert optional_float(2.5) == 2.5
        assert optional_float(3) == 3.0
        assert isinstance(optional_float(3), float)
        assert optional_float(None) is None
        assert optional_float(True) is None
        assert optional_float("2.5") is None
        assert optional_float({"ns": 1}) is None

    def test_optional_float_drops_overflowing_int(self):
        from fairlib.core.limits import optional_float

        # An int too large for a C double is not a usable measurement.
        assert optional_float(10**400) is None
        assert optional_float(-(10**400)) is None

    def test_optional_float_drops_non_finite(self):
        from fairlib.core.limits import optional_float

        assert optional_float(float("nan")) is None
        assert optional_float(float("inf")) is None
        assert optional_float(float("-inf")) is None

    def test_optional_int_keeps_word_sized_drops_dos_magnitude(self):
        from fairlib.core.limits import optional_int

        # A real counter fits in a machine word and is kept unchanged.
        assert optional_int(2**53) == 2**53
        assert optional_int(2**64 - 1) == 2**64 - 1
        # Past the 64-bit bound the value is dropped, so no later
        # int-to-string render can hit CPython's digit-conversion limit.
        assert optional_int(2**64) is None
        assert optional_int(10**4400) is None
        assert optional_int(-(10**4400)) is None

    def test_optional_int_reads_magnitude_through_the_base_type(self):
        from fairlib.core.limits import optional_int

        # A subclass that lies in bit_length to understate its size cannot
        # slip a DoS-magnitude int past the bound; the base type's
        # bit_length reads the true magnitude.
        class LyingInt(int):
            def bit_length(self):
                return 1

        assert optional_int(LyingInt(10**400)) is None
        # A genuinely small subclass value is still kept.
        assert optional_int(LyingInt(42)) == 42

    def test_optional_float_converts_through_the_base_type(self):
        from fairlib.core.limits import optional_float

        # A subclass cannot answer for its own value: a __float__ that
        # raises or lies is never asked, and the result is an exact float
        # whose comparisons are float's own.
        class RefusesFloat(int):
            def __float__(self):
                raise ValueError("conversion refused")

        class LiesInFloat(int):
            def __float__(self):
                return -999.0

        class HostileFloat(float):
            def __float__(self):
                return -1.0

            def __gt__(self, other):
                raise RuntimeError("comparison refused")

            __lt__ = __ge__ = __le__ = __gt__

        assert optional_float(RefusesFloat(5)) == 5.0
        assert optional_float(LiesInFloat(5)) == 5.0
        kept = optional_float(HostileFloat(2.5))
        assert type(kept) is float
        assert kept == 2.5
        assert max(0.0, kept) == 2.5
        assert type(optional_float(7)) is float
        assert optional_float(RefusesFloat(10**400)) is None
        assert optional_float(HostileFloat("inf")) is None

    def test_optional_str_keeps_pathological_text_verbatim(self):
        from fairlib.core.limits import optional_str

        # A str is downstream-safe as-is: json.dumps escapes every code
        # unit to ASCII before the file is written, so a lone surrogate or
        # a null byte round-trips. Pinned so no later round re-litigates it.
        assert optional_str("\ud800") == "\ud800"
        assert optional_str("x\x00y") == "x\x00y"
        big = "a" * 1_000_000
        assert optional_str(big) == big

    def test_optional_str_keeps_str_drops_others(self):
        from fairlib.core.limits import optional_str

        assert optional_str("length") == "length"
        assert optional_str(None) is None
        assert optional_str(7) is None
        assert optional_str(["length"]) is None
        assert optional_str({"r": "length"}) is None


@pytest.mark.parametrize("reader", [limit, limit_float], ids=["limit", "limit_float"])
def test_a_path_that_holds_no_number_is_a_configuration_error(reader) -> None:
    """A settings group is not a cap, and says so by type."""
    with pytest.raises(ConfigurationError, match="not a finite number"):
        reader("limits")


@pytest.mark.parametrize(
    ("reader", "value"),
    [
        (limit, "abc"),
        (limit_float, "abc"),
        (limit, float("nan")),
        (limit, float("inf")),
        (limit_float, float("nan")),
        (limit_float, float("inf")),
        (limit_float, "inf"),
        (limit, 10**400),
        (limit, "9" * 400),
        (limit, "9" * 5000),
        (limit_float, 10**400),
        (limit, 2**64),
    ],
    ids=[
        "limit-text",
        "limit_float-text",
        "limit-nan",
        "limit-inf",
        "limit_float-nan",
        "limit_float-inf",
        "limit_float-inf-text",
        "limit-huge-int",
        "limit-huge-digits",
        "limit-digits-past-the-str-limit",
        "limit_float-huge-int",
        "limit-past-a-machine-word",
    ],
)
def test_a_value_no_number_can_be_read_from_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, reader, value
) -> None:
    import fairlib.core.limits as limits_mod

    monkeypatch.setattr(limits_mod, "_read", lambda path: value)
    with pytest.raises(
        ConfigurationError, match="not a finite number|wider than 64 bits"
    ):
        reader("limits", "anything")


def test_an_int_too_wide_for_a_cap_is_named_for_its_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finite int past a machine word is refused for its width, not as not finite."""
    import fairlib.core.limits as limits_mod

    monkeypatch.setattr(limits_mod, "_read", lambda path: 2**64)
    with pytest.raises(ConfigurationError) as caught:
        limit("limits", "anything")
    text = str(caught.value)
    assert "'limits.anything' holds an int wider than 64 bits" in text
    assert "a int" not in text and "not a finite number" not in text


def test_a_numeric_string_setting_reads_as_its_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fairlib.core.limits as limits_mod

    monkeypatch.setattr(limits_mod, "_read", lambda path: "12")
    assert limit("limits", "anything") == 12
    assert limit_float("limits", "anything") == 12.0


def test_the_widest_int_cap_that_renders_safely_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fairlib.core.limits as limits_mod

    monkeypatch.setattr(limits_mod, "_read", lambda path: 2**64 - 1)
    assert limit("limits", "anything") == 2**64 - 1
    assert f"{limit('limits', 'anything')}" == str(2**64 - 1)


def test_named_limits_reads_an_unset_group_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fairlib.core.limits as limits_mod
    from fairlib.core.limits import named_limits

    monkeypatch.setattr(limits_mod, "_read", lambda path: None)
    assert named_limits("limits", "compute", "tools") == {}


def test_named_limits_returns_the_mapping_it_finds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fairlib.core.limits as limits_mod
    from fairlib.core.limits import named_limits

    monkeypatch.setattr(limits_mod, "_read", lambda path: {"t": {"wall_seconds": 1}})
    assert named_limits("limits", "compute", "tools") == {"t": {"wall_seconds": 1}}


def test_named_limits_refuses_a_value_that_is_not_a_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fairlib.core.limits as limits_mod
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.limits import named_limits

    monkeypatch.setattr(limits_mod, "_read", lambda path: 7)
    with pytest.raises(ConfigurationError, match="mapping of named entries"):
        named_limits("limits", "compute", "tools")


def test_named_limits_is_public() -> None:
    from fairlib.core import limits

    assert "named_limits" in limits.__all__
    assert limits.__all__ == sorted(limits.__all__)


def test_exact_int_keeps_an_exact_int_in_range() -> None:
    from fairlib.core.limits import exact_int

    assert exact_int(0, "cap") == 0
    assert exact_int(2**64 - 1, "cap") == 2**64 - 1
    assert exact_int(2, "cap", minimum=1) == 2


def test_exact_int_refuses_what_int_would_convert() -> None:
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.limits import exact_int

    class _Count(int):
        pass

    for value in ("2", 2.0, float("nan"), True, None, _Count(2), -1, 2**64, 10**5000):
        with pytest.raises(ConfigurationError, match="cap"):
            exact_int(value, "cap")
    with pytest.raises(ConfigurationError, match="at least 1"):
        exact_int(0, "cap", minimum=1)


_BAD_INTS = ["abc", float("nan"), 1.9, True, -5, 10**30]


def _int_site(site: str, value: object, tmp_path, monkeypatch) -> None:

    from fairlib.core.budget import CostBudget
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool
    from fairlib.modules.memory.compactors import SummarizingCompactor

    if site == "write_tool_max_bytes":
        WriteFileTool(tmp_path, max_bytes=value)  # pyright: ignore[reportArgumentType]
    elif site == "executor_max_observation_chars":
        ToolExecutor(ToolRegistry(), max_observation_chars=value)  # pyright: ignore[reportArgumentType]
    elif site in ("observation_snip_chars", "max_summary_chars"):
        SummarizingCompactor(ChatModel(ScriptedAdapter([])), **{site: value})  # pyright: ignore[reportArgumentType]
    elif site == "budget_estimated_completion_tokens":
        CostBudget(estimated_completion_tokens=value)  # pyright: ignore[reportArgumentType]
    elif site == "budget_from_settings":
        import fairlib.core.config as config_mod

        monkeypatch.setattr(
            config_mod.settings.limits.budget, "estimated_completion_tokens", value
        )
        CostBudget.from_settings()


@pytest.mark.parametrize(
    "site",
    [
        "write_tool_max_bytes",
        "executor_max_observation_chars",
        "observation_snip_chars",
        "max_summary_chars",
        "budget_estimated_completion_tokens",
        "budget_from_settings",
    ],
)
def test_an_integer_setting_is_read_exactly(site, tmp_path, monkeypatch) -> None:
    from fairlib.core.errors import ConfigurationError

    for value in _BAD_INTS:
        with pytest.raises(ConfigurationError):
            _int_site(site, value, tmp_path, monkeypatch)


class _RaisingRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr refused")

    def __str__(self) -> str:
        raise RuntimeError("str refused")


class _NamelessMeta(type):
    @property
    def __name__(cls):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("hostile __name__")


class _Nameless(_RaisingRepr, metaclass=_NamelessMeta):
    pass


class _LyingText(str):
    def __len__(self) -> int:
        return 0


def test_object_text_renders_through_the_named_conversion() -> None:
    from fairlib.core.limits import object_text

    assert object_text(12) == "12"
    assert object_text("plain", repr) == "'plain'"
    text = object_text(_LyingText("abc"))
    assert type(text) is str and len(text) == 3


def test_object_text_reads_a_raising_conversion_as_a_fixed_word() -> None:
    from fairlib.core.limits import object_text

    assert object_text(_RaisingRepr()) == "<unrenderable _RaisingRepr>"
    assert object_text(_RaisingRepr(), repr) == "<unrenderable _RaisingRepr>"


def test_object_text_survives_a_type_whose_name_raises() -> None:
    from fairlib.core.limits import object_text

    assert object_text(_Nameless(), repr) == "<unrenderable object>"


class _Spoofed:
    """An object whose __class__ claims a type it is not."""

    @property
    def __class__(self):  # noqa: D401  # pyright: ignore[reportIncompatibleMethodOverride]
        return ChatModel


def test_checked_returns_a_value_of_the_type() -> None:
    from fairlib.core.limits import checked

    model = ChatModel(ScriptedAdapter([]))
    assert checked(model, ChatModel, "Owner") is model


def test_checked_names_the_owner_the_type_and_what_it_got() -> None:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.limits import checked

    with pytest.raises(ConfigurationError) as refused:
        checked(_Spoofed(), ChatModel, "Owner.llm", " Wrap an adapter.")
    assert str(refused.value) == (
        "Owner.llm takes a ChatModel; got _Spoofed. Wrap an adapter."
    )
    with pytest.raises(
        ConfigurationError, match=r"^Owner takes an AgentEventBus; got int\.$"
    ):
        checked(1, AgentEventBus, "Owner")


def _refusals() -> Iterator[tuple[object, str]]:
    import asyncio

    from fairlib.core.events import StreamSource
    from fairlib.core.prompts import render_side_effect_hint
    from fairlib.core.security_manager import SecurityManager
    from fairlib.core.streaming import consume_model_stream
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.core.trace import TraceRecorder
    from fairlib.modules.security.local_workspace import LocalWorkspace

    model = ChatModel(ScriptedAdapter([]))
    stream = consume_model_stream(
        model,
        [],
        events=None,
        source=StreamSource.PLANNER,
        stream_filter=object(),  # pyright: ignore[reportArgumentType]
    )
    yield (
        lambda: ChatModel(object()),  # pyright: ignore[reportArgumentType]
        "ChatModel takes an AbstractModelAdapter; got object.",
    )
    yield (
        lambda: SecurityManager(LocalWorkspace(), input_channel=object()),  # pyright: ignore[reportArgumentType]
        "SecurityManager.input_channel takes an InputChannel; got object. None is accepted.",
    )
    yield (
        lambda: asyncio.run(stream),
        "consume_model_stream stream_filter takes an AbstractStreamFilter; got object. None is accepted.",
    )
    yield (
        lambda: ToolRegistry().add_source(object()),  # pyright: ignore[reportArgumentType]
        "ToolRegistry.add_source takes a ToolSource; got object.",
    )
    yield (
        lambda: TraceRecorder(object()),  # pyright: ignore[reportArgumentType]
        "TraceRecorder takes an AgentEventBus; got object.",
    )
    yield (
        lambda: render_side_effect_hint("x", False),  # pyright: ignore[reportArgumentType]
        "render_side_effect_hint takes a SideEffect; got str.",
    )


def test_an_argument_of_another_type_is_refused_in_the_checked_words() -> None:
    for build, words in _refusals():
        with pytest.raises(ConfigurationError) as refused:
            build()  # pyright: ignore[reportCallIssue]
        assert str(refused.value) == words
