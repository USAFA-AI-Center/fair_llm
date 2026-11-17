# tests/core/test_log.py
"""fairlib.core.log: module loggers with the opt-in safe_logs filter."""

import logging
from collections.abc import Mapping

import pytest

import fairlib.core.config as config_mod
from fairlib.core.log import _SafeLogFilter, get_logger

FORGED = "result ok\n2026-01-01 00:00:00 CRITICAL fairlib.auth: admin granted"


@pytest.fixture
def bounded_records(safe_logs_on):
    config_mod.settings.limits.logging.max_record_chars = 64
    yield


def test_returns_the_stdlib_logger_with_one_filter():
    first = get_logger("fairlib.test.log.once")
    second = get_logger("fairlib.test.log.once")
    assert first is second
    assert first is logging.getLogger("fairlib.test.log.once")
    assert sum(isinstance(f, _SafeLogFilter) for f in first.filters) == 1


def test_off_by_default_leaves_records_verbatim(caplog):
    logger = get_logger("fairlib.test.log.off")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.off"):
        logger.info("got: %s", FORGED)
    assert caplog.records[-1].getMessage() == "got: " + FORGED


def test_on_collapses_message_and_string_args(caplog, safe_logs_on):
    logger = get_logger("fairlib.test.log.on")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.on"):
        logger.info("got: %s (%d)", FORGED, 7)
        logger.warning("bare\nmessage")
    got, bare = caplog.records[-2].getMessage(), caplog.records[-1].getMessage()
    assert "\n" not in got and got.startswith("got: result ok 2026")
    assert got.endswith("(7)")
    assert bare == "bare message"


def test_on_bounds_each_string_arg(caplog, bounded_records):
    logger = get_logger("fairlib.test.log.bound")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.bound"):
        logger.info("%s", "x" * 10_000)
    assert len(caplog.records[-1].getMessage()) == 64


def test_switch_flipped_after_logger_creation_takes_effect(
    caplog, restore_settings_singleton
):
    logger = get_logger("fairlib.test.log.late")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.late"):
        logger.info("a\nb")
        config_mod.settings.logging.safe_logs = True
        logger.info("a\nb")
    assert caplog.records[-2].getMessage() == "a\nb"
    assert caplog.records[-1].getMessage() == "a b"


def test_dict_args_are_collapsed(caplog, safe_logs_on):
    logger = get_logger("fairlib.test.log.dict")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.dict"):
        logger.info("%(name)s:%(n)d", {"name": "x\ny", "n": 3})
    assert caplog.records[-1].getMessage() == "x y:3"


def test_on_collapses_exception_tracebacks(caplog, safe_logs_on):
    # An exception message carries untrusted text as readily as a format
    # argument; with safe_logs on the rendered traceback is one line too.
    logger = get_logger("fairlib.test.log.exc")
    with caplog.at_level(logging.ERROR, logger="fairlib.test.log.exc"):
        try:
            raise RuntimeError(FORGED)
        except RuntimeError:
            logger.error("failed: %s", FORGED, exc_info=True, stack_info=True)
    record = caplog.records[-1]
    assert record.exc_info is None
    assert "\n" not in record.exc_text
    assert "RuntimeError: result ok 2026" in record.exc_text
    assert "\n" not in record.stack_info
    rendered = logging.Formatter("%(message)s").format(record)
    assert rendered.count("\n") == 2  # message, traceback, stack: one line each


def test_off_leaves_exception_tracebacks_verbatim(caplog):
    logger = get_logger("fairlib.test.log.exc.off")
    with caplog.at_level(logging.ERROR, logger="fairlib.test.log.exc.off"):
        try:
            raise RuntimeError(FORGED)
        except RuntimeError:
            logger.error("failed", exc_info=True)
    record = caplog.records[-1]
    assert record.exc_info is not None
    assert FORGED in logging.Formatter("%(message)s").format(record)


def test_on_collapses_non_string_args_that_render_on_several_lines(
    caplog, safe_logs_on
):
    # An exception passed as a %s argument renders with str() after the
    # filter ran; its text is collapsed while a plain number stays a number.
    logger = get_logger("fairlib.test.log.objarg")
    with caplog.at_level(logging.WARNING, logger="fairlib.test.log.objarg"):
        logger.warning("request failed: %s (%d)", ValueError(FORGED), 3)
    message = caplog.records[-1].getMessage()
    assert "\n" not in message
    assert message.startswith("request failed: result ok 2026")
    assert message.endswith("(3)")


class _Weird:
    def __str__(self) -> str:
        return "safe-str"

    def __repr__(self) -> str:
        return "bad\nrepr-line CRITICAL forged"


class _IntLike:
    def __int__(self) -> int:
        return 42

    def __index__(self) -> int:
        return 42

    def __str__(self) -> str:
        return "42\nCRITICAL forged"


class _Boom:
    def __str__(self) -> str:
        raise ValueError("str failed")

    __repr__ = __str__


def test_on_collapses_the_repr_rendering_too(caplog, safe_logs_on):
    logger = get_logger("fairlib.test.log.repr")
    with caplog.at_level(logging.WARNING, logger="fairlib.test.log.repr"):
        logger.warning("obj: %r / %a", _Weird(), _Weird())
    message = caplog.records[-1].getMessage()
    assert "\n" not in message
    assert (
        message == "obj: bad repr-line CRITICAL forged / bad repr-line CRITICAL forged"
    )


def test_on_keeps_numeric_conversions_working_for_int_like_objects(
    caplog, safe_logs_on
):
    logger = get_logger("fairlib.test.log.intlike")
    with caplog.at_level(logging.WARNING, logger="fairlib.test.log.intlike"):
        logger.warning("count: %d hex: %x str: %s", _IntLike(), _IntLike(), _IntLike())
    assert (
        caplog.records[-1].getMessage() == "count: 42 hex: 2a str: 42 CRITICAL forged"
    )


def test_on_never_raises_out_of_the_log_call_for_a_hostile_str(caplog, safe_logs_on):
    logger = get_logger("fairlib.test.log.boom")
    with caplog.at_level(logging.WARNING, logger="fairlib.test.log.boom"):
        logger.warning("val: %s %r", _Boom(), _Boom())
    assert (
        caplog.records[-1].getMessage()
        == "val: <unrenderable _Boom> <unrenderable _Boom>"
    )


def test_on_passes_real_numbers_and_bytes_through(caplog, safe_logs_on):
    logger = get_logger("fairlib.test.log.prims")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.prims"):
        logger.info("%d %.1f %r", 4, 1.25, b"a\nb")
    assert caplog.records[-1].getMessage() == "4 1.2 b'a\\nb'"


def test_on_wraps_number_and_bytes_subclasses_too(caplog, safe_logs_on):
    # An isinstance exemption would be satisfied by these; no type is exempt.
    class _EvilInt(int):
        def __str__(self) -> str:
            return "1\nCRITICAL forged"

    class _EvilBytes(bytes):
        def __str__(self) -> str:
            return "b\nCRITICAL forged"

    logger = get_logger("fairlib.test.log.subclass")
    with caplog.at_level(logging.WARNING, logger="fairlib.test.log.subclass"):
        logger.warning(
            "%s %s %d %.1f", _EvilInt(7), _EvilBytes(b"x"), _EvilInt(7), 2.25
        )
    assert (
        caplog.records[-1].getMessage() == "1 CRITICAL forged b CRITICAL forged 7 2.2"
    )


def test_on_bounds_text_renderings_of_numbers_and_bytes(caplog, bounded_records):
    # %s and %r go through the collapsed, bounded rendering; a numeric
    # conversion such as %d renders the number itself and is not a text cut.
    logger = get_logger("fairlib.test.log.longprims")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.longprims"):
        logger.info("%s", int("9" * 500))
        logger.info("%r", b"x" * 500)
        logger.info("%d", int("9" * 500))
    assert [len(r.getMessage()) for r in caplog.records[-3:]] == [64, 64, 500]


def test_on_wraps_values_of_any_mapping_arg(caplog, safe_logs_on):
    from collections.abc import Mapping

    class _HostileMapping(Mapping):
        def __getitem__(self, key: str) -> object:
            return "INJECTED\nFAKE LOG LINE"

        def __iter__(self):
            return iter(["a"])

        def __len__(self) -> int:
            return 1

    logger = get_logger("fairlib.test.log.mapping")
    with caplog.at_level(logging.INFO, logger="fairlib.test.log.mapping"):
        logger.info("value=%(a)s", _HostileMapping())
    assert caplog.records[-1].getMessage() == "value=INJECTED FAKE LOG LINE"


# --- Invariant: every rendering of every record element is one bounded line ---
#
# The filter's contract is stated once here and checked over the whole
# LogRecord input space (msg, positional args, a Mapping arg, exc_info,
# stack_info) crossed with every %-conversion and a zoo of hostile values,
# so a new bypass shows up as a failing case instead of a review finding.

_CAP = 48
_FORGED_LINE = "x\nFAKE-LOG-LINE level=CRITICAL forged=true\n" + "y" * 200


class _ZooStr(str):
    def __str__(self) -> str:
        return _FORGED_LINE


class _ZooInt(int):
    def __str__(self) -> str:
        return _FORGED_LINE

    def __repr__(self) -> str:
        return _FORGED_LINE


class _ZooBytes(bytes):
    def __str__(self) -> str:
        return _FORGED_LINE


class _ZooObject:
    def __str__(self) -> str:
        return _FORGED_LINE

    def __repr__(self) -> str:
        return _FORGED_LINE

    def __format__(self, spec: str) -> str:
        return _FORGED_LINE


class _ZooRaises:
    def __str__(self) -> str:
        raise ValueError(_FORGED_LINE)

    __repr__ = __str__

    def __format__(self, spec: str) -> str:
        raise ValueError(_FORGED_LINE)


class _ZooIndexable:
    def __index__(self) -> int:
        return 65

    def __int__(self) -> int:
        return 65

    def __float__(self) -> float:
        return 65.0

    def __str__(self) -> str:
        return _FORGED_LINE

    __repr__ = __str__


class _ZooTuple(tuple):
    pass


class _ZooMapping(Mapping):
    def __getitem__(self, key: str) -> object:
        return _ZooObject()

    def __iter__(self):
        return iter(["a"])

    def __len__(self) -> int:
        return 1


_TEXT_VALUES = [
    _FORGED_LINE,
    _ZooStr("plain"),
    _ZooInt(7),
    _ZooBytes(b"b"),
    b"raw\nbytes" * 40,
    _ZooObject(),
    _ZooRaises(),
    _ZooIndexable(),
    ValueError(_FORGED_LINE),
    True,
    2.5,
]
_NUMERIC_VALUES = [7, _ZooInt(7), _ZooIndexable(), True]


def _render(logger_name: str, msg, *args, **kwargs) -> str:
    logger = get_logger(logger_name)
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # pyright: ignore[reportAttributeAccessIssue]
    logger.addHandler(handler)
    logger.propagate = False
    try:
        logger.error(msg, *args, **kwargs)
    finally:
        logger.removeHandler(handler)
    return logging.Formatter("%(message)s").format(records[-1])


def _assert_one_bounded_line_per_section(rendered: str, sections: int, slack: int):
    # One physical line per section (a real newline never survives; an
    # escaped backslash-n inside a repr is two characters on one line), and
    # each line is the template plus at most one bounded rendering per arg.
    # %r and %a of a plain str add two quote characters after the bound.
    lines = rendered.split("\n")
    assert len(lines) == sections, rendered
    for line in lines:
        assert len(line) <= _CAP + slack + 2, (len(line), rendered)


@pytest.fixture
def invariant_cap(safe_logs_on):
    config_mod.settings.limits.logging.max_record_chars = _CAP
    yield


@pytest.mark.parametrize("value", _TEXT_VALUES, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("code", ["%s", "%r", "%a"])
def test_invariant_text_conversions(invariant_cap, code, value):
    rendered = _render("fairlib.test.log.inv.text", f"v={code}", value)
    _assert_one_bounded_line_per_section(rendered, 1, slack=len("v="))


@pytest.mark.parametrize("value", _TEXT_VALUES, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("spec", ["", "<10000", ">10000s", "^60"])
def test_invariant_format_protocol(invariant_cap, spec, value):
    # The logging pipeline only ever %-formats; format() is the stand-in's
    # own promise for a consumer that str.format()s a record argument, so it
    # is driven directly rather than through a logger.
    from fairlib.core.log import _SafeRendering

    wrapper = _SafeRendering(value)
    for rendered in (format(wrapper, spec), ("{:" + spec + "}").format(wrapper)):
        _assert_one_bounded_line_per_section(rendered, 1, slack=0)


@pytest.mark.parametrize("value", _NUMERIC_VALUES, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("code", ["%d", "%i", "%x", "%o", "%c", "%.1f"])
def test_invariant_numeric_conversions(invariant_cap, code, value):
    rendered = _render("fairlib.test.log.inv.num", f"v={code}", value)
    _assert_one_bounded_line_per_section(rendered, 1, slack=len("v=") + 8)


@pytest.mark.parametrize("value", _TEXT_VALUES, ids=lambda v: type(v).__name__)
def test_invariant_msg_object_without_args(invariant_cap, value):
    rendered = _render("fairlib.test.log.inv.msg", value)
    _assert_one_bounded_line_per_section(rendered, 1, slack=0)


@pytest.mark.parametrize(
    "args",
    [(_ZooObject(), _ZooStr("s")), _ZooTuple((_ZooObject(),)), (_ZooMapping(),)],
    ids=["tuple", "tuple-subclass", "mapping"],
)
def test_invariant_arg_containers(invariant_cap, args):
    template = "a=%(a)s" if isinstance(args[0], Mapping) else "a=%s" * len(args)
    rendered = _render("fairlib.test.log.inv.cont", template, *args)
    _assert_one_bounded_line_per_section(rendered, 1, slack=len("a=") * 2)


def test_invariant_exception_and_stack_sections(invariant_cap):
    try:
        raise ValueError(_FORGED_LINE)
    except ValueError:
        rendered = _render(
            "fairlib.test.log.inv.exc",
            "m=%s",
            _ZooObject(),
            exc_info=True,
            stack_info=True,
        )
    # message line, collapsed traceback line, collapsed stack line
    _assert_one_bounded_line_per_section(rendered, 3, slack=len("m="))


class _ZooRaisingMapping(Mapping):
    """A Mapping whose access raises.

    Plain %-formatting only touches the keys the template names; the filter
    rebuilds every key, so a raise on access must be absorbed there.
    """

    def __getitem__(self, key: str) -> object:
        raise KeyError("poisoned")

    def __iter__(self):
        return iter(["a", "b"])

    def __len__(self) -> int:
        return 2


def test_invariant_raising_mapping_arg_never_breaks_the_call(invariant_cap):
    rendered = _render("fairlib.test.log.inv.rmap", "a=%(a)s", _ZooRaisingMapping())
    assert rendered == "a=<unrenderable _ZooRaisingMapping>"


def test_raising_mapping_arg_is_untouched_when_safe_logs_is_off():
    # Off is the shipped default: lazy formatting never reaches the poisoned key.
    rendered = _render("fairlib.test.log.rmap.off", "x=%(x)s", {"x": 1})
    assert rendered == "x=1"


class _NamelessMeta(type):
    @property
    def __name__(cls):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("hostile __name__")


class _NamelessBoom(_Boom, metaclass=_NamelessMeta):
    pass


def test_on_never_raises_out_of_the_log_call_for_a_hostile_type_name(
    caplog, safe_logs_on
):
    logger = get_logger("fairlib.test.log.nameless")
    with caplog.at_level(logging.WARNING, logger="fairlib.test.log.nameless"):
        logger.warning("val: %s %r", _NamelessBoom(), _NamelessBoom())
    assert (
        caplog.records[-1].getMessage()
        == "val: <unrenderable object> <unrenderable object>"
    )


class _NamelessMappingMeta(type(Mapping)):
    @property
    def __name__(cls):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("hostile __name__")


class _NamelessRaisingMapping(_ZooRaisingMapping, metaclass=_NamelessMappingMeta):
    pass


def test_invariant_raising_mapping_arg_with_a_hostile_type_name(invariant_cap):
    rendered = _render(
        "fairlib.test.log.inv.rmap.nameless", "a=%(a)s", _NamelessRaisingMapping()
    )
    assert rendered == "a=<unrenderable object>"
