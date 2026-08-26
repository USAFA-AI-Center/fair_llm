"""fairlib.core.log: module loggers with the opt-in safe_logs filter."""

import logging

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
