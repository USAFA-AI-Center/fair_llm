# <NOT_REVIEWED>
# tests/evaluation/test_load.py
"""fairlib.evaluation.load: concurrent load against a chat model, its report, and its baseline.

run_load drives one model at a fixed concurrency on one call entry and
reports throughput, latency percentiles, time to first content, outcomes
by kind, the declared concurrency floor and the exact invariants (every
call ends typed, one event per call, the budget owes what the events
report and holds nothing after). The command line runs cells, merges
repetitions into a report and a baseline, and compares a run against that
baseline with distinct exit codes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import pytest

from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, StreamSource
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    TextDelta,
    UsageDelta,
)
from fairlib.core.streaming import consume_model_stream
from fairlib.core.types import ModelDescription
from fairlib.evaluation import LoadProfile, LoadReport, run_load
from fairlib.evaluation import _load_files as files
from fairlib.evaluation import load as load_module
from fairlib.evaluation.__main__ import main
from tests.evaluation.conftest import give_the_command_line
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.modules.mal.test_load_balancer_concurrency import MODEL, _Stub
from tests.wall_clock import within

_SECRET = "sk-load-test-secret-value"
_FINAL = Usage(prompt_tokens=10, completion_tokens=2, done_reason=DoneReason.STOP)


class _Fake(FakeAdapter):
    """An adapter for the instrument: replies, or fails as scripted per call.

    outcome maps the call's index to "reply" or a DegradedResponse kind value.
    final is the usage a reply finishes with.
    hold is awaited ahead of the reply, so a test can gate calls in flight.
    ttft_delay is the wait between the stream's first usage and its first
    content.
    """

    def __init__(
        self,
        *,
        streaming: bool = True,
        floor: Optional[int] = None,
        outcome: Optional[Callable[[int], str]] = None,
        hold: Optional[Callable[[], Any]] = None,
        ttft_delay: float = 0.0,
        final: Optional[Usage] = _FINAL,
    ) -> None:
        super().__init__(
            self._answer,
            capabilities=fake_capabilities(
                streaming=streaming, guaranteed_concurrent_calls=floor
            ),
            description=ModelDescription(
                "FakeLoad", "fake-model", "fake", {"api_key": _SECRET}
            ),
        )
        self.streaming = streaming
        self.outcome = outcome or (lambda index: "reply")
        self.hold = hold
        self.ttft_delay = ttft_delay
        self.final = final
        self._lock = threading.Lock()
        self.calls = 0

    async def _answer(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        with self._lock:
            index = self.calls
            self.calls += 1
        if self.hold is not None:
            await self.hold()
        what = self.outcome(index)
        if what != "reply":
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind(what), "scripted failure", provider="fake"
            )
        if self.streaming and self.streamed[-1]:
            await asyncio.sleep(0)
            yield UsageDelta(Usage(prompt_tokens=10))
            await asyncio.sleep(self.ttft_delay)
            yield TextDelta("4")
            yield TextDelta("2")
        else:
            yield TextDelta("42")
        yield ModelFinished(Message.assistant(""), self.final)


def _run(model: ChatModel, **profile: Any) -> LoadReport:
    return within(30, lambda: asyncio.run(run_load(model, LoadProfile(**profile))))


def _report(
    *,
    level: int = 30,
    entry: str = "ainvoke",
    throughput: float = 10.0,
    p95: float = 1.0,
    replies: int = 120,
    breaches: tuple = (),
    fingerprint: Optional[Dict[str, str]] = None,
    spread: Optional[Dict[str, float]] = None,
    outcomes: Optional[Dict[str, int]] = None,
) -> LoadReport:
    counted = outcomes if outcomes is not None else {"reply": replies}
    return LoadReport(
        route="route-a",
        entry=entry,
        level=level,
        calls=sum(counted.values()),
        outcomes=counted,
        duration_s=replies / throughput,
        throughput_rps=throughput,
        latency_p50_s=p95 / 2,
        latency_p95_s=p95,
        latency_p99_s=p95 * 1.1,
        ttft_p50_s=None,
        ttft_p95_s=None,
        ttft_simulated=False,
        peak_in_flight=level,
        declared_floor=None,
        events=sum(counted.values()),
        spent_usd=0.01,
        owed_usd=0.01,
        reserved_usd=0.0,
        invariant_breaches=breaches,
        fingerprint=fingerprint if fingerprint is not None else {"host": "h1"},
        spread=spread or {},
    )


def _write_cells(directory: Path, *reports: LoadReport) -> None:
    cells = directory / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    for rep, report in enumerate(reports, start=1):
        name = f"{report.level}-{report.entry}-rep{rep}.json"
        (cells / name).write_text(json.dumps(report.to_dict()), encoding="utf-8")


def _write_baseline(path: Path, *reports: LoadReport) -> None:
    path.write_text(
        json.dumps(
            {
                "format": "fairlib.load.baseline",
                "version": 1,
                "cells": [report.to_dict() for report in reports],
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def fake_route(monkeypatch, tmp_path):
    """A routes file whose one route builds the given adapter, for the command line."""

    def install(adapter: _Fake) -> Path:
        give_the_command_line(monkeypatch, "fake-load", lambda model_name: adapter)
        routes = tmp_path / "routes.yml"
        routes.write_text(
            "api_keys: {}\n"
            "default_model: fake-route\n"
            "llm:\n"
            "  max_retries: 0\n"
            "models:\n"
            "  fake-route:\n"
            "    provider: fake-load\n"
            "    model_name: fake-model\n",
            encoding="utf-8",
        )
        return routes

    return install


def test_the_report_counts_the_calls_in_flight_together():
    level = 12
    inside = 0
    peak = 0
    lock = threading.Lock()
    opened = asyncio.Event()

    async def hold() -> None:
        nonlocal inside, peak
        with lock:
            inside += 1
            peak = max(peak, inside)
            if inside == level:
                opened.set()
        try:
            await asyncio.wait_for(opened.wait(), 5.0)
        finally:
            with lock:
                inside -= 1

    report = _run(ChatModel(_Fake(hold=hold)), concurrency=level, entry="ainvoke")
    assert peak == level
    assert report.peak_in_flight == level
    assert report.calls == 48
    assert report.outcomes == {"reply": 48}
    assert report.invariant_breaches == ()


def test_percentiles_are_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert load_module._percentile(values, 50) == 50.0
    assert load_module._percentile(values, 95) == 95.0
    assert load_module._percentile(values, 99) == 99.0
    assert load_module._percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert load_module._percentile([], 95) is None


def test_outcomes_are_counted_by_kind():
    script = ["reply", "server_error", "rate_limit"]
    report = _run(
        ChatModel(_Fake(outcome=lambda index: script[index % 3])),
        concurrency=3,
        calls_per_client=8,
        min_calls=24,
        entry="ainvoke",
    )
    assert report.outcomes == {"reply": 8, "server_error": 8, "rate_limit": 8}
    assert report.calls == 24
    assert report.replies == 8
    assert report.typed_errors == 16
    assert "16 typed error(s) at level 3" in " | ".join(report.invariant_breaches)


def test_a_fairlib_error_that_is_no_adapter_error_is_counted_under_its_type():
    budget = CostBudget(
        session_usd_ceiling=1e-12,
        pricing=CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0),
    )

    async def under_a_spent_budget() -> LoadReport:
        with cost_budget_scope(budget):
            return await run_load(
                ChatModel(_Fake()), LoadProfile(concurrency=2, min_calls=4)
            )

    report = within(30, lambda: asyncio.run(under_a_spent_budget()))
    assert report.outcomes == {"BudgetExceededError": report.calls}
    assert report.replies == 0
    assert report.typed_errors == report.calls


def test_a_client_that_ends_on_a_cancellation_ends_the_run_and_cancels_its_siblings():
    ended: List[str] = []
    entered = threading.Event()

    async def first_holds_the_next_ends_on_a_cancellation() -> None:
        if entered.is_set():
            raise asyncio.CancelledError()
        entered.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 25)
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise

    async def scenario() -> List[str]:
        with pytest.raises(asyncio.CancelledError):
            await run_load(
                ChatModel(_Fake(hold=first_holds_the_next_ends_on_a_cancellation)),
                LoadProfile(concurrency=2, entry="ainvoke"),
            )
        return list(ended)

    assert within(30, lambda: asyncio.run(scenario())) == ["cancelled"]


def test_time_to_first_content_skips_a_content_less_first_chunk():
    report = _run(
        ChatModel(_Fake(ttft_delay=0.2)), concurrency=2, entry="astream", min_calls=4
    )
    assert report.ttft_simulated is False
    assert report.ttft_p50_s is not None and report.ttft_p50_s >= 0.18
    assert report.latency_p50_s is not None
    assert report.latency_p50_s >= report.ttft_p50_s
    assert report.invariant_breaches == ()


def test_a_model_that_does_not_stream_has_its_first_content_marked_simulated():
    report = _run(ChatModel(_Fake(streaming=False)), concurrency=4, entry="astream")
    assert report.ttft_simulated is True
    assert report.outcomes == {"reply": 32}
    assert report.events == 32
    assert report.invariant_breaches == ()


def test_the_capacity_text_names_sustained_knee_and_past_it():
    levels = [1, 16, 30, 60, 120]
    throughput = {1: 1.0, 16: 9.5, 30: 10.0, 60: 10.2, 120: 10.1}
    quick = [
        _report(level=level, throughput=throughput[level], p95=level / 20)
        for level in levels
    ]
    text = "\n".join(files.capacity_lines(quick, objective_s=10.0))
    assert "sustained 120" in text
    assert "not reached at 120" in text
    assert "knee at level 16" in text
    slow = quick[:-1] + [
        _report(
            level=120,
            throughput=10.1,
            p95=30.0,
            outcomes={"reply": 400, "server_error": 80},
        )
    ]
    text = "\n".join(files.capacity_lines(slow, objective_s=10.0))
    assert "sustained 60" in text
    assert "level 120" in text and "server_error 80" in text
    assert "not reached" not in text


def test_compare_inside_the_margin_exits_zero(tmp_path):
    _write_cells(tmp_path / "run", _report(throughput=9.0, p95=1.1))
    _write_baseline(tmp_path / "base.json", _report())
    code = main(
        [
            "load",
            "compare",
            str(tmp_path / "run"),
            "--baseline",
            str(tmp_path / "base.json"),
            "--gated-levels",
            "30",
        ]
    )
    assert code == 0


def test_compare_outside_the_margin_exits_one_naming_the_metric(tmp_path, caplog):
    _write_cells(tmp_path / "run", _report(throughput=8.0, p95=1.0))
    _write_baseline(tmp_path / "base.json", _report())
    caplog.set_level(logging.INFO)
    code = main(
        [
            "load",
            "compare",
            str(tmp_path / "run"),
            "--baseline",
            str(tmp_path / "base.json"),
            "--gated-levels",
            "30",
        ]
    )
    assert code == 1
    assert "throughput" in caplog.text and "15% margin" in caplog.text


def test_an_invariant_breach_exits_three(tmp_path):
    _write_cells(
        tmp_path / "run",
        _report(breaches=("120 calls ended with 119 outcome(s)",)),
    )
    _write_baseline(tmp_path / "base.json", _report())
    code = main(
        [
            "load",
            "compare",
            str(tmp_path / "run"),
            "--baseline",
            str(tmp_path / "base.json"),
            "--gated-levels",
            "30",
        ]
    )
    assert code == 3


def test_a_fingerprint_mismatch_exits_two(tmp_path, caplog):
    _write_cells(tmp_path / "run", _report(fingerprint={"host": "h2"}))
    _write_baseline(tmp_path / "base.json", _report(fingerprint={"host": "h1"}))
    code = main(
        [
            "load",
            "compare",
            str(tmp_path / "run"),
            "--baseline",
            str(tmp_path / "base.json"),
            "--gated-levels",
            "30",
        ]
    )
    assert code == 2
    assert "host" in caplog.text


def test_a_forged_capability_record_exits_two(fake_route, tmp_path):
    class _Forged(_Fake):
        def get_model_capabilities(self) -> Any:
            return SimpleNamespace(guaranteed_concurrent_calls=-3)

    adapter = _Forged()
    routes = fake_route(adapter)
    code = main(
        [
            "load",
            "run",
            "--routes-file",
            str(routes),
            "--route",
            "fake-route",
            "--cell",
            "2:ainvoke",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert adapter.calls == 0


def test_the_report_carries_the_declared_floor():
    report = _run(ChatModel(_Fake(floor=8)), concurrency=16, entry="ainvoke")
    assert report.declared_floor == 8
    assert report.to_dict()["declared_floor"] == 8
    text = "\n".join(files.capacity_lines([report], objective_s=10.0))
    assert "level 16 exceeds the declared floor of 8" in text


def test_a_run_writes_only_under_out(fake_route, tmp_path):
    routes = fake_route(_Fake())
    before = {path for path in tmp_path.rglob("*")}
    out = tmp_path / "out"
    code = main(
        [
            "load",
            "run",
            "--routes-file",
            str(routes),
            "--route",
            "fake-route",
            "--levels",
            "2",
            "--entries",
            "ainvoke,astream",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    written = {path for path in tmp_path.rglob("*")} - before
    assert written and all(path == out or out in path.parents for path in written)
    assert sorted(p.name for p in (out / "cells").iterdir()) == [
        "2-ainvoke-rep1.json",
        "2-ainvoke-rep1.jsonl",
        "2-astream-rep1.json",
        "2-astream-rep1.jsonl",
    ]


def test_no_prompt_text_or_secret_reaches_the_files(fake_route, tmp_path):
    routes = fake_route(_Fake())
    out = tmp_path / "out"
    assert (
        main(
            [
                "load",
                "run",
                "--routes-file",
                str(routes),
                "--route",
                "fake-route",
                "--levels",
                "2",
                "--entries",
                "astream",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "load",
                "merge",
                str(out),
                "--report",
                str(out / "LOAD.md"),
                "--write-baseline",
                str(out / "baseline.json"),
            ]
        )
        == 0
    )
    text = "".join(path.read_text() for path in out.rglob("*") if path.is_file())
    assert _SECRET not in text
    for prompt in LoadProfile(concurrency=1).prompts:
        assert prompt not in text
    first = json.loads(
        (out / "cells" / "2-astream-rep1.jsonl").read_text().splitlines()[0]
    )
    assert len(first["prompt_digest"]) == 16


def test_an_already_bound_budget_is_measured_by_its_delta():
    model = ChatModel(_Fake())
    budget = CostBudget(
        pricing=CostRates(usd_per_prompt_token=1e-3, usd_per_completion_token=2e-3)
    )
    asyncio.run(budget.settle_usd(0.5))
    with cost_budget_scope(budget):
        report = _run(model, concurrency=4, entry="ainvoke")
        owed = 32 * asyncio.run(
            budget.cost_usd(Usage(prompt_tokens=10, completion_tokens=2))
        )
        assert report.spent_usd == pytest.approx(owed, rel=1e-9)
        assert report.owed_usd == pytest.approx(owed, rel=1e-9)
        assert budget.session_spent_usd == pytest.approx(0.5 + owed, rel=1e-9)
        assert report.invariant_breaches == ()


def test_the_stream_entry_counts_one_invocation_event_per_call():
    report = _run(ChatModel(_Fake()), concurrency=4, entry="astream")
    assert report.events == 32
    assert report.outcomes == {"reply": 32}
    assert report.reserved_usd == 0.0
    assert report.spent_usd == pytest.approx(report.owed_usd, rel=1e-9)
    assert report.spent_usd > 0.0
    assert report.invariant_breaches == ()


def test_merge_writes_the_report_and_a_median_baseline(tmp_path):
    _write_cells(
        tmp_path / "run",
        _report(throughput=9.0, p95=1.2),
        _report(throughput=10.0, p95=1.0),
        _report(throughput=12.0, p95=0.9),
    )
    report = tmp_path / "LOAD.md"
    baseline = tmp_path / "baseline.json"
    code = main(
        [
            "load",
            "merge",
            str(tmp_path / "run"),
            "--report",
            str(report),
            "--write-baseline",
            str(baseline),
        ]
    )
    assert code == 0
    (cell,) = json.loads(baseline.read_text())["cells"]
    assert cell["reps"] == 3
    assert cell["throughput_rps"] == 10.0
    assert cell["latency_p95_s"] == 1.0
    assert cell["spread"]["throughput_rps"] == pytest.approx(0.1207, abs=1e-3)
    text = report.read_text()
    assert "route-a" in text and "| ainvoke | 30 |" in text


def test_a_cell_option_runs_that_one_cell(fake_route, tmp_path):
    adapter = _Fake()
    routes = fake_route(adapter)
    out = tmp_path / "out"
    code = main(
        [
            "load",
            "run",
            "--routes-file",
            str(routes),
            "--route",
            "fake-route",
            "--cell",
            "3:astream",
            "--out",
            str(out),
            "--fingerprint",
            "gpu=GPU2",
        ]
    )
    assert code == 0
    (cell,) = sorted((out / "cells").glob("*.json"))
    assert cell.name == "3-astream-rep1.json"
    data = json.loads(cell.read_text())
    assert data["calls"] == 32 and data["level"] == 3
    assert data["fingerprint"]["gpu"] == "GPU2"
    assert all(
        kwargs == {"max_tokens": 48, "temperature": 0.0}
        for kwargs in [dict(r.options) for r in adapter.requests]
    )


@pytest.mark.parametrize("level", [1, 4, 16])
def test_the_load_balancer_on_a_loopback_manager_holds_every_invariant(level, tmp_path):
    stub = _Stub()
    try:
        routes = tmp_path / "routes.yml"
        routes.write_text(
            "api_keys: {}\n"
            "default_model: lb\n"
            "models:\n"
            "  lb:\n"
            "    provider: load_balancer\n"
            f"    model_name: {MODEL}\n"
            "    kwargs:\n"
            f"      {{manager_ip: 127.0.0.1, port: {stub.port}, timeout: 10}}\n",
            encoding="utf-8",
        )
        out = tmp_path / "out"
        code = within(
            60,
            lambda: main(
                [
                    "load",
                    "run",
                    "--routes-file",
                    str(routes),
                    "--route",
                    "lb",
                    "--levels",
                    str(level),
                    "--entries",
                    "ainvoke,astream",
                    "--out",
                    str(out),
                ]
            ),
        )
    finally:
        stub.stop()
    assert code == 0
    calls = max(32, 4 * level)
    for entry in ("ainvoke", "astream"):
        data = json.loads((out / "cells" / f"{level}-{entry}-rep1.json").read_text())
        assert data["outcomes"] == {"reply": calls}
        assert data["events"] == calls
        assert data["invariant_breaches"] == []
        assert data["declared_floor"] is None
        assert data["ttft_simulated"] is (entry == "astream")
        assert data["peak_in_flight"] == level
    assert sum(stub.hits.values()) == 2 * calls


def test_past_the_knee_the_report_says_whether_calls_queue_or_are_refused():
    knee = _report(level=16, throughput=10.0, p95=0.2)
    queued = _report(level=60, throughput=10.0, p95=0.8)
    refused = _report(
        level=120, throughput=10.0, p95=1.5, outcomes={"reply": 400, "server_error": 80}
    )
    text = "\n".join(files.capacity_lines([knee, queued, refused], objective_s=10.0))
    assert "level 60: calls queue (p95 0.800 s against 0.200 s at the knee)" in text
    assert "level 120: typed refusal (server_error 80)" in text


def test_the_report_prints_the_fingerprint_every_cell_shares(tmp_path):
    cells = [
        _report(level=level, fingerprint={"host": "h1", "calls": str(4 * level)})
        for level in (30, 60)
    ]
    text = files.render(cells, objective_s=10.0)
    (line,) = [row for row in text.splitlines() if row.startswith("Fingerprint:")]
    assert line == "Fingerprint: host=h1"


def test_the_load_cli_does_not_log_a_line_per_http_request(
    fake_route, tmp_path, caplog
):
    async def chatty() -> None:
        logging.getLogger("httpx").info("HTTP Request: POST http://manager/chat")
        logging.getLogger("httpcore").info("connection opened")

    httpx_logger = logging.getLogger("httpx")
    before = httpx_logger.level
    routes = fake_route(_Fake(hold=chatty))
    caplog.set_level(logging.INFO)
    code = main(
        [
            "load",
            "run",
            "--routes-file",
            str(routes),
            "--route",
            "fake-route",
            "--cell",
            "2:ainvoke",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    assert not [r for r in caplog.records if r.name in ("httpx", "httpcore")]
    assert any(r.name == "fairlib.evaluation" for r in caplog.records)
    assert httpx_logger.level == before


def test_a_level_past_the_knee_states_its_p95_once():
    knee = _report(level=16, throughput=10.0, p95=0.2)
    queued = _report(level=60, throughput=10.0, p95=0.8)
    refused = _report(
        level=120, throughput=10.0, p95=1.5, outcomes={"reply": 400, "server_error": 80}
    )
    lines = files.capacity_lines([knee, queued, refused], objective_s=10.0)
    for level in ("level 60:", "level 120:"):
        (line,) = [text for text in lines if level in text]
        assert line.count("p95") == 1, line


def test_a_profile_on_no_model_entry_is_refused():
    with pytest.raises(ConfigurationError, match="must be one of ainvoke, astream"):
        LoadProfile(concurrency=1, entry="invoke")


def test_the_load_module_publishes_only_the_run_its_profile_and_its_report():
    assert sorted(load_module.__all__) == ["LoadProfile", "LoadReport", "run_load"]
    # The command line's settings stay readable module attributes.
    assert load_module.GATED_LEVELS == (30, 60)
    assert load_module.ENTRIES == ("ainvoke", "astream")


@pytest.mark.parametrize("entry", ["ainvoke", "astream"])
def test_a_client_task_that_ends_on_a_cancellation_ends_every_other_client(entry):
    async def self_cancelling() -> None:
        """Call 3 ends on a CancelledError of its own; every call takes 20 ms."""
        if adapter.calls == 4:
            raise asyncio.CancelledError()
        await asyncio.sleep(0.02)

    adapter = _Fake(hold=self_cancelling)
    model = ChatModel(adapter)
    profile = LoadProfile(concurrency=4, entry=entry, calls_per_client=25)

    async def main() -> int:
        with pytest.raises(asyncio.CancelledError):
            await run_load(model, profile)
        ended = adapter.calls
        # Calls still running would keep counting here.
        await asyncio.sleep(0.3)
        return adapter.calls - ended

    later = within(10, lambda: asyncio.run(main()))
    assert later == 0
    assert adapter.calls < 100


def _compare(run: Path, baseline: Path, *extra: str) -> int:
    return main(["load", "compare", str(run), "--baseline", str(baseline), *extra])


@pytest.mark.parametrize(
    "spoil",
    ["cell-not-utf8", "cell-is-a-directory", "cell-unreadable", "baseline-missing"]
    + ["baseline-not-utf8", "baseline-is-a-directory"],
)
def test_an_unreadable_input_to_compare_exits_two_naming_it(spoil, tmp_path, caplog):
    import os

    run, baseline = tmp_path / "run", tmp_path / "base.json"
    _write_cells(run, _report())
    _write_baseline(baseline, _report())
    cell = run / "cells" / "30-ainvoke-rep1.json"
    named = cell
    if spoil == "cell-not-utf8":
        cell.write_bytes(b'{"route": "\xff\xfe"}')
    elif spoil == "cell-is-a-directory":
        named = run / "cells" / "60-ainvoke-rep1.json"
        named.mkdir()
    elif spoil == "cell-unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads a file of any mode")
        cell.chmod(0)
    elif spoil == "baseline-missing":
        baseline.unlink()
        named = baseline
    elif spoil == "baseline-not-utf8":
        baseline.write_bytes(b"\xff" * 8)
        named = baseline
    else:
        baseline.unlink()
        baseline.mkdir()
        named = baseline
    try:
        code = _compare(run, baseline, "--gated-levels", "30")
    finally:
        if spoil == "cell-unreadable":
            cell.chmod(0o600)
    assert code == 2
    assert str(named) in caplog.text


@pytest.mark.parametrize("spoil", ["baseline-missing", "baseline-not-utf8"])
def test_an_unreadable_baseline_refuses_a_run_before_any_call(
    spoil, fake_route, tmp_path, caplog
):
    adapter = _Fake()
    routes = fake_route(adapter)
    baseline = tmp_path / "base.json"
    if spoil == "baseline-not-utf8":
        baseline.write_bytes(b"\xff" * 8)
    code = main(
        [
            "load",
            "run",
            "--routes-file",
            str(routes),
            "--route",
            "fake-route",
            "--cell",
            "30:ainvoke",
            "--gated-levels",
            "30",
            "--baseline",
            str(baseline),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert str(baseline) in caplog.text
    assert adapter.calls == 0


@pytest.mark.parametrize(
    "option",
    [
        ["--levels", "\u00b2"],
        ["--cell", "\u00b2:ainvoke"],
        ["--levels", "2", "--gated-levels", "\u00b3"],
        ["--levels", "\u0661\u0666"],
    ],
    ids=["levels-superscript", "cell-superscript", "gated-superscript", "arabic"],
)
def test_a_level_written_in_non_ascii_digits_is_refused_with_exit_two(
    option, fake_route, tmp_path, caplog
):
    adapter = _Fake()
    routes = fake_route(adapter)
    base = ["load", "run", "--routes-file", str(routes), "--route", "fake-route"]
    code = main(base + option + ["--out", str(tmp_path / "out")])
    assert code == 2
    assert "positive integers" in caplog.text
    assert adapter.calls == 0


def test_a_cell_with_no_entry_is_refused_naming_it(fake_route, tmp_path, caplog):
    adapter = _Fake()
    routes = fake_route(adapter)
    code = main(
        [
            "load",
            "run",
            "--routes-file",
            str(routes),
            "--route",
            "fake-route",
            "--cell",
            "16",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "--cell 16 names no entry" in caplog.text
    assert adapter.calls == 0


def test_a_run_with_a_baseline_that_measures_no_gated_level_exits_two(
    fake_route, tmp_path, caplog
):
    routes = fake_route(_Fake())
    baseline = tmp_path / "base.json"
    _write_baseline(baseline, _report(level=30), _report(level=60))
    code = main(
        [
            "load",
            "run",
            "--routes-file",
            str(routes),
            "--route",
            "fake-route",
            "--levels",
            "1,16",
            "--entries",
            "ainvoke",
            "--baseline",
            str(baseline),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "gated level" in caplog.text and "30, 60" in caplog.text


def test_compare_of_a_run_without_a_gated_level_exits_two(tmp_path, caplog):
    # A slow level-16 cell compared against a baseline of the gated levels
    # measures nothing the gate reads, so it is refused, never a pass.
    _write_cells(tmp_path / "run", _report(level=16, throughput=0.1, p95=99.0))
    _write_baseline(tmp_path / "base.json", _report(level=30), _report(level=60))
    code = _compare(tmp_path / "run", tmp_path / "base.json")
    assert code == 2
    assert "30, 60" in caplog.text
    one_missing = tmp_path / "one"
    _write_cells(one_missing, _report(level=30))
    caplog.clear()
    assert _compare(one_missing, tmp_path / "base.json") == 2
    assert "gated level 60" in caplog.text


# Every exact invariant fires when it breaks, not only holds when it holds.


def _breaches_of(**overrides: Any) -> tuple:
    profile = LoadProfile(concurrency=overrides.pop("level", 30), entry="ainvoke")
    calls = profile.calls
    values: Dict[str, Any] = dict(
        outcomes={"reply": calls},
        events=calls,
        digests_match=True,
        spent=0.5,
        owed=0.5,
        reserved=0.0,
    )
    values.update(overrides)
    return load_module._breaches(profile, **values)


def test_a_run_that_holds_every_invariant_reports_no_breach():
    assert _breaches_of() == ()


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"reserved": 1e-9}, "reserved after the run"),
        ({"events": 119}, "published 119 ModelInvocationEvent(s)"),
        ({"events": 121}, "published 121 ModelInvocationEvent(s)"),
        ({"outcomes": {"reply": 119}}, "120 calls ended with 119 outcome(s)"),
        ({"digests_match": False}, "do not carry each request's digest once"),
        ({"spent": 0.5, "owed": 0.6}, "the budget spent 0.500000000 USD"),
    ],
    ids=[
        "reservation-left",
        "event-dropped",
        "event-duplicated",
        "outcome-missing",
        "digest-crossed",
        "spent-differs-from-owed",
    ],
)
def test_each_invariant_is_a_breach_when_it_breaks(overrides, fragment):
    breaches = _breaches_of(**overrides)
    assert len(breaches) == 1, breaches
    assert fragment in breaches[0]


@pytest.mark.parametrize(
    ("level", "breached"),
    [(16, True), (17, False)],
    ids=["at-the-error-free-level", "above-it"],
)
def test_a_typed_error_is_a_breach_up_to_the_error_free_level(level, breached):
    calls = LoadProfile(concurrency=level, entry="ainvoke").calls
    breaches = _breaches_of(
        level=level,
        outcomes={"reply": calls - 1, "server_error": 1},
        events=calls,
    )
    found = [b for b in breaches if "typed error(s)" in b]
    assert bool(found) is breached, breaches


def test_a_failed_call_that_carries_no_usage_owes_nothing():
    # Every call fails typed, above the error-free level, under a budget that
    # reserves before each call: every reservation is handed back, nothing
    # is spent, and the events owe nothing.
    model = ChatModel(_Fake(outcome=lambda index: "server_error"))
    budget = CostBudget(
        session_usd_ceiling=100.0,
        pricing=CostRates(usd_per_prompt_token=1e-3, usd_per_completion_token=1e-3),
        estimated_completion_tokens=50,
    )
    with cost_budget_scope(budget):
        report = _run(model, concurrency=17, entry="ainvoke")
        assert report.outcomes == {"server_error": report.calls}
        assert report.spent_usd == 0.0
        assert report.owed_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert report.invariant_breaches == ()


def test_the_margin_is_three_times_the_baselines_spread_when_that_is_wider():
    baseline = _report(throughput=10.0, spread={"throughput_rps": 0.1})
    # A 25% fall is inside the 30% margin three times the spread makes.
    assert _report(throughput=7.5).compare(baseline) == ()
    (finding,) = _report(throughput=6.5).compare(baseline)
    assert "30% margin" in finding
    # With no spread the floor is the margin.
    (finding,) = _report(throughput=8.0).compare(_report(throughput=10.0))
    assert "15% margin" in finding


def _with_p99(report: LoadReport, p99: float) -> LoadReport:
    from dataclasses import replace

    return replace(report, latency_p99_s=p99)


@pytest.mark.parametrize(
    ("replies", "gated"),
    [(199, False), (200, True)],
    ids=["below-the-sample-floor", "at-the-sample-floor"],
)
def test_the_p99_is_gated_only_when_both_cells_hold_enough_replies(replies, gated):
    baseline = _with_p99(_report(replies=200, p95=1.0), 1.1)
    run = _with_p99(_report(replies=replies, p95=1.0), 9.0)
    findings = run.compare(baseline)
    assert any(f.startswith("p99") for f in findings) is gated, findings


def test_a_run_with_no_reply_is_outside_the_p95_margin():
    from dataclasses import replace

    run = replace(_report(), latency_p95_s=None, latency_p99_s=None)
    (finding,) = run.compare(_report())
    assert finding.startswith("p95 latency no reply")


@pytest.mark.parametrize(
    "other",
    [{"level": 60}, {"entry": "astream"}],
    ids=["another-level", "another-entry"],
)
def test_compare_refuses_a_baseline_of_another_cell(other):
    with pytest.raises(ConfigurationError, match="the baseline level"):
        _report().compare(_report(**other))


def test_a_reply_without_usage_charged_the_reserve_floor_is_owed_what_it_spent():
    model = ChatModel(_Fake(final=None))
    budget = CostBudget(
        session_usd_ceiling=100.0,
        pricing=CostRates(usd_per_prompt_token=1e-3, usd_per_completion_token=1e-3),
        estimated_completion_tokens=50,
    )
    with cost_budget_scope(budget):
        report = _run(model, concurrency=2, entry="ainvoke")
    assert report.spent_usd > 0.0
    assert report.owed_usd == pytest.approx(report.spent_usd, rel=1e-9)
    assert report.invariant_breaches == ()


@pytest.mark.parametrize(
    "final",
    [
        Usage(prompt_tokens=-3, completion_tokens=5),
        Usage(prompt_tokens="2", completion_tokens=5),  # type: ignore[arg-type]
        Usage(prompt_tokens=-3),
        Usage(prompt_tokens=0, completion_tokens=0),
    ],
    ids=["negative-beside-a-good-one", "text-beside-a-good-one", "negative", "zeros"],
)
def test_a_reply_whose_usage_cannot_be_priced_is_owed_the_floor_it_was_charged(final):
    model = ChatModel(_Fake(final=final))
    budget = CostBudget(
        session_usd_ceiling=100.0,
        pricing=CostRates(usd_per_prompt_token=1e-3, usd_per_completion_token=1e-3),
        estimated_completion_tokens=50,
    )
    with cost_budget_scope(budget):
        report = _run(model, concurrency=2, entry="ainvoke")
    assert report.spent_usd > 0.0
    assert report.owed_usd == pytest.approx(report.spent_usd, rel=1e-9)
    assert report.invariant_breaches == ()


class _HangsAfterAChunk(FakeAdapter):
    """Yields the events it is given, says so, and waits for ever."""

    def __init__(self, *events: Any) -> None:
        super().__init__()
        self._events = events
        self.yielded = asyncio.Event()

    async def generate(self, payload: object) -> AsyncIterator[Any]:
        for event in self._events:
            yield event
        self.yielded.set()
        await asyncio.Event().wait()


@pytest.mark.parametrize(
    "events",
    [
        (TextDelta("Hel"),),
        (TextDelta("Hel"), UsageDelta(Usage(prompt_tokens=1, completion_tokens=1))),
    ],
    ids=["a charge at the hold", "a charge at a usage"],
)
def test_a_stream_a_cancel_ended_owes_what_the_budget_charged_it(events):
    adapter = _HangsAfterAChunk(*events)
    model = ChatModel(adapter)
    messages = [Message.user("Hello there, my good friend")]
    budget = CostBudget(
        pricing=CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0)
    )
    recorder = load_module._Recorder(1)
    bus = AgentEventBus()
    bus.subscribe(ModelInvocationEvent, recorder.hear_invocation)
    model.bind_event_bus(bus)

    async def run() -> float:
        with cost_budget_scope(budget):
            task = asyncio.create_task(
                consume_model_stream(
                    model,
                    messages,
                    events=bus,
                    source=StreamSource.PLANNER,
                )
            )
            await asyncio.wait_for(adapter.yielded.wait(), 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 10)
        return await load_module._owed(budget, model, recorder, [messages])

    owed = within(30, lambda: asyncio.run(run()))
    assert budget.session_spent_usd > 0.0
    assert owed == pytest.approx(budget.session_spent_usd, rel=1e-9)
    assert budget.reserved_usd == 0.0


def _fails(*events: Any) -> Any:
    """A reply of the events and a failure built for this call, as a provider's is."""
    return (
        *events,
        DegradedResponse.for_kind(
            DegradedResponse.Kind.CONNECTION, "the stream broke", provider="fake"
        ),
    )


@pytest.mark.parametrize(
    "reply, spent, outcome",
    [
        pytest.param(
            lambda request: _fails(TextDelta("Hel")),
            6.0,
            "connection",
            id="a failure after a chunk, at the hold",
        ),
        pytest.param(
            lambda request: _fails(
                TextDelta("Hel"),
                UsageDelta(Usage(prompt_tokens=1, completion_tokens=1)),
            ),
            2.0,
            "connection",
            id="a failure after a chunk, at a usage",
        ),
        pytest.param(
            lambda request: (TextDelta("Hel"),),
            6.0,
            "adapter_error",
            id="a contract break after a chunk",
        ),
        pytest.param(
            lambda request: _fails(),
            0.0,
            "connection",
            id="a failure before a chunk",
        ),
        pytest.param(
            lambda request: (),
            0.0,
            "adapter_error",
            id="a contract break before a chunk",
        ),
    ],
)
def test_a_failed_stream_owes_what_the_budget_charged_it(reply, spent, outcome):
    budget = CostBudget(
        pricing=CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0)
    )
    with cost_budget_scope(budget):
        report = _run(
            ChatModel(FakeAdapter(reply)),
            concurrency=1,
            entry="astream",
            min_calls=4,
            prompts=("Hello there, my good friend",),
        )
    assert report.outcomes == {outcome: report.calls}
    assert report.spent_usd == pytest.approx(report.calls * spent, rel=1e-9)
    assert report.owed_usd == pytest.approx(report.spent_usd, rel=1e-9)
    assert report.reserved_usd == 0.0
    assert not [b for b in report.invariant_breaches if "the budget" in b]
