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
from typing import Any, Callable, Dict, List, Optional

import pytest

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.errors import DegradedResponse
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.evaluation import LoadProfile, LoadReport, run_load
from fairlib.evaluation import _load_files as files
from fairlib.evaluation import load as load_module
from fairlib.evaluation.__main__ import main
from fairlib.modules.mal import model_manager as manager_module
from tests.modules.mal.test_load_balancer_concurrency import MODEL, _Stub
from tests.wall_clock import within

_SECRET = "sk-load-test-secret-value"
_FINAL = Usage(prompt_tokens=10, completion_tokens=2, done_reason=DoneReason.STOP)


class _Fake(AbstractChatModel):
    """A chat model for the instrument: replies, or fails as scripted per call.

    outcome maps the call's index to "reply" or a DegradedResponse kind
    value, or "untyped" (a ValueError). hold is awaited inside ainvoke and
    sync_hold called inside invoke, so a test can gate calls in flight.
    ttft_delay is the wait between the stream's content-less usage chunk and
    its first content.
    """

    def __init__(
        self,
        *,
        streaming: bool = True,
        floor: Optional[int] = None,
        outcome: Optional[Callable[[int], str]] = None,
        hold: Optional[Callable[[], Any]] = None,
        sync_hold: Optional[Callable[[], None]] = None,
        ttft_delay: float = 0.0,
    ) -> None:
        self.streaming = streaming
        self.floor = floor
        self.outcome = outcome or (lambda index: "reply")
        self.hold = hold
        self.sync_hold = sync_hold
        self.ttft_delay = ttft_delay
        self._lock = threading.Lock()
        self._calls = 0
        self.kwargs: List[Dict[str, Any]] = []

    def _answer(self, kwargs: Dict[str, Any]) -> Message:
        with self._lock:
            index = self._calls
            self._calls += 1
            self.kwargs.append(dict(kwargs))
        what = self.outcome(index)
        if what == "reply":
            return Message(role="assistant", content="42", usage=_FINAL)
        if what == "untyped":
            raise ValueError("an untyped failure")
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind(what), "scripted failure", provider="fake"
        )

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            if self.sync_hold is not None:
                self.sync_hold()
            return call.completed(self._answer(kwargs))

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        async with self._invocation(messages) as call:
            if self.hold is not None:
                await self.hold()
            return call.completed(self._answer(kwargs))

    def stream(self, messages: List[Message], **kwargs: Any):
        yield self.invoke(messages, **kwargs)

    async def astream(self, messages: List[Message], **kwargs: Any):
        if not self.streaming:
            raise NotImplementedError
        await asyncio.sleep(0)
        yield Message(role="assistant", content="", usage=Usage(prompt_tokens=10))
        await asyncio.sleep(self.ttft_delay)
        yield Message(role="assistant", content="4")
        yield Message(role="assistant", content="2", usage=_FINAL)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=self.streaming,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=self.floor,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="FakeLoad",
            model_name="fake-model",
            provider="fake",
            adapter_kwargs={"api_key": _SECRET},
        )


def _run(model: AbstractChatModel, **profile: Any) -> LoadReport:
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
    """A routes file whose one route builds the given model through ModelManager."""

    def install(model: AbstractChatModel) -> Path:
        monkeypatch.setitem(
            manager_module._PROVIDERS, "fake-load", lambda **kwargs: model
        )
        routes = tmp_path / "routes.yml"
        routes.write_text(
            "api_keys: {}\n"
            "default_model: fake-route\n"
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

    report = _run(_Fake(hold=hold), concurrency=level, entry="ainvoke")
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
    script = ["reply", "server_error", "rate_limit", "untyped"]
    report = _run(
        _Fake(outcome=lambda index: script[index % 4]), concurrency=4, entry="ainvoke"
    )
    assert report.outcomes == {
        "reply": 8,
        "server_error": 8,
        "rate_limit": 8,
        "untyped:ValueError": 8,
    }
    assert report.calls == 32
    breaches = " | ".join(report.invariant_breaches)
    assert "8 call(s) ended untyped" in breaches
    assert "16 typed error(s) at level 4" in breaches


def test_time_to_first_content_skips_a_content_less_first_chunk():
    report = _run(_Fake(ttft_delay=0.2), concurrency=2, entry="astream", min_calls=4)
    assert report.ttft_simulated is False
    assert report.ttft_p50_s is not None and report.ttft_p50_s >= 0.18
    assert report.latency_p50_s is not None
    assert report.latency_p50_s >= report.ttft_p50_s
    assert report.invariant_breaches == ()


def test_a_model_that_does_not_stream_has_its_first_content_marked_simulated():
    report = _run(_Fake(streaming=False), concurrency=4, entry="astream")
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
        ]
    )
    assert code == 1
    assert "throughput" in caplog.text and "15% margin" in caplog.text


def test_an_invariant_breach_exits_three(tmp_path):
    _write_cells(
        tmp_path / "run",
        _report(breaches=("1 call(s) ended untyped: untyped:ValueError 1",)),
    )
    _write_baseline(tmp_path / "base.json", _report())
    code = main(
        [
            "load",
            "compare",
            str(tmp_path / "run"),
            "--baseline",
            str(tmp_path / "base.json"),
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
        ]
    )
    assert code == 2
    assert "host" in caplog.text


def test_a_forged_declared_floor_exits_two(fake_route, tmp_path):
    model = _Fake()
    record = model.get_model_capabilities()
    object.__setattr__(record, "guaranteed_concurrent_calls", -3)
    model.get_model_capabilities = lambda: record  # type: ignore[method-assign]
    routes = fake_route(model)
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
    assert model._calls == 0


def test_the_report_carries_the_declared_floor():
    report = _run(_Fake(floor=8), concurrency=16, entry="ainvoke")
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
            "invoke,ainvoke",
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
        "2-invoke-rep1.json",
        "2-invoke-rep1.jsonl",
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
    model = _Fake()
    budget = CostBudget(
        rates=CostRates(usd_per_prompt_token=1e-3, usd_per_completion_token=2e-3)
    )
    budget.settle_usd(0.5)
    model.bind_cost_budget(budget)
    report = _run(model, concurrency=4, entry="ainvoke")
    owed = 32 * budget.cost_usd(10, 2)
    assert report.spent_usd == pytest.approx(owed, rel=1e-9)
    assert report.owed_usd == pytest.approx(owed, rel=1e-9)
    assert budget.session_spent_usd == pytest.approx(0.5 + owed, rel=1e-9)
    assert model.cost_budget is budget
    assert report.invariant_breaches == ()


def test_the_stream_entry_counts_stream_end_events():
    report = _run(_Fake(), concurrency=4, entry="astream")
    assert report.events == 32
    assert report.outcomes == {"reply": 32}
    assert report.reserved_usd == 0.0
    assert report.spent_usd == pytest.approx(report.owed_usd, rel=1e-9)
    assert report.spent_usd > 0.0
    assert report.invariant_breaches == ()


def test_the_sync_entry_runs_level_threads_together():
    together = threading.Barrier(64, timeout=5.0)
    report = _run(
        _Fake(sync_hold=lambda: together.wait()),
        concurrency=64,
        entry="invoke",
        calls_per_client=1,
        min_calls=64,
    )
    assert report.outcomes == {"reply": 64}
    assert report.peak_in_flight == 64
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
    model = _Fake()
    routes = fake_route(model)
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
        kwargs == {"max_tokens": 48, "temperature": 0.0} for kwargs in model.kwargs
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
            f"      {{manager_ip: 127.0.0.1, port: {stub.port}, timeout: 10, "
            "preload_model: false, verbose: false}\n",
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
                    "invoke,ainvoke,astream",
                    "--out",
                    str(out),
                ]
            ),
        )
    finally:
        stub.stop()
    assert code == 0
    calls = max(32, 4 * level)
    for entry in ("invoke", "ainvoke", "astream"):
        data = json.loads((out / "cells" / f"{level}-{entry}-rep1.json").read_text())
        assert data["outcomes"] == {"reply": calls}
        assert data["events"] == calls
        assert data["invariant_breaches"] == []
        assert data["declared_floor"] is None
        assert data["ttft_simulated"] is (entry == "astream")
        assert data["peak_in_flight"] == level
    assert sum(stub.hits.values()) == 3 * calls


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
    class _Chatty(_Fake):
        async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
            logging.getLogger("httpx").info("HTTP Request: POST http://manager/chat")
            logging.getLogger("httpcore").info("connection opened")
            return await super().ainvoke(messages, **kwargs)

    httpx_logger = logging.getLogger("httpx")
    before = httpx_logger.level
    routes = fake_route(_Chatty())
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
