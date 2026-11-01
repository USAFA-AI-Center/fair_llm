# <NOT_REVIEWED>
"""Concurrent load against a chat model: throughput, latency, and the exact invariants.

run_load drives one AbstractChatModel at a fixed concurrency on one call
entry, closed loop: each client sends its next call when its last one has
ended, until the profile's calls are spent. invoke runs on as many threads
of their own as there are clients, ainvoke and astream on as many tasks.
The LoadReport it returns holds the throughput, the latency percentiles,
the time to the first content of a stream, the outcomes by DegradedResponse
kind, the peak count of calls in flight, the model's declared
guaranteed_concurrent_calls, and the invariants every run holds exactly:
each call ends in a reply or a typed AdapterError, each publishes one event
(a ModelInvocationEvent on invoke and ainvoke, a ModelStreamEndEvent on a
stream) carrying its own request's digest, the budget spends what those
events owe and holds no reservation after, and no call fails at a level of
16 or less. LoadReport.compare measures a run against a baseline's margin.
A prompt is written only as its digest.

The module reads fairlib's core and the standard library only; the command
line (python -m fairlib.evaluation load) builds the route through the
evaluation grid's composition root.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import math
import platform
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    cast,
)

from fairlib.core._model_gates import concurrency_floor
from fairlib.core.budget import (
    CostBudget,
    CostRates,
    cost_budget_scope,
    current_cost_budget,
)
from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
    DegradedResponse,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.limits import exact_isinstance, exception_type_name
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import request_digest
from fairlib.core.streaming import consume_model_stream
from fairlib.core.types import ModelDescription

__all__ = [
    "LoadProfile",
    "LoadReport",
    "run_load",
]

ENTRIES: Tuple[str, ...] = ("invoke", "ainvoke", "astream")
"""The call entries a run drives: invoke from threads, ainvoke and astream from tasks."""

PROMPTS: Tuple[str, ...] = (
    "Reply with only the integer that follows 41",
    "Reply with only the integer that follows 99",
    "Reply with only the integer that follows 7",
    "Reply with only the integer that follows 255",
    "Reply with only the integer that follows 1000",
    "Reply with only the integer that follows 12",
    "Reply with only the integer that follows 63",
    "Reply with only the integer that follows 314",
)
"""The fixed one-number prompts; call i sends PROMPTS[i % 8] as its one user message."""

GATED_LEVELS: Tuple[int, ...] = (30, 60)
"""The levels whose timings a comparison gates; the others are reported."""

MARGIN_FLOOR = 0.15
"""The smallest margin: throughput may fall, and p95 or p99 rise, by this share."""

P99_MIN_SAMPLES = 200
"""The replies a cell needs, in the run and the baseline, before its p99 is gated."""

ERROR_FREE_LEVEL = 16
"""At this level or below, any typed error is an invariant breach."""

LATENCY_OBJECTIVE_SECONDS = 10.0
"""The p95 a level must stay within to count as sustained."""

BASELINE_FORMAT = "fairlib.load.baseline"
"""The format tag of a baseline file."""

_MAX_CONCURRENCY = 10_000
_MAX_CALLS = 1_000_000
# Float sums taken in different orders differ in the last bits only.
_BUDGET_REL_TOL = 1e-9
_BUDGET_ABS_TOL = 1e-12


def _positive_int(name: str, value: object, ceiling: int) -> int:
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ConfigurationError(
            f"LoadProfile {name} must be an int from 1 to {ceiling}."
        )
    return value


def _is_number(value: object) -> bool:
    """Whether value is a finite int or float (a bool is neither)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _finite(name: str, value: object, *, positive: bool) -> float:
    if not isinstance(value, (int, float)) or not _is_number(value):
        raise ConfigurationError(f"LoadProfile {name} must be a finite number.")
    number = float(value)
    if number < 0 or (positive and number == 0):
        bound = "above 0" if positive else "at least 0"
        raise ConfigurationError(f"LoadProfile {name} must be {bound}.")
    return number


@dataclass(frozen=True)
class LoadProfile:
    """What run_load sends: how many clients, on which entry, how many calls of which prompts.

    concurrency clients run at once, closed loop, until calls (the larger of
    min_calls and concurrency times calls_per_client) have been sent. Call i
    carries prompts[i % len(prompts)] as its one user message, with
    max_tokens and temperature when the model declares those generation
    options. usd_per_token prices prompt and completion tokens alike on the
    budget run_load binds when the model has none bound.

    Raises:
        ConfigurationError: When a field is out of range, the entry is not
            one of ENTRIES, or a prompt is not a non-empty str.
    """

    concurrency: int
    entry: str = "ainvoke"
    calls_per_client: int = 4
    min_calls: int = 32
    prompts: Tuple[str, ...] = PROMPTS
    max_tokens: int = 48
    temperature: float = 0.0
    usd_per_token: float = 1e-6

    def __post_init__(self) -> None:
        _positive_int("concurrency", self.concurrency, _MAX_CONCURRENCY)
        _positive_int("calls_per_client", self.calls_per_client, _MAX_CALLS)
        _positive_int("min_calls", self.min_calls, _MAX_CALLS)
        _positive_int("max_tokens", self.max_tokens, _MAX_CALLS)
        if type(self.entry) is not str or self.entry not in ENTRIES:
            raise ConfigurationError(
                f"LoadProfile entry must be one of {', '.join(ENTRIES)}."
            )
        prompts = tuple(self.prompts) if isinstance(self.prompts, (list, tuple)) else ()
        if not prompts or not all(type(p) is str and p for p in prompts):
            raise ConfigurationError(
                "LoadProfile prompts must be a non-empty sequence of non-empty str."
            )
        object.__setattr__(self, "prompts", prompts)
        object.__setattr__(
            self,
            "temperature",
            _finite("temperature", self.temperature, positive=False),
        )
        object.__setattr__(
            self,
            "usd_per_token",
            _finite("usd_per_token", self.usd_per_token, positive=True),
        )
        if self.calls > _MAX_CALLS:
            raise ConfigurationError(
                f"LoadProfile sends at most {_MAX_CALLS} calls; got {self.calls}."
            )

    @property
    def calls(self) -> int:
        """The calls the run sends: the larger of min_calls and concurrency x calls_per_client."""
        return max(self.min_calls, self.concurrency * self.calls_per_client)


def _frozen(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class LoadReport:
    """One run of one profile: what the calls did, and whether the invariants held.

    outcomes counts every call by how it ended: "reply", the value of the
    DegradedResponse kind it raised, "adapter_error" for any other
    AdapterError, or "untyped:<type>" for an error that is not an
    AdapterError. Latencies are over replies, in seconds; throughput is
    replies per second of the run's wall time. ttft is the time to the
    first chunk with content on astream (None on the other entries), and
    ttft_simulated marks a model that does not stream, whose first content
    is its whole reply. peak_in_flight is the most calls the run had in
    flight at once; declared_floor is the model's
    guaranteed_concurrent_calls. events counts the calls' events
    (ModelInvocationEvent, or ModelStreamEndEvent on astream); spent_usd is
    what the budget charged during the run, owed_usd what those events owe,
    and reserved_usd what the budget still held after it. A report merged
    from repetitions carries reps and spread, the coefficient of variation
    of each timing across them. records holds one entry per call and is
    written as JSONL, never into the report's own file.
    """

    route: str
    entry: str
    level: int
    calls: int
    outcomes: Mapping[str, int]
    duration_s: float
    throughput_rps: float
    latency_p50_s: Optional[float]
    latency_p95_s: Optional[float]
    latency_p99_s: Optional[float]
    ttft_p50_s: Optional[float]
    ttft_p95_s: Optional[float]
    ttft_simulated: bool
    peak_in_flight: int
    declared_floor: Optional[int]
    events: int
    spent_usd: float
    owed_usd: float
    reserved_usd: float
    invariant_breaches: Tuple[str, ...]
    fingerprint: Mapping[str, str]
    reps: int = 1
    spread: Mapping[str, float] = field(default_factory=dict)
    records: Tuple[Mapping[str, Any], ...] = field(
        default=(), repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcomes", _frozen(self.outcomes))
        object.__setattr__(self, "fingerprint", _frozen(self.fingerprint))
        object.__setattr__(self, "spread", _frozen(self.spread))
        object.__setattr__(self, "invariant_breaches", tuple(self.invariant_breaches))

    @property
    def replies(self) -> int:
        """The calls that returned a reply."""
        return self.outcomes.get("reply", 0)

    @property
    def untyped(self) -> int:
        """The calls that ended in an error that is not an AdapterError."""
        return sum(
            n for kind, n in self.outcomes.items() if kind.startswith("untyped:")
        )

    @property
    def typed_errors(self) -> int:
        """The calls that ended in a typed AdapterError."""
        return sum(self.outcomes.values()) - self.replies - self.untyped

    def compare(self, baseline: "LoadReport") -> Tuple[str, ...]:
        """The timings by which this run falls outside the baseline's margin; empty when inside.

        The margin of each timing is the larger of MARGIN_FLOOR and three
        times the baseline's spread for it. Throughput may fall, and the p95
        latency rise, by the margin; the p99 is compared only when both
        cells hold at least P99_MIN_SAMPLES replies. The invariants are not
        timings: read invariant_breaches for them.

        Raises:
            ConfigurationError: When the two reports measure a different
                level or entry, or their fingerprints differ (the message
                names the keys).
        """
        if (self.level, self.entry) != (baseline.level, baseline.entry):
            raise ConfigurationError(
                f"The run measures level {self.level} {self.entry}, the baseline "
                f"level {baseline.level} {baseline.entry}."
            )
        keys = sorted(
            key
            for key in set(self.fingerprint) | set(baseline.fingerprint)
            if self.fingerprint.get(key) != baseline.fingerprint.get(key)
        )
        if keys:
            raise ConfigurationError(
                "The run's fingerprint differs from the baseline's at "
                f"{', '.join(keys)}; a run compares only against a baseline "
                "of the same route, profile and host."
            )
        findings: List[str] = []
        margin = self._margin(baseline, "throughput_rps")
        if self.throughput_rps < baseline.throughput_rps * (1 - margin):
            findings.append(
                f"throughput {self.throughput_rps:.2f}/s is below the baseline's "
                f"{baseline.throughput_rps:.2f}/s by more than the {margin:.0%} margin"
            )
        timings = [("p95", "latency_p95_s")]
        if min(self.replies, baseline.replies) >= P99_MIN_SAMPLES:
            timings.append(("p99", "latency_p99_s"))
        for label, name in timings:
            mine: Optional[float] = getattr(self, name)
            theirs: Optional[float] = getattr(baseline, name)
            if theirs is None:
                continue
            margin = self._margin(baseline, name)
            if mine is None or mine > theirs * (1 + margin):
                shown = "no reply" if mine is None else f"{mine:.3f} s"
                findings.append(
                    f"{label} latency {shown} is above the baseline's {theirs:.3f} s "
                    f"by more than the {margin:.0%} margin"
                )
        return tuple(findings)

    @staticmethod
    def _margin(baseline: "LoadReport", metric: str) -> float:
        return max(MARGIN_FLOOR, 3 * baseline.spread.get(metric, 0.0))

    def to_dict(self) -> Dict[str, Any]:
        """The report as JSON data, without its per-call records."""
        return {
            "route": self.route,
            "entry": self.entry,
            "level": self.level,
            "calls": self.calls,
            "outcomes": dict(sorted(self.outcomes.items())),
            "duration_s": self.duration_s,
            "throughput_rps": self.throughput_rps,
            "latency_p50_s": self.latency_p50_s,
            "latency_p95_s": self.latency_p95_s,
            "latency_p99_s": self.latency_p99_s,
            "ttft_p50_s": self.ttft_p50_s,
            "ttft_p95_s": self.ttft_p95_s,
            "ttft_simulated": self.ttft_simulated,
            "peak_in_flight": self.peak_in_flight,
            "declared_floor": self.declared_floor,
            "events": self.events,
            "spent_usd": self.spent_usd,
            "owed_usd": self.owed_usd,
            "reserved_usd": self.reserved_usd,
            "invariant_breaches": list(self.invariant_breaches),
            "fingerprint": dict(sorted(self.fingerprint.items())),
            "reps": self.reps,
            "spread": dict(sorted(self.spread.items())),
        }

    @classmethod
    def from_dict(cls, data: object) -> "LoadReport":
        """Rebuild a report from to_dict's data.

        Raises:
            ConfigurationError: When data is not that shape: a field is
                missing, unknown, or of the wrong type.
        """
        return _report_from(data)


def _number(data: Mapping[str, Any], name: str, *, optional: bool = False) -> Any:
    value: object = data.get(name)
    if value is None and optional:
        return None
    if not isinstance(value, (int, float)) or not _is_number(value):
        raise ConfigurationError(f"A load report's {name} is not a finite number.")
    return float(value)


def _count(data: Mapping[str, Any], name: str, *, optional: bool = False) -> Any:
    value = data.get(name)
    if value is None and optional:
        return None
    if type(value) is not int or value < 0:
        raise ConfigurationError(f"A load report's {name} is not a count.")
    return value


def _string_map(data: Mapping[str, Any], name: str, kind: type) -> Dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict) or not all(
        type(k) is str and type(v) in ((kind,) if kind is not float else (int, float))
        for k, v in value.items()
    ):
        raise ConfigurationError(
            f"A load report's {name} is not a map of {kind.__name__}."
        )
    return dict(value)


def _report_from(data: object) -> LoadReport:
    if not isinstance(data, dict):
        raise ConfigurationError("A load report is not a JSON object.")
    fields = set(LoadReport.__dataclass_fields__) - {"records"}
    unknown = sorted(set(data) - fields)
    missing = sorted(fields - set(data))
    if unknown or missing:
        raise ConfigurationError(
            "A load report's fields differ from LoadReport's: "
            f"unknown {unknown or 'none'}, missing {missing or 'none'}."
        )
    route, entry = data["route"], data["entry"]
    breaches = data["invariant_breaches"]
    if type(route) is not str or entry not in ENTRIES:
        raise ConfigurationError("A load report's route or entry is not valid.")
    if type(data["ttft_simulated"]) is not bool:
        raise ConfigurationError("A load report's ttft_simulated is not a bool.")
    if not isinstance(breaches, list) or not all(type(b) is str for b in breaches):
        raise ConfigurationError(
            "A load report's invariant_breaches is not a list of str."
        )
    return LoadReport(
        route=route,
        entry=entry,
        level=_count(data, "level"),
        calls=_count(data, "calls"),
        outcomes=_string_map(data, "outcomes", int),
        duration_s=_number(data, "duration_s"),
        throughput_rps=_number(data, "throughput_rps"),
        latency_p50_s=_number(data, "latency_p50_s", optional=True),
        latency_p95_s=_number(data, "latency_p95_s", optional=True),
        latency_p99_s=_number(data, "latency_p99_s", optional=True),
        ttft_p50_s=_number(data, "ttft_p50_s", optional=True),
        ttft_p95_s=_number(data, "ttft_p95_s", optional=True),
        ttft_simulated=data["ttft_simulated"],
        peak_in_flight=_count(data, "peak_in_flight"),
        declared_floor=_count(data, "declared_floor", optional=True),
        events=_count(data, "events"),
        spent_usd=_number(data, "spent_usd"),
        owed_usd=_number(data, "owed_usd"),
        reserved_usd=_number(data, "reserved_usd"),
        invariant_breaches=tuple(breaches),
        fingerprint=_string_map(data, "fingerprint", str),
        reps=_count(data, "reps"),
        spread={k: float(v) for k, v in _string_map(data, "spread", float).items()},
    )


class _Call(NamedTuple):
    """One call's measurement."""

    client: int
    started: float
    ended: float
    kind: str
    ttft: Optional[float]
    usage: Optional[Usage]


class _Recorder:
    """What a run hands out, measures and hears, under one lock.

    Calls end on several threads on the invoke entry, and the model's
    events arrive on those threads, so every count is taken under the lock.
    """

    def __init__(self, calls: int) -> None:
        self._lock = threading.Lock()
        self._next = 0
        self._inside = 0
        self._stopped = False
        self.calls = calls
        self.peak = 0
        self.results: List[Optional[_Call]] = [None] * calls
        self.invocations: List[ModelInvocationEvent] = []
        self.stream_ends: List[ModelStreamEndEvent] = []

    def take(self) -> Optional[int]:
        """The next call's index, or None when every call has been handed out or the run stopped."""
        with self._lock:
            if self._stopped or self._next >= self.calls:
                return None
            index = self._next
            self._next += 1
            return index

    def stop(self) -> None:
        """Hand out no further call: the run ended early."""
        with self._lock:
            self._stopped = True

    def enter(self) -> float:
        with self._lock:
            self._inside += 1
            self.peak = max(self.peak, self._inside)
        return time.monotonic()

    def leave(self, index: int, call: _Call) -> None:
        with self._lock:
            self._inside -= 1
            self.results[index] = call

    def hear_invocation(self, event: ModelInvocationEvent) -> None:
        with self._lock:
            self.invocations.append(event)

    def hear_stream_end(self, event: ModelStreamEndEvent) -> None:
        with self._lock:
            self.stream_ends.append(event)


def _failure_kind(exc: Exception) -> str:
    """How a call that raised ended: its DegradedResponse kind, adapter_error, or untyped."""
    if exact_isinstance(exc, DegradedResponse):
        # A fairlib error's own fields are trusted, whoever raised it.
        return cast(DegradedResponse, exc).kind.value
    if exact_isinstance(exc, AdapterError):
        return "adapter_error"
    return f"untyped:{exception_type_name(exc)}"


def _reply_usage(reply: object) -> Tuple[str, Optional[Usage]]:
    """How a call that returned ended, and the usage its reply carries."""
    if not exact_isinstance(reply, Message):
        return f"untyped:{type(reply).__name__}", None
    usage = cast(Message, reply).usage
    return "reply", usage if exact_isinstance(usage, Usage) else None


class _Driver:
    """Runs one profile's calls against one model and records each."""

    def __init__(
        self,
        model: AbstractChatModel,
        profile: LoadProfile,
        options: Mapping[str, Any],
        requests: Sequence[List[Message]],
        recorder: _Recorder,
    ) -> None:
        self.model = model
        self.profile = profile
        self.options = dict(options)
        self.requests = requests
        self.recorder = recorder
        # The first error that is not an Exception a client thread raised.
        self._escaped: Optional[BaseException] = None

    async def run(self) -> None:
        if self.profile.entry == "invoke":
            await self._threads()
        else:
            await self._tasks()

    async def _tasks(self) -> None:
        tasks = [
            asyncio.ensure_future(self._task_client(client))
            for client in range(self.profile.concurrency)
        ]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # A cancellation of the run, or a client that ended on one,
            # ends every client: none sends another call.
            self.recorder.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _task_client(self, client: int) -> None:
        while (index := self.recorder.take()) is not None:
            messages = self.requests[index]
            started = self.recorder.enter()
            first: List[float] = []
            kind, usage = "untyped:none", None
            try:
                if self.profile.entry == "ainvoke":
                    kind, usage = _reply_usage(
                        await self.model.ainvoke(messages, **self.options)
                    )
                else:
                    kind, usage = await self._stream(messages, first)
            except Exception as exc:
                kind = _failure_kind(exc)
            finally:
                ended = time.monotonic()
                ttft = first[0] - started if first else None
                self.recorder.leave(
                    index, _Call(client, started, ended, kind, ttft, usage)
                )

    async def _stream(
        self, messages: List[Message], first: List[float]
    ) -> Tuple[str, Optional[Usage]]:
        def chunk(event: ModelStreamChunkEvent) -> None:
            if not first:
                first.append(time.monotonic())

        bus = AgentEventBus()
        bus.subscribe(ModelStreamChunkEvent, chunk)
        bus.subscribe(ModelStreamEndEvent, self.recorder.hear_stream_end)
        result = await consume_model_stream(
            self.model,
            messages,
            events=bus,
            source=StreamSource.PLANNER,
            generation_options=self.options,
        )
        return "reply", result.usage

    async def _threads(self) -> None:
        loop = asyncio.get_running_loop()
        finished = asyncio.Event()
        lock = threading.Lock()
        remaining = [self.profile.concurrency]
        self._escaped = None

        def run(client: int) -> None:
            try:
                self._thread_client(client)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the run's task
                # The other clients send no further call.
                self.recorder.stop()
                with lock:
                    if self._escaped is None:
                        self._escaped = exc
            finally:
                with lock:
                    remaining[0] -= 1
                    last = remaining[0] == 0
                if last:
                    try:
                        loop.call_soon_threadsafe(finished.set)
                    except RuntimeError:
                        # The run was cancelled and its loop has closed.
                        pass

        # Daemon threads: a client still in a call when the run is
        # cancelled ends with that call and never holds the process open.
        # Each runs in a copy of this context, so the run's budget reaches it.
        threads = [
            threading.Thread(
                target=contextvars.copy_context().run,
                args=(run, client),
                name=f"fairlib-load-{client}",
                daemon=True,
            )
            for client in range(self.profile.concurrency)
        ]
        for thread in threads:
            thread.start()
        try:
            await finished.wait()
        except BaseException:
            self.recorder.stop()
            raise
        for thread in threads:
            thread.join()
        if self._escaped is not None:
            raise self._escaped

    def _thread_client(self, client: int) -> None:
        while (index := self.recorder.take()) is not None:
            started = self.recorder.enter()
            kind, usage = "untyped:none", None
            try:
                kind, usage = _reply_usage(
                    self.model.invoke(self.requests[index], **self.options)
                )
            except Exception as exc:
                kind = _failure_kind(exc)
            finally:
                call = _Call(client, started, time.monotonic(), kind, None, usage)
                self.recorder.leave(index, call)


def _percentile(values: Sequence[float], q: int) -> Optional[float]:
    """The nearest-rank q-th percentile of values; None when there are none."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (q * len(ordered) + 99) // 100
    return ordered[max(0, rank - 1)]


def _charge(budget: CostBudget, usage: Optional[Usage], floor: float) -> float:
    """What the budget charges a settled call: its usage's cost, or the reserve floor."""
    prompt = usage.prompt_tokens if usage is not None else None
    completion = usage.completion_tokens if usage is not None else None
    counts = [n for n in (prompt, completion) if type(n) is int and n > 0]
    if not counts:
        return max(0.0, floor)
    return budget.cost_usd(
        prompt if type(prompt) is int and prompt > 0 else 0,
        completion if type(completion) is int and completion > 0 else 0,
    )


def _owed(
    budget: CostBudget,
    model: AbstractChatModel,
    entry: str,
    recorder: _Recorder,
    requests: Sequence[List[Message]],
) -> float:
    """What the run's events owe the budget, by the charge rule of each event.

    A completed call owes its usage's cost, or the reserve floor (the
    estimate the budget reserved for its request) when that usage holds no
    token count. A failed call owes the same when its event carries a usage
    (the usage it was charged on), and nothing when it carries none (it was
    released uncharged).
    """
    owed = 0.0
    floors: Dict[str, float] = {}
    for messages in requests:
        digest = request_digest(messages)
        if digest not in floors:
            floors[digest] = budget.estimate_call_usd(model, messages)
    if entry != "astream":
        for event in recorder.invocations:
            if (
                event.outcome is ModelInvocationOutcome.COMPLETED
                or event.usage is not None
            ):
                floor = floors.get(event.request_digest, 0.0)
                owed += _charge(budget, event.usage, floor)
        return owed
    for end in recorder.stream_ends:
        floor = floors.get(end.request_digest or "", 0.0)
        if end.finish_reason is StreamFinishReason.COMPLETED or (
            end.finish_reason is StreamFinishReason.DEGRADED and end.usage is not None
        ):
            owed += _charge(budget, end.usage, floor)
    return owed


def _fingerprint(
    description: ModelDescription,
    profile: LoadProfile,
    options: Mapping[str, Any],
    extra: Mapping[str, str],
) -> Dict[str, str]:
    prompts = hashlib.sha256("\n".join(profile.prompts).encode("utf-8")).hexdigest()
    marks = {
        "adapter": str(description.adapter),
        "model": str(description.model_name),
        "provider": str(description.provider),
        "host": platform.node(),
        "prompts": prompts[:16],
        "options": ",".join(f"{k}={v}" for k, v in sorted(options.items())),
        "calls": str(profile.calls),
    }
    for key, value in extra.items():
        if type(key) is not str or type(value) is not str or not key:
            raise ConfigurationError(
                "A fingerprint entry is a non-empty str key and a str value."
            )
        if key in marks:
            raise ConfigurationError(
                f"The fingerprint key {key!r} is set by the instrument itself."
            )
        marks[key] = value
    return marks


def _breaches(
    profile: LoadProfile,
    outcomes: Mapping[str, int],
    events: int,
    digests_match: bool,
    spent: float,
    owed: float,
    reserved: float,
) -> Tuple[str, ...]:
    calls = profile.calls
    found: List[str] = []
    untyped = {kind: n for kind, n in outcomes.items() if kind.startswith("untyped:")}
    if untyped:
        named = ", ".join(f"{kind} {n}" for kind, n in sorted(untyped.items()))
        found.append(f"{sum(untyped.values())} call(s) ended untyped: {named}")
    ended = sum(outcomes.values())
    if ended != calls:
        found.append(f"{calls} calls ended with {ended} outcome(s)")
    event_name = (
        "ModelStreamEndEvent" if profile.entry == "astream" else "ModelInvocationEvent"
    )
    if events != calls:
        found.append(
            f"{calls} {profile.entry} calls published {events} {event_name}(s); "
            "one per call is the contract"
        )
    elif not digests_match:
        found.append(
            f"the {event_name}s of {calls} {profile.entry} calls do not carry each "
            "request's digest once"
        )
    if not math.isclose(spent, owed, rel_tol=_BUDGET_REL_TOL, abs_tol=_BUDGET_ABS_TOL):
        found.append(
            f"the budget spent {spent:.9f} USD where the events owe {owed:.9f} USD"
        )
    if reserved != 0.0:
        found.append(f"the budget holds {reserved:.9f} USD reserved after the run")
    typed = ended - outcomes.get("reply", 0) - sum(untyped.values())
    if profile.concurrency <= ERROR_FREE_LEVEL and typed:
        found.append(
            f"{typed} typed error(s) at level {profile.concurrency}; none is allowed "
            f"at level {ERROR_FREE_LEVEL} or below"
        )
    return tuple(found)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


async def run_load(
    model: AbstractChatModel,
    profile: LoadProfile,
    *,
    route: Optional[str] = None,
    fingerprint: Optional[Mapping[str, str]] = None,
) -> LoadReport:
    """Run profile's calls against model at its concurrency and report what they did.

    The run binds a bus of its own to the model for its length, and
    measures the CostBudget in force (cost_budget_scope) by the change in its
    spend; with none in force it opens a scope on a fixed-rate one of its own.
    A call that raises anything but an Exception (a cancellation,
    an interrupt), or a cancellation of the run itself, ends the run with
    it, and no client sends another call: on ainvoke and astream every
    other client is cancelled before the run re-raises, and on invoke a
    thread that is still in a call finishes that call on its own, after
    the run has ended, and then stops.

    Args:
        model: The chat model under load.
        profile: The concurrency, entry, calls and prompts.
        route: The name the report gives the model (its model_name by default).
        fingerprint: Pairs that identify the run's environment beyond what
            the instrument records (adapter, model, provider, host, prompts,
            options, calls); a comparison refuses a baseline whose pairs differ.

    Raises:
        ConfigurationError: When the model's declared
            guaranteed_concurrent_calls is neither a positive int nor None,
            or a fingerprint pair is not a str key and value or repeats a key
            the instrument sets.
    """
    capabilities = model.get_model_capabilities()
    floor = concurrency_floor(capabilities)
    streams = getattr(capabilities, "streaming", False) is True
    declared = getattr(capabilities, "generation_options", frozenset())
    options = {
        name: value
        for name, value in (
            ("max_tokens", profile.max_tokens),
            ("temperature", profile.temperature),
        )
        if name in declared
    }
    description = model.describe_config()
    marks = _fingerprint(description, profile, options, fingerprint or {})
    requests = [
        [Message.user(profile.prompts[i % len(profile.prompts)])]
        for i in range(profile.calls)
    ]
    recorder = _Recorder(profile.calls)
    bus = AgentEventBus()
    bus.subscribe(ModelInvocationEvent, recorder.hear_invocation)
    budget = current_cost_budget()
    if budget is None:
        rate = profile.usd_per_token
        budget = CostBudget(
            rates=CostRates(usd_per_prompt_token=rate, usd_per_completion_token=rate)
        )
    spent_before = budget.session_spent_usd
    reserved_before = budget.reserved_usd
    model.bind_event_bus(bus)
    try:
        with cost_budget_scope(budget):
            await _Driver(model, profile, options, requests, recorder).run()
    finally:
        model.unbind_event_bus(bus)
    spent = budget.session_spent_usd - spent_before
    reserved = budget.reserved_usd - reserved_before
    owed = _owed(budget, model, profile.entry, recorder, requests)
    return _report(
        profile,
        route or str(description.model_name),
        recorder,
        requests,
        streams=streams,
        floor=floor,
        marks=marks,
        spent=spent,
        owed=owed,
        reserved=reserved,
    )


def _report(
    profile: LoadProfile,
    route: str,
    recorder: _Recorder,
    requests: Sequence[List[Message]],
    *,
    streams: bool,
    floor: Optional[int],
    marks: Mapping[str, str],
    spent: float,
    owed: float,
    reserved: float,
) -> LoadReport:
    results = [call for call in recorder.results if call is not None]
    outcomes = Counter(call.kind for call in results)
    replies = [call for call in results if call.kind == "reply"]
    latencies = [call.ended - call.started for call in replies]
    ttfts = [call.ttft for call in replies if call.ttft is not None]
    duration = (
        max(call.ended for call in results) - min(call.started for call in results)
        if results
        else 0.0
    )
    if profile.entry == "astream":
        heard = [end.request_digest or "" for end in recorder.stream_ends]
    else:
        heard = [event.request_digest for event in recorder.invocations]
    expected = Counter(request_digest(messages) for messages in requests)
    records = tuple(
        {
            "call": index,
            "client": call.client,
            "prompt_digest": _digest(profile.prompts[index % len(profile.prompts)]),
            "outcome": call.kind,
            "latency_s": round(call.ended - call.started, 6),
            "ttft_s": None if call.ttft is None else round(call.ttft, 6),
            "prompt_tokens": call.usage.prompt_tokens if call.usage else None,
            "completion_tokens": call.usage.completion_tokens if call.usage else None,
        }
        for index, call in enumerate(recorder.results)
        if call is not None
    )
    stream_entry = profile.entry == "astream"
    return LoadReport(
        route=route,
        entry=profile.entry,
        level=profile.concurrency,
        calls=profile.calls,
        outcomes=dict(outcomes),
        duration_s=duration,
        throughput_rps=len(replies) / duration if duration > 0 else 0.0,
        latency_p50_s=_percentile(latencies, 50),
        latency_p95_s=_percentile(latencies, 95),
        latency_p99_s=_percentile(latencies, 99),
        ttft_p50_s=_percentile(ttfts, 50) if stream_entry else None,
        ttft_p95_s=_percentile(ttfts, 95) if stream_entry else None,
        ttft_simulated=stream_entry and not streams,
        peak_in_flight=recorder.peak,
        declared_floor=floor,
        events=len(heard),
        spent_usd=spent,
        owed_usd=owed,
        reserved_usd=reserved,
        invariant_breaches=_breaches(
            profile,
            outcomes,
            len(heard),
            Counter(heard) == expected,
            spent,
            owed,
            reserved,
        ),
        fingerprint=marks,
        records=records,
    )
