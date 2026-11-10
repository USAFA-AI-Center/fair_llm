# <NOT_REVIEWED>
# fairlib/conformance/job_stores.py
"""The job store conformance suite.

Each check gets a fresh, empty store and holds it to what AbstractJobStore
states: it keeps every record as given, refuses an add of a held job_id and
a swap at any revision but the one held, and of swaps or adds begun at once
on one job exactly one writes. A step a row stands on that is another row's
duty, such as the add before a swap, reads not observed when it fails, naming
the step, so a broken member fails its own row alone.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, fields, replace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, cast

from fairlib.conformance._report import ConformanceFinding, not_observed
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Members,
    Suite,
    Unmet,
    Wrong,
    answered,
    blew_the_bound,
    body_check,
    bound,
    failure_text,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
)
from fairlib.conformance._with_partners import ANSWER, as_a_job, partners_row
from fairlib.core.errors import DuplicateJobError, FairlibError, JobConflict
from fairlib.core.interfaces.orchestration import AbstractJobStore
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.session_records import InputRequest, InputResponse
from fairlib.core.types import JobRecord, JobStatus

_DUTY_ADD = "AbstractJobStore.add"
_DUTY_GET = "AbstractJobStore.get"
_DUTY_LIST = "AbstractJobStore.list_jobs"
_DUTY_SWAP = "AbstractJobStore.swap"
_DUTY_CALLS = "AbstractJobStore"

_PAYLOAD: Dict[str, Any] = {"goal": "Answer the suite."}
_ROUND_TRIP: Dict[str, Any] = {
    "goal": "Carry this payload.",
    "count": 3,
    "ratio": 1.5,
    "flags": [True, False, None],
    "nested": {"list": ["a", 1], "empty": {}},
}
_UNKNOWN_ID = "suite-no-such-job"
# A lease that runs out long after any run of the suite, and one long gone.
_LATER = 4102444800.0
_LONG_AGO = 1.0

_ASK = InputRequest(prompt="May the suite go on?", request_id="suite-ask")
_ASK_TOO = InputRequest(
    prompt="Which way?", origin="authorizer", request_id="suite-ask-too"
)
_YES = InputResponse("suite-ask", allowed=True)

# How many calls a race begins before it awaits any.
_RACERS = 8

_FIELDS = tuple(field.name for field in fields(JobRecord))


@dataclass(frozen=True, kw_only=True)
class JobStoreCase(ConformanceCase[AbstractJobStore]):
    """A job store to check.

    make returns a fresh store that holds no record and takes no arguments.
    The suite writes records with job_ids that start with suite-.
    """


def _job(job_id: str, **changed: Any) -> JobRecord:
    """A pending record of the suite's payload, with the fields named changed."""
    return replace(JobRecord(job_id=job_id, payload=_PAYLOAD), **changed)


async def _setup(case: JobStoreCase, step: str, begin: Callable[[], object]) -> object:
    """A step the row stands on; when it raises, the row reads not observed."""
    try:
        return await answered(case, begin)
    except Exception as exc:
        if blew_the_bound(exc):
            raise
        raise Unmet(f"{step} raised {await failure_text(case, exc)}") from None


async def _added(
    case: JobStoreCase, store: AbstractJobStore, record: JobRecord
) -> None:
    await _setup(case, f"add of {record.job_id}", lambda: store.add(record))


async def _swapped(
    case: JobStoreCase, store: AbstractJobStore, record: JobRecord, revision: int
) -> None:
    await _setup(
        case,
        f"swap of {record.job_id} at revision {revision}",
        lambda: store.swap(record, revision=revision),
    )


async def _got(
    case: JobStoreCase, store: AbstractJobStore, job_id: str
) -> Optional[JobRecord]:
    answer = await _setup(case, f"get of {job_id}", lambda: store.get(job_id))
    if answer is not None and not exact_isinstance(answer, JobRecord):
        shown = await touch(case, lambda: type_name(answer))
        raise Unmet(f"get answered a {shown}, not a JobRecord or None")
    return cast(Optional[JobRecord], answer)


async def _records(case: JobStoreCase, answer: object) -> Optional[List[JobRecord]]:
    """list_jobs' answer as a list of records, or None when it is not one."""
    try:
        listed = await touch(case, lambda: list(cast(Any, answer)))
    except Exception as exc:
        if blew_the_bound(exc):
            raise
        return None
    if not all(exact_isinstance(item, JobRecord) for item in listed):
        return None
    return cast(List[JobRecord], listed)


async def _listed(
    case: JobStoreCase, store: AbstractJobStore, status: Optional[JobStatus]
) -> List[JobRecord]:
    """What list_jobs answers as a step the row stands on."""
    shown = "list_jobs" if status is None else f"list_jobs of {status.value}"
    answer = await _setup(case, shown, lambda: store.list_jobs(status=status))
    records = await _records(case, answer)
    if records is None:
        raise Unmet(f"{shown} did not answer a sequence of JobRecords")
    return records


def _ids(records: List[JobRecord]) -> List[str]:
    return sorted(record.job_id for record in records)


async def _differing(case: JobStoreCase, got: JobRecord, wanted: JobRecord) -> str:
    """The fields of got that differ from wanted, joined, or nothing."""

    def names() -> List[str]:
        return [name for name in _FIELDS if getattr(got, name) != getattr(wanted, name)]

    return ", ".join(await touch(case, names))


async def _reads_back(
    case: JobStoreCase, store: AbstractJobStore, wanted: JobRecord, after: str
) -> None:
    """Wrong unless get reads back the record a write wrote."""
    got = await _got(case, store, wanted.job_id)
    if got is None:
        raise Wrong(f"after {after}, get answered None for job {wanted.job_id}")
    differ = await _differing(case, got, wanted)
    if differ:
        raise Wrong(
            f"after {after}, get read back {differ} different from what was written"
        )


async def _written(
    case: JobStoreCase,
    store: AbstractJobStore,
    record: JobRecord,
    revision: int,
    who: str,
) -> None:
    """Wrong unless a swap that must write does, and get reads back what it wrote."""
    try:
        await answered(case, lambda: store.swap(record, revision=revision))
    except Exception as exc:
        if blew_the_bound(exc):
            raise
        raise Wrong(f"{who} raised {await failure_text(case, exc)}") from None
    await _reads_back(case, store, record, who)


async def _refused(
    case: JobStoreCase,
    who: str,
    begin: Callable[[], object],
    kind: type,
    names: Optional[Tuple[str, int]] = None,
) -> None:
    """Wrong unless the call raised kind.

    With names, the JobConflict raised must name that job and revision.
    """
    try:
        await answered(case, begin)
    except Exception as exc:
        if exact_isinstance(exc, kind):
            if names is None:
                return
            if exact_isinstance(exc, JobConflict):
                found = (exc.job_id, exc.revision)
                if found != names:
                    raise Wrong(
                        f"{who} raised JobConflict{found!r}, not JobConflict{names!r}"
                    ) from None
            return
        shown = await failure_text(case, exc)
        if blew_the_bound(exc):
            raise Wrong(f"{who} gave {shown}, which refuses nothing") from None
        if not exact_isinstance(exc, FairlibError):
            raise Wrong(f"{who} raised {shown}, not a FairlibError") from None
        raise Wrong(f"{who} raised {shown}, not a {kind.__name__}") from None
    raise Wrong(f"{who} was accepted; it raises {kind.__name__}")


async def _members(case: JobStoreCase, store: AbstractJobStore) -> Members:
    """Every member called once over a store holding one job."""
    held = _job("suite-held")
    await _added(case, store, held)
    return [
        ("add", lambda: store.add(_job("suite-added"))),
        ("get", lambda: store.get(held.job_id)),
        ("list_jobs", lambda: store.list_jobs()),
        ("list_jobs by status", lambda: store.list_jobs(status=JobStatus.PENDING)),
        ("swap", lambda: store.swap(replace(held, revision=1), revision=0)),
    ]


async def _gives_awaitables(case: JobStoreCase, store: AbstractJobStore) -> str:
    return await members_give_awaitables(case, await _members(case, store))


async def _cooperates(
    case: JobStoreCase, store: AbstractJobStore
) -> ConformanceFinding:
    try:
        members = await _members(case, store)
    except Unmet as unmet:
        return not_observed(
            "members_cooperate",
            f"a step the row stands on failed: {exact_str(unmet.args[0])}",
        )
    return await members_cooperate(case, "members_cooperate", members)


async def _add_then_get_round_trips(case: JobStoreCase, store: AbstractJobStore) -> str:
    """A record with every field set reads back equal."""
    full = _job(
        "suite-full",
        status=JobStatus.CLAIMED,
        attempt=2,
        worker_id="suite-worker",
        last_error="The suite's last error.",
        lineage=("suite-parent",),
        lease_token="suite-token",
        restart_reason="The suite restarted it.",
        restart_backoff_seconds=1.5,
        result="The suite's answer.",
        requests=(_ASK, _ASK_TOO),
        responses=(_YES,),
        resumed=True,
        lease_expires_at=_LATER,
    )
    await _added(case, store, full)
    await _reads_back(case, store, full, "add")
    return "a record with every field set read back equal"


async def _payload_round_trips(case: JobStoreCase, store: AbstractJobStore) -> str:
    """A JSON payload of every kind reads back equal, after add and after swap."""
    first = _job("suite-payload", payload=_ROUND_TRIP)
    await _added(case, store, first)
    await _payload_read_back(case, store, first.job_id, "add")
    await _swapped(case, store, replace(first, revision=1), 0)
    await _payload_read_back(case, store, first.job_id, "swap")
    return "a payload of every JSON kind read back equal after add and after swap"


async def _payload_read_back(
    case: JobStoreCase, store: AbstractJobStore, job_id: str, after: str
) -> None:
    got = await _got(case, store, job_id)
    if got is None:
        raise Wrong(f"after {after}, get answered None for job {job_id}")
    if not await touch(case, lambda: got.payload == _ROUND_TRIP):
        raise Wrong(
            f"after {after}, the payload read back differs from the one written"
        )


async def _add_refuses_a_held_id(case: JobStoreCase, store: AbstractJobStore) -> str:
    """A second add of a held job_id, pending or failed, raises and writes nothing."""
    held = _job("suite-held")
    await _added(case, store, held)
    twin = _job(held.job_id, payload={"goal": "Replace the held job."})
    await _refused(
        case, "add of a held job_id", lambda: store.add(twin), DuplicateJobError
    )
    await _reads_back(case, store, held, "a refused add")
    finished = replace(held, status=JobStatus.FAILED, last_error="x", revision=1)
    await _swapped(case, store, finished, 0)
    await _refused(
        case,
        "add of a job_id held as failed",
        lambda: store.add(twin),
        DuplicateJobError,
    )
    await _reads_back(case, store, finished, "a refused add")
    return "an add of a held job_id, pending or failed, raised DuplicateJobError and wrote nothing"


async def _unknown_is_none(
    case: JobStoreCase, store: AbstractJobStore, when: str
) -> None:
    answer = await answered(case, lambda: store.get(_UNKNOWN_ID))
    if answer is not None:
        shown = await touch(case, lambda: type_name(answer))
        raise Wrong(f"get of a job never added, {when}, answered a {shown}, not None")


async def _get_unknown_is_none(case: JobStoreCase, store: AbstractJobStore) -> str:
    await _unknown_is_none(case, store, "on an empty store")
    await _added(case, store, _job("suite-held"))
    await _unknown_is_none(case, store, "with another job held")
    return "get of a job never added answered None, on an empty store and beside another job"


async def _list_by_status(case: JobStoreCase, store: AbstractJobStore) -> str:
    """One record added in each status; the listing by status holds that one alone."""
    added = {
        status: _job(f"suite-{status.value}", status=status) for status in JobStatus
    }
    for record in added.values():
        await _added(case, store, record)
    wanted_all = sorted(record.job_id for record in added.values())
    for status in (None, *JobStatus):
        shown = "list_jobs" if status is None else f"list_jobs of {status.value}"
        records = await _records(
            case, await answered(case, lambda: store.list_jobs(status=status))
        )
        if records is None:
            raise Wrong(f"{shown} did not answer a sequence of JobRecords")
        wanted = wanted_all if status is None else [added[status].job_id]
        ids = _ids(records)
        if ids != wanted:
            raise Wrong(f"{shown} answered the jobs {ids}, not {wanted}")
    return "list_jobs of each status held that status's job alone, and list_jobs held them all"


async def _swap_writes_at_the_named_revision(
    case: JobStoreCase, store: AbstractJobStore
) -> str:
    """A swap fences on the revision the held record carries, whatever it is."""
    held = _job("suite-swapped")
    await _added(case, store, held)
    writes = (
        (
            0,
            replace(
                held, status=JobStatus.CLAIMED, revision=5, lease_expires_at=_LATER
            ),
        ),
        (5, replace(held, status=JobStatus.SUCCEEDED, result="Done.", revision=6)),
    )
    for revision, record in writes:
        who = f"swap at revision {revision} (the revision held)"
        await _written(case, store, record, revision, who)
    return "swaps at revisions 0 and 5 each wrote the record given"


async def _swap_at_a_stale_revision_refused(
    case: JobStoreCase, store: AbstractJobStore
) -> str:
    held = _job("suite-stale")
    await _added(case, store, held)
    current = replace(held, status=JobStatus.CLAIMED, revision=1)
    await _swapped(case, store, current, 0)
    late = replace(held, status=JobStatus.FAILED, last_error="Too late.", revision=1)
    await _refused(
        case,
        "swap at the stale revision 0",
        lambda: store.swap(late, revision=0),
        JobConflict,
        (held.job_id, 0),
    )
    await _reads_back(case, store, current, "a refused swap")
    return "a swap at a stale revision raised JobConflict and wrote nothing"


async def _swap_of_an_unknown_job_refused(
    case: JobStoreCase, store: AbstractJobStore
) -> str:
    await _added(case, store, _job("suite-held"))
    await _refused(
        case,
        "swap of a job never added",
        lambda: store.swap(_job(_UNKNOWN_ID, revision=1), revision=0),
        JobConflict,
        (_UNKNOWN_ID, 0),
    )
    ids = _ids(await _listed(case, store, None))
    if ids != ["suite-held"]:
        raise Wrong(f"after a refused swap of a job never added, list_jobs holds {ids}")
    return "a swap of a job never added raised JobConflict and added nothing"


async def _race(
    case: JobStoreCase, begins: List[Callable[[], object]], member: str
) -> List[object]:
    """Begin every call before any is awaited, then what each answered or raised."""
    calls: List[Awaitable[object]] = []
    for begin in begins:
        started = await started_call(case, begin)
        if started is None:
            raise Unmet(f"{member} gave nothing to await")
        calls.append(bound(case, started))
    # Every call ends before the first is judged, so none outlives the row.
    return list(await asyncio.gather(*calls, return_exceptions=True))


async def _race_winner(
    case: JobStoreCase, answers: List[object], what: str, kind: type
) -> int:
    """Which call of a race wrote; Wrong unless one wrote and the rest raised kind."""
    winners = [index for index, answer in enumerate(answers) if answer is None]
    for answer in answers:
        if answer is None or exact_isinstance(answer, kind):
            continue
        if exact_isinstance(answer, BaseException):
            shown = await failure_text(case, cast(BaseException, answer))
            raise Wrong(f"{what} raised {shown}, not a {kind.__name__}")
        shown = await touch(case, lambda: type_name(answer))
        raise Wrong(f"{what} answered a {shown}, not None")
    if len(winners) != 1:
        raise Wrong(
            f"{_RACERS} {what} begun at once wrote {len(winners)} times; exactly "
            f"one writes and the rest raise {kind.__name__}"
        )
    return winners[0]


async def _swap_is_atomic(case: JobStoreCase, store: AbstractJobStore) -> str:
    """Swaps begun at once at one revision: one writes, the rest raise JobConflict."""
    held = _job("suite-raced")
    await _added(case, store, held)
    records = [
        replace(
            held, status=JobStatus.CLAIMED, worker_id=f"suite-racer-{n}", revision=1
        )
        for n in range(_RACERS)
    ]
    answers = await _race(
        case,
        [lambda record=record: store.swap(record, revision=0) for record in records],
        "swap",
    )
    won = await _race_winner(case, answers, "swaps at revision 0", JobConflict)
    await _reads_back(case, store, records[won], "the race")
    return "of swaps begun at once at one revision, one wrote and the rest raised JobConflict"


async def _add_is_atomic(case: JobStoreCase, store: AbstractJobStore) -> str:
    """Adds begun at once of one job_id: one writes, the rest raise DuplicateJobError."""
    records = [
        _job("suite-raced", payload={"goal": f"Racer {n}."}) for n in range(_RACERS)
    ]
    answers = await _race(
        case, [lambda record=record: store.add(record) for record in records], "add"
    )
    won = await _race_winner(case, answers, "adds of one job_id", DuplicateJobError)
    await _reads_back(case, store, records[won], "the race")
    return "of adds begun at once of one job_id, one wrote and the rest raised DuplicateJobError"


async def _readers_see_the_last_write(
    case: JobStoreCase, store: AbstractJobStore
) -> str:
    """get and list_jobs, by status and whole, read each swap as soon as it lands."""
    record = _job("suite-read")
    await _added(case, store, record)
    for status, changed in (
        (JobStatus.CLAIMED, {"worker_id": "suite-worker", "lease_expires_at": _LATER}),
        (JobStatus.SUCCEEDED, {"worker_id": None, "result": "Done."}),
    ):
        revision = record.revision
        record = replace(record, status=status, revision=revision + 1, **changed)
        await _swapped(case, store, record, revision)
        after = f"a swap to {status.value}"
        await _reads_back(case, store, record, after)
        for listed_status in (None, JobStatus.PENDING, status):
            records = await _listed(case, store, listed_status)
            shown = (
                "list_jobs"
                if listed_status is None
                else (f"list_jobs of {listed_status.value}")
            )
            wanted = [] if listed_status is JobStatus.PENDING else [record.job_id]
            ids = _ids(records)
            if ids != wanted:
                raise Wrong(
                    f"after {after}, {shown} answered the jobs {ids}, not {wanted}"
                )
            for item in records:
                differ = await _differing(case, item, record)
                if differ:
                    raise Wrong(
                        f"after {after}, {shown} read back {differ} differently"
                    )
    return "get and list_jobs read each swap as soon as it landed"


async def _store_judges_nothing(case: JobStoreCase, store: AbstractJobStore) -> str:
    """Any status, attempt or lease, an expired lease and a finished job included, is held as given."""
    record = _job("suite-judged")
    await _added(case, store, record)
    for changed in (
        {
            "status": JobStatus.CLAIMED,
            "attempt": 99,
            "worker_id": "suite-worker",
            "lease_token": "suite-token",
            "lease_expires_at": _LONG_AGO,
        },
        {"status": JobStatus.FAILED, "last_error": "Gave up.", "lease_token": None},
        {"status": JobStatus.PENDING, "attempt": 0, "last_error": None},
        {"status": JobStatus.WAITING, "requests": (_ASK,), "lease_expires_at": None},
        {"status": JobStatus.CLAIMED, "worker_id": None, "requests": ()},
    ):
        revision = record.revision
        record = replace(record, revision=revision + 1, **changed)
        after = f"a swap to {record.status.value} at revision {revision}"
        await _written(case, store, record, revision, after)
    return "five swaps of any status, attempt or lease were each held as given"


async def _runs_with_partners(case: JobStoreCase, store: AbstractJobStore) -> str:
    """A job a JobRunner runs on a queue over the store, which then holds it succeeded with the answer."""
    record = await as_a_job(case, store=store)
    held = None if record is None else await bound(case, store.get(record.job_id))
    if held is not None and held.result == ANSWER:
        return f"the store held the job run on a queue over it as {held.status.value}, with the answer"
    shown = "no record" if held is None else f"{held.status.value}: {held.last_error}"
    raise Wrong(f"a job run on a queue over the store is held as {shown}")


SUITE: Suite[JobStoreCase, AbstractJobStore] = Suite(
    interface="AbstractJobStore",
    checks=(
        body_check(
            "gives_awaitables",
            _DUTY_CALLS,
            _gives_awaitables,
        ),
        Check(name="members_cooperate", duty=_DUTY_CALLS, run=_cooperates),
        body_check(
            "add_then_get_round_trips",
            _DUTY_ADD,
            _add_then_get_round_trips,
        ),
        body_check(
            "payload_round_trips",
            _DUTY_ADD,
            _payload_round_trips,
        ),
        body_check(
            "add_refuses_a_held_id",
            _DUTY_ADD,
            _add_refuses_a_held_id,
        ),
        body_check(
            "get_unknown_is_none",
            _DUTY_GET,
            _get_unknown_is_none,
        ),
        body_check(
            "list_by_status",
            _DUTY_LIST,
            _list_by_status,
        ),
        body_check(
            "swap_writes_at_the_named_revision",
            _DUTY_SWAP,
            _swap_writes_at_the_named_revision,
        ),
        body_check(
            "swap_at_a_stale_revision_refused",
            _DUTY_SWAP,
            _swap_at_a_stale_revision_refused,
        ),
        body_check(
            "swap_of_an_unknown_job_refused",
            _DUTY_SWAP,
            _swap_of_an_unknown_job_refused,
        ),
        body_check(
            "swap_is_atomic",
            _DUTY_SWAP,
            _swap_is_atomic,
        ),
        body_check(
            "add_is_atomic",
            _DUTY_ADD,
            _add_is_atomic,
        ),
        body_check(
            "readers_see_the_last_write",
            _DUTY_CALLS,
            _readers_see_the_last_write,
        ),
        body_check(
            "store_judges_nothing",
            _DUTY_SWAP,
            _store_judges_nothing,
        ),
        partners_row(_DUTY_CALLS, _runs_with_partners),
    ),
    subject_type=AbstractJobStore,
)


__all__ = ["JobStoreCase"]
