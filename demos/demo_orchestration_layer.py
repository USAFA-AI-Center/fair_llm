"""Demo: orchestration primitives (queue claim, ledger cross, restart budget).

Not a crash-resume runner: shows atomic claim, a ledger that signals the
first crossed limit, and backoff bookkeeping. Local files only; no model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fairlib.core.errors import RestartBudgetExceeded
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ResourceLimitCrossedEvent
from fairlib.core.interfaces.orchestration import RunLimits
from fairlib.modules.orchestration import (
    CrashRestartSupervisor,
    FileWorkQueue,
    RunResourceLedger,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        queue = FileWorkQueue(root / "queue")
        queue.enqueue({"goal": "nightly-eval"}, job_id="job-1")
        claimed = queue.claim(worker_id="worker-a")
        if claimed is None:
            raise SystemExit("expected first claim to succeed")
        if not claimed.lease_token:
            raise SystemExit("expected claim to carry a lease_token")
        queue.confirm_claim(
            claimed.job_id,
            worker_id=claimed.worker_id or "worker-a",
            lease_token=claimed.lease_token,
        )
        print(
            f"claimed job={claimed.job_id} attempt={claimed.attempt} "
            f"(lease confirmed)"
        )
        if queue.claim(worker_id="worker-b") is not None:
            raise SystemExit("expected second claim empty (atomic)")
        print("second claim empty (atomic)")

        bus = AgentEventBus()
        crossed = []
        bus.subscribe(ResourceLimitCrossedEvent, crossed.append)
        ledger = RunResourceLedger(
            "run-demo",
            RunLimits(usd_ceiling=1.0, external_call_ceiling=2, max_restarts=2),
            events=bus,
        )
        ledger.record_usd(0.4)
        ledger.record_usd(0.7)
        print(
            f"ledger crossed={ledger.crossed()} usd_spent={ledger.usd_spent} "
            f"ResourceLimitCrossedEvent count={len(crossed)}"
        )

        supervisor = CrashRestartSupervisor(
            RunLimits(max_restarts=2, base_backoff_seconds=0.5, max_backoff_seconds=8.0)
        )
        first = supervisor.record_crash(reason="worker died")
        print(f"restart 1: attempt={first.attempt} backoff={first.backoff_seconds}s")
        second = supervisor.record_crash(reason="worker died again")
        print(f"restart 2: attempt={second.attempt} backoff={second.backoff_seconds}s")
        try:
            supervisor.record_crash(reason="loop")
        except RestartBudgetExceeded as exc:
            print(f"crash loop bounded: max_restarts={exc.max_restarts}")

        queue.complete(
            claimed.job_id,
            succeeded=False,
            error="budget",
            worker_id=claimed.worker_id or "worker-a",
            lease_token=claimed.lease_token,
        )
        print(f"job final status={queue.get(claimed.job_id).status.value}")
        print("demo_orchestration_layer: ok (primitives only; not crash-resume)")


if __name__ == "__main__":
    main()
