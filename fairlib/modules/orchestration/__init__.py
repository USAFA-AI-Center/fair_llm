# <NOT_REVIEWED>
# fairlib/modules/orchestration/__init__.py
"""Orchestration: FileJobStore and JobRunner.

FileJobStore keeps a WorkQueue's job records as files on one host; a
networked AbstractJobStore takes its place for distributed use. JobRunner
claims a job from a WorkQueue, opens the job's SessionLog over an
AbstractSessionStore and charges spend through one CostBudget.
"""

from fairlib.modules.orchestration.file_job_store import FileJobStore
from fairlib.modules.orchestration.job_runner import JobRunner

__all__ = [
    "FileJobStore",
    "JobRunner",
]
