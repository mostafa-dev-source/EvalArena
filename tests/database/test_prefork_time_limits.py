# Verifies soft and hard time limits with a real Linux Celery worker.

import os
import signal
import sys
from pathlib import Path
from time import monotonic, sleep

import pytest
from celery.exceptions import TimeLimitExceeded
from sqlalchemy import text

from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.config import get_job_settings
from evalarena.jobs.dispatch import dispatch_one, recover_expired_jobs
from evalarena.jobs.job_service import JobService
from evalarena.jobs.job_status import JobStatus

pytestmark = [
    pytest.mark.postgresql,
    pytest.mark.celery_redis,
    pytest.mark.skipif(
        sys.platform != "linux" or os.getenv("EVALARENA_PREFORK_TESTS") != "1",
        reason="Requires an isolated PostgreSQL/Redis stack and a Linux prefork worker",
    ),
]


@pytest.fixture
def prefork_jobs(postgres_transaction):
    stats = celery_app.control.inspect(timeout=2).stats()
    assert stats and len(stats) == 1
    worker = next(iter(stats.values()))
    assert worker["pool"]["implementation"] == "celery.concurrency.prefork:TaskPool"
    assert len(worker["pool"]["processes"]) == 1, "Use one dedicated prefork child for the timeout tests"
    child_pid = worker["pool"]["processes"][0]
    status = Path(f"/proc/{child_pid}/status").read_text()
    assert f"PPid:\t{worker['pid']}\n" in status
    assert b"celery" in Path(f"/proc/{child_pid}/cmdline").read_bytes()
    return JobService(), child_pid


def publish_training(job, **limits):
    return celery_app.send_task(
        JobService.TASK_REGISTRY["neural_training"],
        kwargs={"job_id": str(job.id)},
        task_id=job.task_id,
        **limits,
    )


def test_soft_limit_marks_real_training_attempt_failed(prefork_jobs, postgres_transaction):
    service, _ = prefork_jobs
    job = service.submit_job("neural_training", {"epochs": 2}, publish=False)
    # Hold catalog registration at a repeatable point without changing the trainer.
    with postgres_transaction() as lock:
        lock.execute(text("LOCK TABLE models IN ACCESS EXCLUSIVE MODE"))
        delivery = publish_training(job, soft_time_limit=2, time_limit=20)
        with pytest.raises(RuntimeError, match="Background neural training failed"):
            delivery.get(timeout=25)

    current = service.get_job(job.id)
    assert current.status == JobStatus.FAILED
    assert current.attempt_count == 1
    assert current.experiment_id is None and current.progress < 100


def test_hard_limit_replaces_worker_and_recovers_uncommitted_attempt(prefork_jobs, postgres_transaction):
    service, child_pid = prefork_jobs
    job = service.submit_job("neural_training", {"epochs": 2}, max_retries=1, publish=False)
    with postgres_transaction() as lock:
        lock.execute(text("LOCK TABLE models IN ACCESS EXCLUSIVE MODE"))
        delivery = publish_training(job, soft_time_limit=5, time_limit=8)
        deadline = monotonic() + 5
        while service.get_job(job.id).status != JobStatus.RUNNING:
            assert monotonic() < deadline
            sleep(0.05)
        # Simulate a child stuck in native code that cannot handle a soft signal.
        os.kill(child_pid, signal.SIGSTOP)
        hard_limit_observed = False
        try:
            with pytest.raises(TimeLimitExceeded):
                delivery.get(timeout=20)
            hard_limit_observed = True
        finally:
            if not hard_limit_observed:
                try:
                    os.kill(child_pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
        deadline = monotonic() + get_job_settings().stale_after_seconds + 15
        while monotonic() < deadline:
            recover_expired_jobs()
            if service.get_job(job.id).status == JobStatus.RETRYING:
                break
            sleep(0.25)

    retry = service.get_job(job.id)
    assert retry.status == JobStatus.RETRYING
    assert retry.attempt_count == 1 and retry.experiment_id is None
    assert retry.task_id != job.task_id
    deadline = monotonic() + 10
    while not dispatch_one(service.TASK_REGISTRY, job.id):
        assert monotonic() < deadline
        sleep(0.25)

    assert celery_app.AsyncResult(retry.task_id).get(timeout=90)["status"] == JobStatus.COMPLETED
    completed = service.get_job(job.id)
    assert completed.attempt_count == 2
    assert completed.progress == 100 and completed.experiment_id is not None
