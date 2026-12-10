# Exercises durable submission, recovery deadlines, and delivery fencing in PostgreSQL.

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

from evalarena.database.models.job import Job
from evalarena.database.repositories.job_repository import JobRepository
from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.dispatch import dispatch_one, recover_expired_jobs
from evalarena.jobs.execution import run_job
from evalarena.jobs.job_service import JobIdempotencyConflict, JobService
from evalarena.jobs.tasks.training_tasks import train_classical_model

pytestmark = pytest.mark.postgresql


def test_idempotent_submission_and_prioritized_dispatch(postgres_transaction, monkeypatch):
    service = JobService()
    key = uuid4().hex
    request = {"model_name": "DecisionTree"}
    job = service.submit_job("classical_training", request, priority=2, idempotency_key=key, publish=False)
    repeated = service.submit_job("classical_training", request, priority=2, idempotency_key=key, publish=False)
    assert repeated.id == job.id
    with pytest.raises(JobIdempotencyConflict):
        service.submit_job("classical_training", {}, idempotency_key=key, publish=False)

    calls = []
    monkeypatch.setattr(celery_app, "send_task", lambda *args, **options: calls.append((args, options)))
    assert dispatch_one(service.TASK_REGISTRY, job.id)
    assert not dispatch_one(service.TASK_REGISTRY, job.id)
    assert calls == [(("evalarena.jobs.train_classical_model",), {
        "task_id": job.task_id, "priority": 2, "kwargs": {"job_id": str(job.id)},
    })]


def test_transient_failure_rotates_delivery_and_waits_for_backoff(postgres_transaction):
    service = JobService()
    job = service.submit_job("classical_training", {}, publish=False)

    def fail_before_persistence(*_args):
        raise OperationalError("connection unavailable", {}, OSError())

    assert run_job(job.id, job.job_type, job.task_id, fail_before_persistence)["status"] == "retrying"
    retry = service.get_job(job.id)
    assert retry.task_id != job.task_id
    assert retry.dispatch_after > retry.updated_at
    assert not dispatch_one(service.TASK_REGISTRY, job.id)
    assert run_job(job.id, job.job_type, job.task_id, fail_before_persistence)["status"] == "skipped"
    result = train_classical_model.run(str(job.id))
    assert result["status"] == "completed"
    final = service.get_job(job.id)
    assert final.attempt_count == 2 and final.experiment_id is not None


def test_stale_worker_recovers_without_claiming_side_effects(postgres_transaction):
    service = JobService()
    job = service.submit_job("classical_training", {}, publish=False)
    with postgres_transaction() as session:
        JobRepository(session).claim_job(job.id, task_id=job.task_id)
        session.get(Job, job.id).heartbeat_at = datetime.now(timezone.utc) - timedelta(hours=1)
    assert recover_expired_jobs() >= 1
    recovered = service.get_job(job.id)
    assert recovered.status == "retrying" and recovered.task_id != job.task_id
