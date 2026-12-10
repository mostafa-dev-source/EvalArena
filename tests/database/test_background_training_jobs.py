# Verifies persistent neural jobs against an isolated PostgreSQL database.

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from evalarena.api.services.neural_training_service import NeuralTrainingService
from evalarena.database.repositories.experiment_repository import ExperimentRepository
from evalarena.database.repositories.job_repository import InactiveJobAttemptError, JobRepository
from evalarena.database.services.experiment_service import ExperimentPersistenceService
from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.job_service import JobService, JobSubmissionError
from evalarena.jobs.job_status import JobStatus
from evalarena.jobs.progress import JobCancellationError, TrainingProgressReporter
from evalarena.jobs.tasks.health_tasks import check_worker_health
from evalarena.jobs.tasks.training_tasks import train_neural_model


pytestmark = pytest.mark.postgresql


@pytest.fixture
def submitted_jobs(postgres_transaction, monkeypatch):
    publish = Mock()
    monkeypatch.setattr(celery_app, "send_task", publish)
    return JobService(), publish


def assert_completed_training(job, experiment):
    assert job.status == JobStatus.COMPLETED
    assert job.progress == 100
    assert job.attempt_count == 1
    assert job.error_message is None
    assert job.created_at <= job.queued_at <= job.started_at <= job.heartbeat_at <= job.finished_at
    assert job.updated_at == job.finished_at
    assert job.experiment_id == UUID(job.result["experiment_id"]) == experiment.id
    assert experiment.status == "completed"
    assert job.started_at <= experiment.started_at <= experiment.finished_at <= job.finished_at
    assert len(experiment.training_runs) == 1
    run = experiment.training_runs[0]
    assert run.epochs_trained == job.result["epochs_trained"]
    assert run.training_seconds == job.result["training_time"] > 0
    assert run.history == {
        "training_loss": job.result["train_loss"],
        "validation_loss": job.result["val_loss"],
    }
    metrics = {(metric.name, metric.split): metric.value for metric in experiment.metrics}
    assert metrics == pytest.approx({
        ("accuracy", "train"): job.result["training_accuracy"],
        ("accuracy", "validation"): job.result["validation_accuracy"],
        ("accuracy", "test"): job.result["testing_accuracy"],
        ("loss", "validation"): job.result["best_val_loss"],
        ("overfitting_gap", "train_test"): job.result["overfitting_gap"],
    })


def test_submission_is_committed_before_publish_and_dispatch_failure_is_recoverable(submitted_jobs):
    service, publish = submitted_jobs

    def unavailable(name, *, kwargs, task_id):
        assert name == JobService.TASK_REGISTRY["neural_training"]
        stored = service.get_job(UUID(kwargs["job_id"]))
        assert stored.status == JobStatus.QUEUED
        assert stored.task_id == task_id
        raise OSError("private Redis connection information")

    publish.side_effect = unavailable
    with pytest.raises(JobSubmissionError, match="^Task delivery could not be confirmed: [a-f0-9-]+$"):
        service.submit_job("neural_training", {"epochs": 3})
    publish.assert_called_once()
    retained_job = service.get_job(UUID(publish.call_args.kwargs["kwargs"]["job_id"]))
    assert retained_job.status == JobStatus.QUEUED
    assert retained_job.configuration == {"epochs": 3}


def test_real_training_persists_progress_and_results(submitted_jobs, postgres_transaction, monkeypatch):
    service, publish = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": 3})
    publish.assert_called_once_with(
        JobService.TASK_REGISTRY["neural_training"], kwargs={"job_id": str(job.id)}, task_id=job.task_id,
    )
    reports = []
    report = TrainingProgressReporter.report

    def observe(reporter, completed, total):
        report(reporter, completed, total)
        current = service.get_job(job.id)
        assert current.status == JobStatus.RUNNING
        assert current.result is None
        assert current.experiment_id is not None
        reports.append((completed, total, current.progress, current.heartbeat_at))

    monkeypatch.setattr(TrainingProgressReporter, "report", observe)
    outcome = train_neural_model.run(str(job.id))
    completed = service.get_job(job.id)
    assert outcome == {
        "job_id": str(job.id), "status": "completed", "experiment_id": completed.experiment_id.hex,
    }
    assert [report[:3] for report in reports] == [(1, 3, 33), (2, 3, 66), (3, 3, 99)]
    assert completed.started_at <= reports[0][3] < reports[1][3] < reports[2][3]
    with postgres_transaction() as session:
        experiment = ExperimentRepository(session).get_details(completed.experiment_id)
        assert_completed_training(completed, experiment)

    assert train_neural_model.run(str(job.id))["status"] == "skipped"
    late = service.cancel_job(job.id)
    assert late.status == JobStatus.COMPLETED
    assert late.cancellation_requested is False
    assert late.experiment_id == completed.experiment_id
    assert late.finished_at == completed.finished_at
    assert late.result == completed.result


def test_cancellation_before_claim_leaves_no_experiment(submitted_jobs):
    service, _ = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": 3})
    cancelled = service.cancel_job(job.id)
    assert cancelled.status == JobStatus.CANCELLED
    assert cancelled.started_at is None and cancelled.finished_at is not None
    assert train_neural_model.run(str(job.id))["status"] == "skipped"
    current = service.get_job(job.id)
    assert current.attempt_count == current.progress == 0
    assert current.experiment_id is current.error_message is None


def test_cancellation_after_claim_before_experiment(submitted_jobs, monkeypatch):
    service, _ = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": 3})
    check_cancellation = TrainingProgressReporter.check_cancellation

    def request_then_check(reporter):
        assert service.cancel_job(job.id).status == JobStatus.RUNNING
        check_cancellation(reporter)

    monkeypatch.setattr(TrainingProgressReporter, "check_cancellation", request_then_check)
    assert train_neural_model.run(str(job.id))["status"] == "cancelled"
    current = service.get_job(job.id)
    assert current.status == JobStatus.CANCELLED
    assert current.attempt_count == 1 and current.progress == 0
    assert current.experiment_id is current.error_message is None


@pytest.mark.parametrize("cancel_after_evaluation,expected_progress", [(False, 33), (True, 99)])
def test_cancellation_wins_before_completion(
    submitted_jobs, postgres_transaction, monkeypatch, cancel_after_evaluation, expected_progress,
):
    service, _ = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": 3})

    if cancel_after_evaluation:
        train = NeuralTrainingService._train

        def request_after_training(*args, **kwargs):
            response = train(*args, **kwargs)
            assert service.cancel_job(job.id).progress == expected_progress
            return response

        monkeypatch.setattr(NeuralTrainingService, "_train", request_after_training)
    else:
        report = TrainingProgressReporter.report

        def cancel_at_epoch_boundary(reporter, completed, total):
            assert completed == 1
            assert service.cancel_job(job.id).status == JobStatus.RUNNING
            with pytest.raises(JobCancellationError) as cancellation:
                report(reporter, completed, total)
            raise cancellation.value

        monkeypatch.setattr(TrainingProgressReporter, "report", cancel_at_epoch_boundary)

    assert train_neural_model.run(str(job.id))["status"] == "cancelled"
    current = service.get_job(job.id)
    assert current.status == JobStatus.CANCELLED
    assert current.progress == expected_progress
    assert current.result is current.error_message is None
    assert current.heartbeat_at <= current.finished_at
    with postgres_transaction() as session:
        experiment = ExperimentRepository(session).get_details(current.experiment_id)
        assert experiment.status == "cancelled"
        assert experiment.finished_at >= experiment.started_at
        assert experiment.metrics == experiment.training_runs == []


def test_commit_wins_cancellation_racing_with_completion(
    submitted_jobs, postgres_transaction, monkeypatch,
):
    service, _ = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": 2})
    wrote_measurements = Event()
    allow_commit = Event()
    cancelling = Event()
    complete = ExperimentPersistenceService.complete

    def pause_before_commit(*args):
        complete(*args)
        wrote_measurements.set()
        assert allow_commit.wait(timeout=15)

    def cancel():
        cancelling.set()
        return service.cancel_job(job.id)

    monkeypatch.setattr(ExperimentPersistenceService, "complete", pause_before_commit)
    with ThreadPoolExecutor(max_workers=2) as pool:
        training = pool.submit(train_neural_model.run, str(job.id))
        try:
            assert wrote_measurements.wait(timeout=30)
            current = service.get_job(job.id)
            assert current.status == JobStatus.RUNNING and current.progress == 99
            with postgres_transaction() as session:
                experiment = ExperimentRepository(session).get_details(current.experiment_id)
                assert experiment.status == "running" and experiment.metrics == []
            cancellation = pool.submit(cancel)
            assert cancelling.wait(timeout=5)
        finally:
            allow_commit.set()
        assert training.result(timeout=10)["status"] == "completed"
        completed = cancellation.result(timeout=10)
        assert completed.status == JobStatus.COMPLETED
        assert completed.cancellation_requested is False


def test_invalid_persistent_configuration_fails_safely(submitted_jobs, caplog):
    service, _ = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": "private invalid value"})
    with pytest.raises(RuntimeError, match="^Background neural training failed$"):
        train_neural_model.run(str(job.id))
    current = service.get_job(job.id)
    assert current.status == JobStatus.FAILED
    assert current.progress == 0
    assert current.experiment_id is current.result is None
    assert current.error_message == "Background execution failed"
    assert "private invalid value" not in caplog.text


@pytest.mark.parametrize("fail_in_completion", [False, True])
def test_training_and_completion_failures_preserve_consistent_records(
    submitted_jobs, postgres_transaction, monkeypatch, caplog, fail_in_completion,
):
    service, _ = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": 2})

    def fail(*_args, **_kwargs):
        raise RuntimeError("private internal error")

    if fail_in_completion:
        complete = ExperimentPersistenceService.complete

        def fail_after_writing_measurements(*args):
            complete(*args)
            fail()

        monkeypatch.setattr(ExperimentPersistenceService, "complete", fail_after_writing_measurements)
    else:
        monkeypatch.setattr(NeuralTrainingService, "create_model", fail)

    with pytest.raises(RuntimeError, match="^Background neural training failed$"):
        train_neural_model.run(str(job.id))
    assert "private internal error" not in caplog.text
    current = service.get_job(job.id)
    assert current.status == JobStatus.FAILED
    assert current.progress == (99 if fail_in_completion else 0)
    assert current.result is None
    with postgres_transaction() as session:
        experiment = ExperimentRepository(session).get_details(current.experiment_id)
        assert experiment.status == "failed"
        assert experiment.metrics == experiment.training_runs == []


def test_concurrent_claims_and_attempt_fencing(submitted_jobs, postgres_transaction):
    service, _ = submitted_jobs
    job = service.submit_job("neural_training", {"epochs": 3})
    contenders = Barrier(2)

    def claim():
        with postgres_transaction() as session:
            contenders.wait(timeout=5)
            return JobRepository(session).claim_job(job.id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(lambda _: claim(), range(2)))
    assert sorted(claim.attempt_count for claim in claims if claim is not None) == [1]
    assert train_neural_model.run(str(job.id))["status"] == "skipped"

    with postgres_transaction() as session:
        repository = JobRepository(session)
        repository.schedule_retry(job.id, 1)
        assert repository.claim_job(job.id).attempt_count == 2

    reporter = TrainingProgressReporter(job.id, 2)
    reporter.report(4, 300)
    with pytest.raises(ValueError, match="Completed epochs cannot decrease"):
        reporter.report(3, 300)  # Both would round to 1%.
    with pytest.raises(ValueError, match="Total epochs cannot change"):
        reporter.report(4, 200)

    with postgres_transaction() as session:
        repository = JobRepository(session)
        with pytest.raises(ValueError, match="Progress cannot decrease"):
            repository.update_progress(job.id, 0, 2)
        with pytest.raises(ValueError, match="Invalid progress"):
            repository.update_progress(job.id, 100, 2)
        for invalid_attempt in (0, 1, True, 3):
            with pytest.raises(InactiveJobAttemptError):
                repository.complete_job(job.id, {}, invalid_attempt)
        with pytest.raises(InactiveJobAttemptError):
            repository.fail_job(job.id, 1)
        with pytest.raises(InactiveJobAttemptError):
            repository.acknowledge_cancellation(job.id, 1)
    with pytest.raises(InactiveJobAttemptError):
        TrainingProgressReporter(job.id, 1).report(1, 3)

    service.cancel_job(job.id)
    with pytest.raises(JobCancellationError):
        reporter.report(4, 300)  # An unchanged percentage still checks for cancellation.
    with postgres_transaction() as session:
        repository = JobRepository(session)
        repository.acknowledge_cancellation(job.id, 2)
        with pytest.raises(InactiveJobAttemptError):
            repository.complete_job(job.id, {}, 2)
        with pytest.raises(InactiveJobAttemptError):
            repository.fail_job(job.id, 2)
    assert service.get_job(job.id).status == JobStatus.CANCELLED


def test_tasks_cannot_claim_another_job_type_or_missing_job(submitted_jobs):
    service, _ = submitted_jobs
    health_job = service.submit_job("worker_health", {})
    training_job = service.submit_job("neural_training", {})
    assert train_neural_model.run(str(health_job.id))["status"] == "skipped"
    assert check_worker_health.run(str(training_job.id))["status"] == "skipped"
    assert train_neural_model.run(str(uuid4()))["status"] == "skipped"
    assert service.get_job(health_job.id).status == JobStatus.QUEUED
    assert service.get_job(training_job.id).status == JobStatus.QUEUED


@pytest.mark.celery_redis
@pytest.mark.skipif(os.getenv("EVALARENA_CELERY_TESTS") != "1", reason="Opt in with a live Celery worker and Redis")
def test_live_worker_health_and_neural_training(postgres_transaction):
    assert celery_app.control.ping(timeout=5), "No Celery worker responded"
    assert check_worker_health.delay().get(timeout=30)["status"] == "healthy"

    service = JobService()
    health = service.submit_job("worker_health", {})
    assert celery_app.AsyncResult(health.task_id).get(timeout=30)["status"] == "completed"
    health = service.get_job(health.id)
    assert health.status == JobStatus.COMPLETED and health.progress == 100
    assert health.result["status"] == "healthy"

    job = service.submit_job("neural_training", {"epochs": 4})
    outcome = celery_app.AsyncResult(job.task_id).get(timeout=90)
    assert outcome["status"] == "completed"
    completed = service.get_job(job.id)
    assert completed.experiment_id == UUID(outcome["experiment_id"])
    assert completed.result["epochs_trained"] == 4
    with postgres_transaction() as session:
        experiment = ExperimentRepository(session).get_details(completed.experiment_id)
        assert_completed_training(completed, experiment)
    assert train_neural_model.delay(str(job.id)).get(timeout=30)["status"] == "skipped"
