# Verifies PostgreSQL constraints, concurrency, measured persistence, and API responses.

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from os import utime
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError, OperationalError

from evalarena.api.dependencies import get_db
from evalarena.api.main import app
from evalarena.api.schemas.rag import RAGEvaluationRequest
from evalarena.api.services.rag_evaluation_service import RAGEvaluationService
from evalarena.database.migration.experiment_migrator import ExperimentMigrator, HistoricalConflict
from evalarena.database.models import Benchmark, Experiment, ToolExecution
from evalarena.database.repositories import AgentRunRepository, ExperimentRepository, ToolExecutionRepository
from evalarena.database.services.experiment_service import (
    ExperimentMeasurements, ExperimentPersistenceService, ExperimentSpecification, MetricMeasurement,
    TrainingMeasurement,
)

pytestmark = pytest.mark.postgresql


def specification(protocol: str = "test-protocol", *, dataset: str | None = None) -> ExperimentSpecification:
    dataset = dataset or f"Fixture-{uuid4().hex}"
    return ExperimentSpecification(
        model_name="Test estimator", model_version="fixture-v1", framework="test",
        experiment_type="classification", dataset_name=dataset, dataset_version="v1",
        dataset_checksum="1" * 64, evaluation_protocol=protocol,
    )


def test_failed_completion_rolls_back_training_metrics_and_experiment_status(postgres_transaction):
    service = ExperimentPersistenceService(postgres_transaction)
    experiment_id = service.start(specification())
    duplicate = MetricMeasurement(name="accuracy", value=0.8, split="test")
    with pytest.raises(IntegrityError):
        service.complete(experiment_id, ExperimentMeasurements(
            training=TrainingMeasurement(training_seconds=0.2), metrics=[duplicate, duplicate],
        ))
    with postgres_transaction() as session:
        experiment = ExperimentRepository(session).get_details(experiment_id)
        assert experiment.status == "running"
        assert not experiment.metrics and not experiment.training_runs
    service.fail(experiment_id)


def test_concurrent_transitions_reject_a_second_running_update(postgres_transaction):
    service = ExperimentPersistenceService(postgres_transaction)
    running = service.start(specification())
    with postgres_transaction() as session:
        existing = session.get(Experiment, running)
        pending_id = ExperimentRepository(session).create(
            name="Concurrent transition fixture", experiment_type="classification",
            model_version_id=existing.model_version_id,
        ).id

    def start_pending(_):
        try:
            with postgres_transaction() as session:
                ExperimentRepository(session).update_status(pending_id, "running")
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sorted(workers.map(start_pending, range(2))) == [False, True]
    with postgres_transaction() as session:
        pending = ExperimentRepository(session).create(
            name="Cancelled fixture", model_version_id=existing.model_version_id, experiment_type="classification",
        )
        cancelled = ExperimentRepository(session).update_status(pending.id, "cancelled")
        assert cancelled.started_at is None and cancelled.finished_at is not None
        with pytest.raises(ValueError):
            ExperimentRepository(session).update_status(cancelled.id, "running")


def test_historical_dry_run_concurrent_import_and_checksum_conflict(postgres_transaction, tmp_path):
    experiment_id = uuid4()
    source = tmp_path / "historical.json"
    payload = {
        "experiment_id": str(experiment_id), "model": "Historical forest", "dataset": "Iris",
        "timestamp": "2026-01-01T10:00:00", "parameters": {"trees": 12},
        "accuracy": 0.85, "inference_time": 0.12,
    }
    source.write_text(json.dumps(payload), encoding="utf-8")
    original_bytes = source.read_bytes()
    migrator = ExperimentMigrator(tmp_path, legacy_timezone=timezone.utc, transaction=postgres_transaction)
    assert migrator.migrate()["would_import"] == 1
    with postgres_transaction() as session:
        assert session.get(Experiment, experiment_id) is None
    with ThreadPoolExecutor(max_workers=2) as workers:
        reports = list(workers.map(lambda _: migrator.migrate(dry_run=False), range(2)))
    assert sum(report["imported"] for report in reports) == 1
    assert sum(report["skipped"] for report in reports) == 1
    assert migrator.migrate(verify_existing=True)["skipped"] == 1
    assert source.read_bytes() == original_bytes
    with postgres_transaction() as session:
        recorded = ExperimentRepository(session).get_details(experiment_id)
        assert recorded.created_at == datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
        assert recorded.metrics[0].split == "legacy_unknown"
        assert recorded.configuration["legacy_inference_time"] == 0.12
        assert not recorded.benchmarks
    source.write_text(json.dumps({**payload, "accuracy": 0.91}), encoding="utf-8")
    assert migrator.migrate(dry_run=False)["errors"][0]["error_type"] == "HistoricalConflict"


def test_historical_timestamp_correction_requires_evidence_and_is_idempotent(postgres_transaction, tmp_path):
    experiment_id = uuid4()
    source = tmp_path / "historical.json"
    source.write_text(json.dumps({
        "experiment_id": str(experiment_id), "model": "Historical forest", "dataset": "Iris",
        "timestamp": "2026-01-01T10:00:00", "parameters": {"trees": 12}, "accuracy": 0.85,
    }), encoding="utf-8")
    original_bytes = source.read_bytes()
    previous_offset = timezone(timedelta(hours=3))
    correct_offset = timezone(timedelta(hours=2))
    previous_utc = datetime(2026, 1, 1, 7, tzinfo=timezone.utc)
    correct_utc = datetime(2026, 1, 1, 8, tzinfo=timezone.utc)
    original_import = ExperimentMigrator(tmp_path, legacy_timezone=previous_offset, transaction=postgres_transaction)
    correction = ExperimentMigrator(tmp_path, legacy_timezone=correct_offset, transaction=postgres_transaction)
    assert original_import.migrate(dry_run=False)["imported"] == 1

    utime(source, (previous_utc.timestamp(), previous_utc.timestamp()))
    with pytest.raises(HistoricalConflict, match="File write time"):
        correction.reconcile_timestamps(previous_offset, dry_run=False)
    utime(source, (correct_utc.timestamp(), correct_utc.timestamp()))
    assert correction.reconcile_timestamps(previous_offset)["would_correct"] == 1
    with postgres_transaction() as session:
        assert session.get(Experiment, experiment_id).created_at == previous_utc

    assert correction.reconcile_timestamps(previous_offset, dry_run=False)["corrected"] == 1
    assert correction.reconcile_timestamps(previous_offset, dry_run=False)["already_correct"] == 1
    verification = correction.migrate(verify_existing=True)
    assert verification["skipped"] == 1 and verification["timestamp_unverified"] == 0
    with postgres_transaction() as session:
        experiment = session.get(Experiment, experiment_id)
        audit = experiment.configuration["legacy_timestamp_reconciliation"]
        assert experiment.created_at == correct_utc
        assert audit["previous_created_at_utc"] == previous_utc.isoformat()
        assert audit["source_last_write_utc"] == correct_utc.isoformat()
        assert audit["source_sha256"] == experiment.configuration["legacy_sha256"]
    assert source.read_bytes() == original_bytes


def test_leaderboard_filters_protocol_split_status_and_preserves_ties(postgres_transaction):
    service = ExperimentPersistenceService(postgres_transaction)
    dataset = f"Leaderboard-{uuid4().hex}"
    included = []
    for protocol, split, accuracy in [
        ("selected", "test", 0.8), ("selected", "test", 0.8), ("selected", "test", 0.7),
        ("other", "test", 1.0), ("selected", "train", 1.0),
    ]:
        experiment_id = service.start(specification(protocol, dataset=dataset))
        service.complete(experiment_id, ExperimentMeasurements(
            metrics=[MetricMeasurement(name="accuracy", value=accuracy, split=split)],
        ))
        if protocol == "selected" and split == "test":
            included.append(experiment_id)
    with postgres_transaction() as session:
        dataset_version = session.get(Experiment, included[0]).dataset_version_id
        repository = ExperimentRepository(session)
        ranked = repository.get_leaderboard(dataset_version, evaluation_protocol="selected")
        assert {row["experiment_id"] for row in ranked} == set(included)
        assert [row["rank"] for row in ranked] == [1, 1, 3]
        assert repository.get_leaderboard(dataset_version, evaluation_protocol="selected",
                                          offset=1, limit=1)[0] == ranked[1]
        unique = repository.get_leaderboard(dataset_version, evaluation_protocol="selected", unique_models=True)
        assert unique == [ranked[0]]


def test_tool_retries_preserve_identity_order_redaction_and_statistics(postgres_transaction):
    call_id = uuid4()
    with postgres_transaction() as session:
        agents = AgentRunRepository(session)
        run_id = agents.create(agent_name="Recorder", engine="python", objective="Record attempts").id
        agents.update_status(run_id, "running")
        tools = ToolExecutionRepository(session)
        arguments = dict(agent_run_id=run_id, agent_role="evaluation", tool_name="read", duration_ms=1, call_id=call_id)
        with pytest.raises(ValueError, match="Retry"):
            tools.record_execution(**arguments, status="success", attempt=2)
        tools.record_execution(**arguments, status="timeout", sequence_number=1)
        with pytest.raises(ValueError, match="already"):
            tools.record_execution(**arguments, status="failed")
        tools.record_execution(**arguments, status="success", attempt=2, sequence_number=2)
        rejected = tools.record_execution(
            agent_run_id=run_id, agent_role="evaluation", tool_name="read", status="rejected",
            duration_ms=0, sequence_number=3, arguments={"password": "local redaction fixture"},
        )
        assert rejected.arguments["password"] == "[REDACTED]"
        agents.update_status(run_id, "completed")
    with postgres_transaction() as session:
        tools = ToolExecutionRepository(session)
        assert [row.attempt for row in tools.get_by_run(run_id)] == [1, 2, 1]
        statistics, = tools.get_tool_statistics(run_id)
        assert statistics["logical_calls"] == 2 and statistics["total_attempts"] == 3
        assert statistics["executed_attempts"] == 2 and statistics["success_rate"] == 0.5


def test_postgres_rejects_nonfinite_benchmark_and_missing_experiment(postgres_transaction):
    with pytest.raises(IntegrityError), postgres_transaction() as session:
        session.add(Benchmark(experiment_id=uuid4(), benchmark_type="fixture",
                              sample_count=1, average_latency_ms=1))
    experiment_id = ExperimentPersistenceService(postgres_transaction).start(specification())
    with pytest.raises(IntegrityError), postgres_transaction() as session:
        session.add(Benchmark(experiment_id=experiment_id, benchmark_type="fixture",
                              sample_count=1, average_latency_ms=float("nan")))


def test_concurrent_tool_recording_rejects_duplicate_logical_attempt(postgres_transaction):
    with postgres_transaction() as session:
        repository = AgentRunRepository(session)
        run_id = repository.create(agent_name="Concurrent tool fixture", engine="python", objective="Record").id
        repository.update_status(run_id, "running")
        pending = repository.create(agent_name="Cancelled fixture", engine="python", objective="Cancel")
        cancelled = repository.update_status(pending.id, "cancelled")
        assert cancelled.started_at is None and cancelled.duration_ms is None
    call_id = uuid4()

    def record(_):
        try:
            with postgres_transaction() as session:
                ToolExecutionRepository(session).record_execution(
                    agent_run_id=run_id, agent_role="evaluation", tool_name="read", status="success",
                    duration_ms=1, call_id=call_id, sequence_number=1,
                )
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sorted(workers.map(record, range(2))) == [False, True]
    with postgres_transaction() as session:
        assert len(ToolExecutionRepository(session).get_by_run(run_id)) == 1


def test_api_executes_real_classical_neural_and_agent_workloads_and_serves_results(postgres_transaction):
    with TestClient(app) as client:
        classical = client.post("/api/v1/train/classical", json={"model_name": "DecisionTree"})
        assert classical.status_code == 201
        neural = client.post("/api/v1/train/neural", json={"epochs": 2})
        assert neural.status_code == 201
        experiment_id = classical.json()["experiment_id"]
        detail = client.get(f"/api/v1/experiments/{experiment_id}").json()
        assert detail["status"] == "completed"
        assert client.get(f"/api/v1/experiments/{experiment_id}/benchmarks").json()["total"] == 1
        assert client.get(f"/api/v1/experiments/{neural.json()['experiment_id']}/training-runs").json()["total"] == 1
        assert client.get("/api/v1/leaderboards", params={
            "dataset_version_id": detail["dataset_version_id"], "evaluation_protocol": detail["evaluation_protocol"],
        }).status_code == 200
        agent = client.post("/api/v1/agent-runs", json={"session": "postgres-api-integration"})
        assert agent.status_code == 201
        run_id = agent.json()["run_id"]
        assert client.get(f"/api/v1/agent-runs/{run_id}/tool-executions").json()["total"] == 6
        assert client.get("/api/v1/agent-runs/statistics").json()["completed_runs"] >= 1
        assert client.get(f"/api/v1/experiments/{uuid4()}").status_code == 404
        assert client.get("/api/v1/agent-runs?limit=1001").status_code == 422


def test_rag_evaluation_persists_scores_without_copying_input_text(postgres_transaction):
    judge_name = f"Judge-{uuid4().hex}"
    raw_text = f"Private input {uuid4().hex}"
    service = RAGEvaluationService(
        model_name=judge_name, judge=lambda _: '{"correctness":1,"faithfulness":1,"relevance":1}',
        persistence=ExperimentPersistenceService(postgres_transaction),
    )
    result = service.evaluate(RAGEvaluationRequest(
        question=raw_text, prediction=raw_text, reference=raw_text, context=raw_text, persist=True,
    ))
    assert result.faithfulness == 1
    with postgres_transaction() as session:
        experiment_id = session.scalar(select(Experiment.id).where(Experiment.name == judge_name))
        experiment = ExperimentRepository(session).get_details(experiment_id)
        assert len(experiment.metrics) == 6
        assert raw_text not in json.dumps(experiment.configuration)
