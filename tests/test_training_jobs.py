# Exercises task discovery and the trainer's optional epoch callback.

from importlib import import_module
from unittest.mock import Mock
from uuid import uuid4

import pytest

from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.job_service import JobService
from evalarena.jobs.progress import TrainingProgressReporter
from evalarena.jobs.tasks.training_tasks import train_neural_model
from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.training.advanced_trainer import prepare_advanced_data, train_advanced_model


def test_tasks_are_discovered_with_json_serialization():
    celery_app.loader.import_default_modules()
    assert JobService.TASK_REGISTRY == {
        "worker_health": "evalarena.jobs.worker_health",
        "neural_training": "evalarena.jobs.train_neural_model",
        "classical_training": "evalarena.jobs.train_classical_model",
        "llm_fine_tuning": "evalarena.jobs.fine_tune_llm",
        "rag_evaluation": "evalarena.jobs.evaluate_rag",
        "agent_execution": "evalarena.jobs.execute_agents",
    }
    assert set(JobService.TASK_REGISTRY.values()) <= celery_app.tasks.keys()
    assert celery_app.conf.task_serializer == celery_app.conf.result_serializer == "json"
    assert celery_app.conf.accept_content == ["json"]


def test_worker_child_replaces_inherited_pool_without_closing_parent_connections(monkeypatch):
    module = import_module("evalarena.jobs.celery_app")
    cached_engine = Mock()
    monkeypatch.setattr(module, "get_engine", cached_engine)

    cached_engine.cache_info.return_value.currsize = 0
    module.reset_inherited_pool()
    cached_engine.assert_not_called()

    cached_engine.cache_info.return_value.currsize = 1
    module.reset_inherited_pool()
    cached_engine.return_value.dispose.assert_called_once_with(close=False)


@pytest.mark.parametrize("job_id", ["private input", None, 123])
def test_invalid_job_id_is_rejected_without_echoing_input(job_id):
    with pytest.raises(ValueError, match="^Invalid neural training job ID$"):
        train_neural_model.run(job_id)


@pytest.mark.parametrize("completed,total", [(-1, 3), (4, 3), (0, 0), (True, 3), (1, 3.0)])
def test_invalid_epochs_are_rejected_before_writing_progress(completed, total):
    with pytest.raises(ValueError, match="Invalid .* epochs"):
        TrainingProgressReporter(uuid4(), 1).report(completed, total)


@pytest.mark.parametrize("min_delta,patience,expected_epochs", [(0.0, 10, 4), (100, 1, 2)])
def test_callback_counts_completed_epochs_including_early_stop(min_delta, patience, expected_epochs):
    X_train, X_val, _, y_train, y_val, _ = prepare_advanced_data()
    callbacks = []
    history = train_advanced_model(
        IrisNeuralNetwork(), X_train, y_train, X_val, y_val, epochs=4,
        min_delta=min_delta, patience=patience,
        progress_callback=lambda completed, total: callbacks.append((completed, total)),
    )
    assert callbacks == [(completed, 4) for completed in range(1, expected_epochs + 1)]
    assert len(callbacks) == history["epochs_trained"] == len(history["val_loss"])
    assert history["stopped_early"] == (expected_epochs < 4)
