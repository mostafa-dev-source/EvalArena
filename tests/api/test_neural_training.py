
import json
import pytest

from unittest.mock import Mock

from fastapi.testclient import TestClient

from evalarena.api.main import app

from evalarena.api.dependencies import (
    get_neural_training_service,
)

from evalarena.api.schemas.training import (
    NeuralTrainingRequest,
)

from evalarena.api.services.neural_training_service import (
    NeuralTrainingService,
)


@pytest.fixture
def service(tmp_path):

    return NeuralTrainingService(
        directory=str(tmp_path)
    )


@pytest.fixture
def client(service):

    app.dependency_overrides[
        get_neural_training_service
    ] = lambda: service

    try:

        with TestClient(app) as client:

            yield client

    finally:

        app.dependency_overrides.pop(
            get_neural_training_service,
            None,
        )


def test_basic_model_creation(service):

    request = NeuralTrainingRequest(
        model_name="IrisNeuralNetwork"
    )

    model = service.create_model(request)

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    assert total == 67


def test_regularized_model_creation(service):

    request = NeuralTrainingRequest(
        model_name="RegularizedIrisNetwork",
        hidden_size=16,
        dropout_rate=0.2,
    )

    model = service.create_model(request)

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    assert total == 131

    assert model.dropout.p == 0.2


@pytest.mark.parametrize(
    "model_name",
    [
        "IrisNeuralNetwork",
        "RegularizedIrisNetwork",
    ],
)
def test_successful_training(
    client,
    model_name,
):

    response = client.post(
        "/api/v1/train/neural",
        json={
            "model_name": model_name,
            "epochs": 2,
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["model_name"] == model_name

    assert data["experiment_id"]

    assert 0 <= data["training_accuracy"] <= 1

    assert 0 <= data["validation_accuracy"] <= 1

    assert 0 <= data["testing_accuracy"] <= 1

    assert data["epochs_trained"] == 2


def test_experiment_saved(
    client,
    service,
):

    response = client.post(
        "/api/v1/train/neural",
        json={"epochs": 2},
    )

    assert response.status_code == 201

    data = response.json()

    from pathlib import Path

    path = (
        Path(service.directory)
        / f'{data["experiment_id"]}.json'
    )

    assert path.exists()

    experiment = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert experiment["accuracy"] == (
        data["testing_accuracy"]
    )


def test_training_history(client):

    response = client.post(
        "/api/v1/train/neural",
        json={"epochs": 3},
    )

    assert response.status_code == 201

    data = response.json()

    assert len(data["train_loss"]) == 3

    assert len(data["val_loss"]) == 3

    assert data["best_val_loss"] >= 0


def test_overfitting_gap(client):

    response = client.post(
        "/api/v1/train/neural",
        json={"epochs": 2},
    )

    assert response.status_code == 201

    data = response.json()

    expected = (
        data["training_accuracy"]
        - data["testing_accuracy"]
    )

    assert data["overfitting_gap"] == (
        pytest.approx(expected)
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"epochs": 0},
        {"epochs": 10000},
        {"learning_rate": -1},
        {"learning_rate": 10},
        {"patience": 0},
        {"weight_decay": -1},
        {"hidden_size": 0},
        {"hidden_size": 10000},
        {"dropout_rate": -0.1},
        {"dropout_rate": 1.0},
        {"model_name": "UnknownModel"},
        {"dataset": "UnknownDataset"},
        {"directory": "../"},
        {"epochs": "100"},
    ],
)
def test_invalid_configuration(
    client,
    payload,
):

    response = client.post(
        "/api/v1/train/neural",
        json=payload,
    )

    assert response.status_code == 422


def test_training_failure(
    client,
    service,
    monkeypatch,
):

    monkeypatch.setattr(
        service,
        "train",
        Mock(
            side_effect=RuntimeError(
                "Private internal error"
            )
        ),
    )

    response = client.post(
        "/api/v1/train/neural",
        json={"epochs": 2},
    )

    assert response.status_code == 500

    assert "Private internal error" not in response.text


def test_unique_experiments(client):

    first = client.post(
        "/api/v1/train/neural",
        json={"epochs": 1},
    )

    second = client.post(
        "/api/v1/train/neural",
        json={"epochs": 1},
    )

    assert first.status_code == 201

    assert second.status_code == 201

    assert first.json()["experiment_id"] != (
        second.json()["experiment_id"]
    )
