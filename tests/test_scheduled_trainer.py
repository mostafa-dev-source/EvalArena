
import math

import pytest
import torch

from evalarena.training.advanced_trainer import prepare_advanced_data
from evalarena.models.regularized_network import RegularizedIrisNetwork
from evalarena.training.scheduled_trainer import train_with_scheduler


@pytest.fixture
def training_data():
    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )
    return X_train, y_train, X_val, y_val


def test_scheduler_training_history(training_data):
    torch.manual_seed(42)
    model = RegularizedIrisNetwork()

    history = train_with_scheduler(
        model, *training_data, epochs=10, patience=20
    )

    assert history["epochs_trained"] == 10
    assert len(history["train_loss"]) == 10
    assert len(history["val_loss"]) == 10
    assert len(history["learning_rates"]) == 10


def test_learning_rate_decreases(training_data):
    torch.manual_seed(42)
    model = RegularizedIrisNetwork()

    history = train_with_scheduler(
        model,
        *training_data,
        epochs=6,
        patience=20,
        learning_rate=0.01,
        step_size=2,
        gamma=0.5,
    )

    assert history["learning_rates"] == pytest.approx([
        0.01, 0.01,
        0.005, 0.005,
        0.0025, 0.0025,
    ])


def test_losses_are_finite(training_data):
    model = RegularizedIrisNetwork()

    history = train_with_scheduler(
        model, *training_data, epochs=10
    )

    assert all(math.isfinite(x) for x in history["train_loss"])
    assert all(math.isfinite(x) for x in history["val_loss"])


def test_best_validation_loss(training_data):
    model = RegularizedIrisNetwork()

    history = train_with_scheduler(
        model, *training_data, epochs=10
    )

    assert history["best_val_loss"] == pytest.approx(
        min(history["val_loss"])
    )


def test_invalid_epochs(training_data):
    model = RegularizedIrisNetwork()

    with pytest.raises(ValueError):
        train_with_scheduler(
            model, *training_data, epochs=0
        )


def test_invalid_learning_rate(training_data):
    model = RegularizedIrisNetwork()

    with pytest.raises(ValueError):
        train_with_scheduler(
            model, *training_data, learning_rate=0
        )


def test_invalid_step_size(training_data):
    model = RegularizedIrisNetwork()

    with pytest.raises(ValueError):
        train_with_scheduler(
            model, *training_data, step_size=0
        )


def test_invalid_gamma(training_data):
    model = RegularizedIrisNetwork()

    with pytest.raises(ValueError):
        train_with_scheduler(
            model, *training_data, gamma=0
        )

    with pytest.raises(ValueError):
        train_with_scheduler(
            model, *training_data, gamma=1.5
        )


def test_invalid_weight_decay(training_data):
    model = RegularizedIrisNetwork()

    with pytest.raises(ValueError):
        train_with_scheduler(
            model, *training_data, weight_decay=-0.01
        )


def test_model_weights_change(training_data):
    torch.manual_seed(42)
    model = RegularizedIrisNetwork()

    original_weights = [
        p.detach().clone() for p in model.parameters()
    ]

    train_with_scheduler(
        model, *training_data, epochs=10
    )

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            original_weights, model.parameters()
        )
    )
