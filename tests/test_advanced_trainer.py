
import math

import pytest
import torch

from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.training.advanced_trainer import (
    prepare_advanced_data,
    train_advanced_model,
)


def test_advanced_data_shapes():
    X_train, X_val, X_test, y_train, y_val, y_test = (
        prepare_advanced_data()
    )

    assert X_train.shape == (90, 4)
    assert X_val.shape == (30, 4)
    assert X_test.shape == (30, 4)

    assert y_train.shape == (90,)
    assert y_val.shape == (30,)
    assert y_test.shape == (30,)


def test_advanced_data_types():
    tensors = prepare_advanced_data()

    for X in tensors[:3]:
        assert X.dtype == torch.float32

    for y in tensors[3:]:
        assert y.dtype == torch.long


def test_advanced_data_reproducibility():
    first = prepare_advanced_data(random_state=42)
    second = prepare_advanced_data(random_state=42)

    for a, b in zip(first, second):
        assert torch.equal(a, b)


def test_advanced_data_invalid_validation_size():
    with pytest.raises(ValueError):
        prepare_advanced_data(validation_size=0)

    with pytest.raises(ValueError):
        prepare_advanced_data(validation_size=1)


def test_advanced_training_history():
    torch.manual_seed(42)

    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )

    model = IrisNeuralNetwork()

    history = train_advanced_model(
        model, X_train, y_train, X_val, y_val, epochs=10
    )

    assert len(history["train_loss"]) == 10
    assert len(history["val_loss"]) == 10
    assert history["epochs_trained"] == 10


def test_advanced_training_loss_is_finite():
    torch.manual_seed(42)

    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )

    model = IrisNeuralNetwork()

    history = train_advanced_model(
        model, X_train, y_train, X_val, y_val, epochs=10
    )

    assert all(math.isfinite(v) for v in history["train_loss"])
    assert all(math.isfinite(v) for v in history["val_loss"])


def test_advanced_training_best_validation_loss():
    torch.manual_seed(42)

    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )

    model = IrisNeuralNetwork()

    history = train_advanced_model(
        model, X_train, y_train, X_val, y_val, epochs=20
    )

    assert history["best_val_loss"] == pytest.approx(
        min(history["val_loss"])
    )


def test_advanced_training_invalid_epochs():
    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )

    model = IrisNeuralNetwork()

    with pytest.raises(ValueError):
        train_advanced_model(
            model, X_train, y_train, X_val, y_val, epochs=0
        )


def test_advanced_training_invalid_learning_rate():
    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )

    model = IrisNeuralNetwork()

    with pytest.raises(ValueError):
        train_advanced_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            learning_rate=0,
        )


def test_advanced_training_invalid_weight_decay():
    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )

    model = IrisNeuralNetwork()

    with pytest.raises(ValueError):
        train_advanced_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            weight_decay=-0.01,
        )
