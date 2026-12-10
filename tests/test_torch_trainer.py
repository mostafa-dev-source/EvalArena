
import math

import pytest
import torch

from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.training.torch_trainer import (
    prepare_torch_data,
    train_neural_network
)


def test_training_returns_loss_history():
    torch.manual_seed(42)

    X_train, _, y_train, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    history = train_neural_network(
        model, X_train, y_train, epochs=10
    )

    assert isinstance(history, list)
    assert len(history) == 10
    assert all(isinstance(loss, float) for loss in history)


def test_training_loss_is_finite():
    torch.manual_seed(42)

    X_train, _, y_train, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    history = train_neural_network(
        model, X_train, y_train, epochs=20
    )

    assert all(math.isfinite(loss) for loss in history)


def test_training_updates_weights():
    torch.manual_seed(42)

    X_train, _, y_train, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    original_weights = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    train_neural_network(
        model, X_train, y_train, epochs=10
    )

    updated_weights = list(model.parameters())

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            original_weights, updated_weights
        )
    )


def test_training_reduces_loss():
    torch.manual_seed(42)

    X_train, _, y_train, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    history = train_neural_network(
        model,
        X_train,
        y_train,
        epochs=100,
        learning_rate=0.01
    )

    assert history[-1] < history[0]


def test_training_sets_train_mode():
    X_train, _, y_train, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    model.eval()

    train_neural_network(
        model, X_train, y_train, epochs=1
    )

    assert model.training is True


def test_training_zero_epochs():
    X_train, _, y_train, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    history = train_neural_network(
        model, X_train, y_train, epochs=0
    )

    assert history == []



import pytest
import torch

from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.training.torch_trainer import (
    prepare_torch_data,
    train_neural_network,
    evaluate_neural_network
)


def test_evaluation_returns_float():
    torch.manual_seed(42)

    X_train, X_test, y_train, y_test = prepare_torch_data()
    model = IrisNeuralNetwork()

    train_neural_network(model, X_train, y_train, epochs=10)

    accuracy = evaluate_neural_network(model, X_test, y_test)

    assert isinstance(accuracy, float)


def test_evaluation_accuracy_range():
    torch.manual_seed(42)

    _, X_test, _, y_test = prepare_torch_data()
    model = IrisNeuralNetwork()

    accuracy = evaluate_neural_network(model, X_test, y_test)

    assert 0.0 <= accuracy <= 1.0


def test_evaluation_sets_eval_mode():
    _, X_test, _, y_test = prepare_torch_data()
    model = IrisNeuralNetwork()

    model.train()

    evaluate_neural_network(model, X_test, y_test)

    assert model.training is False


def test_evaluation_perfect_predictions():
    class PerfectModel(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([
                [10.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 10.0]
            ])

    model = PerfectModel()

    X_test = torch.randn(3, 4)
    y_test = torch.tensor([0, 1, 2])

    accuracy = evaluate_neural_network(model, X_test, y_test)

    assert accuracy == pytest.approx(1.0)


def test_evaluation_zero_accuracy():
    class WrongModel(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 10.0],
                [10.0, 0.0, 0.0]
            ])

    model = WrongModel()

    X_test = torch.randn(3, 4)
    y_test = torch.tensor([0, 1, 2])

    accuracy = evaluate_neural_network(model, X_test, y_test)

    assert accuracy == pytest.approx(0.0)


def test_evaluation_does_not_change_weights():
    torch.manual_seed(42)

    _, X_test, _, y_test = prepare_torch_data()
    model = IrisNeuralNetwork()

    original_weights = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    evaluate_neural_network(model, X_test, y_test)

    for before, after in zip(original_weights, model.parameters()):
        assert torch.equal(before, after)

