
import pytest
import torch

from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.training.torch_trainer import prepare_torch_data
from evalarena.benchmarking.torch_benchmark import benchmark_torch_inference


def test_benchmark_returns_float():
    _, X_test, _, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    result = benchmark_torch_inference(model, X_test, runs=10)

    assert isinstance(result, float)


def test_benchmark_positive_time():
    _, X_test, _, _ = prepare_torch_data()
    model = IrisNeuralNetwork()

    result = benchmark_torch_inference(model, X_test, runs=10)

    assert result >= 0


def test_benchmark_sets_eval_mode():
    _, X_test, _, _ = prepare_torch_data()
    model = IrisNeuralNetwork()
    model.train()

    benchmark_torch_inference(model, X_test, runs=5)

    assert model.training is False


def test_benchmark_correct_number_of_runs():
    class CountingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return x

    model = CountingModel()
    X_test = torch.randn(5, 4)

    benchmark_torch_inference(model, X_test, runs=7)

    assert model.calls == 7


def test_benchmark_disables_gradients():
    class GradientCheckingModel(torch.nn.Module):
        def forward(self, x):
            assert not torch.is_grad_enabled()
            return x

    model = GradientCheckingModel()
    X_test = torch.randn(5, 4)

    benchmark_torch_inference(model, X_test, runs=5)


def test_benchmark_rejects_zero_runs():
    model = IrisNeuralNetwork()
    X_test = torch.randn(5, 4)

    with pytest.raises(ValueError):
        benchmark_torch_inference(model, X_test, runs=0)
