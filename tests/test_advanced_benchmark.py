
import pytest
import torch


from sklearn.tree import DecisionTreeClassifier

from evalarena.benchmarking.advanced_benchmark import (
    calculate_latency_statistics,
    benchmark_torch_advanced,
    benchmark_sklearn_advanced,
)
from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.data.dataset import load_dataset


def test_statistics_values():
    results = calculate_latency_statistics([1, 2, 3, 4, 5])

    assert results["mean"] == pytest.approx(3.0)
    assert results["median"] == pytest.approx(3.0)
    assert results["p95"] == pytest.approx(5.0)
    assert results["min"] == pytest.approx(1.0)
    assert results["max"] == pytest.approx(5.0)


def test_statistics_empty_input():
    with pytest.raises(ValueError):
        calculate_latency_statistics([])


def test_statistics_single_value():
    results = calculate_latency_statistics([0.5])

    assert results["mean"] == pytest.approx(0.5)
    assert results["std"] == pytest.approx(0.0)


def test_torch_benchmark_returns_statistics():
    model = IrisNeuralNetwork()
    X_test = torch.randn(10, 4)

    results = benchmark_torch_advanced(
        model,
        X_test,
        runs=10,
        warmup_runs=2,
    )

    assert set(results) == {
        "mean", "median", "p95", "min", "max", "std"
    }


def test_torch_benchmark_sets_eval_mode():
    model = IrisNeuralNetwork()
    model.train()

    X_test = torch.randn(10, 4)

    benchmark_torch_advanced(
        model,
        X_test,
        runs=3,
        warmup_runs=1,
    )

    assert model.training is False


def test_torch_benchmark_run_count():
    class CountingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return x

    model = CountingModel()
    X_test = torch.randn(5, 4)

    benchmark_torch_advanced(
        model,
        X_test,
        runs=7,
        warmup_runs=3,
    )

    assert model.calls == 10


def test_sklearn_benchmark():
    X_train, X_test, y_train, _ = load_dataset()

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    results = benchmark_sklearn_advanced(
        model,
        X_test,
        runs=10,
        warmup_runs=2,
    )

    assert results["min"] >= 0
    assert results["max"] >= results["median"]


def test_invalid_runs():
    model = IrisNeuralNetwork()
    X_test = torch.randn(5, 4)

    with pytest.raises(ValueError):
        benchmark_torch_advanced(model, X_test, runs=0)


def test_invalid_warmup_runs():
    model = IrisNeuralNetwork()
    X_test = torch.randn(5, 4)

    with pytest.raises(ValueError):
        benchmark_torch_advanced(
            model,
            X_test,
            warmup_runs=-1,
        )
