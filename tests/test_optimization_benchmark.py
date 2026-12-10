
import math

import pytest

from evalarena.models.neural_network import IrisNeuralNetwork

from evalarena.benchmarking.optimization_benchmark import (
    count_parameters,
    compare_optimized_models,
)


# Run a small comparison once for all tests.
@pytest.fixture(scope="module")
def comparison():
    return compare_optimized_models(
        epochs=20,
        runs=5,
        hidden_sizes=(8, 16),
        dropout_rates=(0.1,),
        learning_rates=(0.01,),
        weight_decays=(0.0,),
    )


# Check the number of weights and biases.
def test_count_parameters():
    model = IrisNeuralNetwork()

    assert count_parameters(model) == 67


# Check that the comparison returns a dictionary.
def test_returns_dictionary(comparison):
    assert isinstance(comparison, dict)


# Check that both models are included.
def test_models_exist(comparison):
    assert "baseline" in comparison
    assert "optimized" in comparison


# Check that accuracy is between zero and one.
def test_valid_accuracy(comparison):
    for name in ("baseline", "optimized"):
        accuracy = comparison[name]["accuracy"]

        assert 0 <= accuracy <= 1


# Check that baseline training time is valid.
def test_baseline_training_time(comparison):
    value = comparison["baseline"]["training_time"]

    assert math.isfinite(value)
    assert value > 0


# Check that optimization time is valid.
def test_optimization_time(comparison):
    value = comparison["optimized"]["optimization_time"]

    assert math.isfinite(value)
    assert value > 0


# Check that prediction times are valid.
def test_inference_times(comparison):
    for name in ("baseline", "optimized"):
        value = comparison[name]["inference_time"]

        assert math.isfinite(value)
        assert value > 0


# Check that both models have trainable parameters.
def test_parameter_counts(comparison):
    assert comparison["baseline"]["parameters"] > 0
    assert comparison["optimized"]["parameters"] > 0


# Check that the optimized settings were saved.
def test_optimized_config(comparison):
    config = comparison["optimized"]["config"]

    assert config["hidden_size"] in (8, 16)
    assert config["dropout_rate"] == 0.1
    assert config["learning_rate"] == 0.01
    assert config["weight_decay"] == 0.0


# Check the number of hyperparameter trials.
def test_total_trials(comparison):
    assert comparison["total_trials"] == 2


# Check that the accuracy difference is correct.
def test_accuracy_improvement(comparison):
    expected = (
        comparison["optimized"]["accuracy"]
        - comparison["baseline"]["accuracy"]
    )

    assert comparison["accuracy_improvement"] == (
        pytest.approx(expected)
    )


# Check that the correct winner was selected.
def test_winner(comparison):
    baseline = comparison["baseline"]["accuracy"]
    optimized = comparison["optimized"]["accuracy"]

    if optimized > baseline:
        assert comparison["winner"] == "optimized"

    elif baseline > optimized:
        assert comparison["winner"] == "baseline"

    else:
        assert comparison["winner"] == "tie"


# Check that invalid settings raise an error.
@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"epochs": -1},
        {"runs": 0},
        {"runs": -1},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        compare_optimized_models(**kwargs)
