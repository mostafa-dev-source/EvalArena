
import math

import pytest
import torch

from evalarena.models.regularized_network import RegularizedIrisNetwork
from evalarena.tuning.hyperparameter_search import hyperparameter_search


# Run a small search once and share its results between tests.
@pytest.fixture(scope="module")
def search_result():
    return hyperparameter_search(
        hidden_sizes=(8, 16),
        dropout_rates=(0.1,),
        learning_rates=(0.01,),
        weight_decays=(0.0,),
        epochs=25,
        patience=10,
    )


# Check that the optimizer returns a dictionary.
def test_returns_dictionary(search_result):
    assert isinstance(search_result, dict)


# Check that both combinations were tested.
def test_correct_number_of_trials(search_result):
    assert search_result["total_trials"] == 2
    assert len(search_result["results"]) == 2


# Check that the winning model is a neural network.
def test_best_model_is_neural_network(search_result):
    assert isinstance(
        search_result["best_model"],
        RegularizedIrisNetwork,
    )


# Check that the winning settings are valid.
def test_best_configuration_exists(search_result):
    config = search_result["best_config"]

    assert config["hidden_size"] in (8, 16)
    assert config["dropout_rate"] == 0.1
    assert config["learning_rate"] == 0.01
    assert config["weight_decay"] == 0.0


# Check that the best loss is a valid number.
def test_validation_loss_is_finite(search_result):
    assert math.isfinite(
        search_result["best_validation_loss"]
    )


# Check that results are sorted from best to worst.
def test_results_sorted_by_validation_loss(search_result):
    losses = [
        result["validation_loss"]
        for result in search_result["results"]
    ]

    assert losses == sorted(losses)


# Check that the winning loss matches the first result.
def test_best_loss_matches_first_result(search_result):
    assert search_result["best_validation_loss"] == (
        search_result["results"][0]["validation_loss"]
    )


# Check that training never exceeds the epoch limit.
def test_epochs_do_not_exceed_limit(search_result):
    for result in search_result["results"]:
        assert 1 <= result["epochs_trained"] <= 25


# Check that the best model can make predictions.
def test_best_model_produces_predictions(search_result):
    model = search_result["best_model"]

    # Switch to evaluation mode.
    model.eval()

    # Make predictions without calculating gradients.
    with torch.no_grad():
        output = model(torch.randn(5, 4))

    # Five flowers should produce three scores each.
    assert output.shape == (5, 3)


# Test invalid search settings.
@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_sizes": ()},
        {"dropout_rates": ()},
        {"learning_rates": ()},
        {"weight_decays": ()},
        {"epochs": 0},
        {"patience": 0},
    ],
)
def test_invalid_search_settings(kwargs):
    with pytest.raises(ValueError):
        hyperparameter_search(**kwargs)
