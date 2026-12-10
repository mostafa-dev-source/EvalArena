
from time import perf_counter

import torch

from evalarena.models.neural_network import IrisNeuralNetwork

from evalarena.training.advanced_trainer import prepare_advanced_data

from evalarena.training.torch_trainer import (
    train_neural_network,
    evaluate_neural_network,
)

from evalarena.benchmarking.torch_benchmark import (
    benchmark_torch_inference,
)

from evalarena.tuning.hyperparameter_search import (
    hyperparameter_search,
)


def count_parameters(model):
    # Count all trainable weights and biases.
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def compare_optimized_models(
    epochs=100,
    runs=100,
    seed=42,
    hidden_sizes=(8, 16),
    dropout_rates=(0.1, 0.2),
    learning_rates=(0.01,),
    weight_decays=(0.0, 0.001),
):
    # Check that the settings are valid.
    if epochs < 1:
        raise ValueError("epochs must be positive.")

    if runs < 1:
        raise ValueError("runs must be positive.")

    # Load the same dataset split used by our optimizer.
    X_train, _, X_test, y_train, _, y_test = (
        prepare_advanced_data()
    )

    # Make the experiment more reproducible.
    torch.manual_seed(seed)

    # Create the original neural network.
    baseline_model = IrisNeuralNetwork()

    # Start measuring baseline training time.
    start = perf_counter()

    # Train the original model.
    train_neural_network(
        model=baseline_model,
        X_train=X_train,
        y_train=y_train,
        epochs=epochs,
        learning_rate=0.01,
    )

    baseline_training_time = perf_counter() - start

    # Start measuring the optimization time.
    start = perf_counter()

    # Search for the best hyperparameters.
    search_result = hyperparameter_search(
        hidden_sizes=hidden_sizes,
        dropout_rates=dropout_rates,
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs=epochs,
        seed=seed,
    )

    # Include the time spent training every candidate.
    optimization_time = perf_counter() - start

    # Get the winning neural network.
    optimized_model = search_result["best_model"]

    # Evaluate both models on the same test data.
    baseline_accuracy = evaluate_neural_network(
        baseline_model,
        X_test,
        y_test,
    )

    optimized_accuracy = evaluate_neural_network(
        optimized_model,
        X_test,
        y_test,
    )

    # Measure prediction speed for the original model.
    baseline_inference = benchmark_torch_inference(
        baseline_model,
        X_test,
        runs=runs,
    )

    # Measure prediction speed for the optimized model.
    optimized_inference = benchmark_torch_inference(
        optimized_model,
        X_test,
        runs=runs,
    )

    # Calculate the accuracy difference.
    accuracy_improvement = (
        optimized_accuracy - baseline_accuracy
    )

    # Find which model has better test accuracy.
    if optimized_accuracy > baseline_accuracy:
        winner = "optimized"

    elif baseline_accuracy > optimized_accuracy:
        winner = "baseline"

    else:
        winner = "tie"

    # Return all comparison results.
    return {
        "baseline": {
            "accuracy": baseline_accuracy,
            "training_time": baseline_training_time,
            "inference_time": baseline_inference,
            "parameters": count_parameters(baseline_model),
        },
        "optimized": {
            "accuracy": optimized_accuracy,
            "optimization_time": optimization_time,
            "inference_time": optimized_inference,
            "parameters": count_parameters(optimized_model),
            "config": search_result["best_config"],
            "validation_loss": search_result["best_validation_loss"],
        },
        "accuracy_improvement": accuracy_improvement,
        "total_trials": search_result["total_trials"],
        "winner": winner,
    }
