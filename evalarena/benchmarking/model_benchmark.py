
import time
import torch

from evalarena.data.dataset import load_dataset
from evalarena.training.trainer import get_models
from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.training.torch_trainer import (
    prepare_torch_data,
    train_neural_network,
    evaluate_neural_network,
)
from evalarena.benchmarking.torch_benchmark import benchmark_torch_inference


def benchmark_all_models(epochs=100, learning_rate=0.01, runs=100):
    if epochs <= 0 or runs <= 0 or learning_rate <= 0:
        raise ValueError("epochs, runs, and learning_rate must be positive")

    results = []

    X_train, X_test, y_train, y_test = load_dataset()

    models = get_models()

    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - start

        predictions = model.predict(X_test)
        accuracy = float((predictions == y_test).mean())

        inference_times = []

        for _ in range(runs):
            start = time.perf_counter()
            model.predict(X_test)
            inference_times.append(time.perf_counter() - start)

        inference_time = sum(inference_times) / runs

        results.append({
            "model": name,
            "accuracy": accuracy,
            "training_time": training_time,
            "inference_time": inference_time,
        })

    torch.manual_seed(42)

    X_train_t, X_test_t, y_train_t, y_test_t = prepare_torch_data()

    neural_network = IrisNeuralNetwork()

    start = time.perf_counter()

    train_neural_network(
        neural_network,
        X_train_t,
        y_train_t,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    training_time = time.perf_counter() - start

    accuracy = evaluate_neural_network(
        neural_network,
        X_test_t,
        y_test_t,
    )

    inference_time = benchmark_torch_inference(
        neural_network,
        X_test_t,
        runs=runs,
    )

    results.append({
        "model": "PyTorchNeuralNetwork",
        "accuracy": float(accuracy),
        "training_time": training_time,
        "inference_time": inference_time,
    })

    return sorted(
        results,
        key=lambda result: result["accuracy"],
        reverse=True,
    )
