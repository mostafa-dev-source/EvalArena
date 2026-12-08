# Measures small CPU workloads shared by agents and API training services.


def measure_iris(model_name: str = "LogisticRegression") -> dict:
    """Fit an existing EvalArena estimator and measure held-out accuracy and latency."""
    from statistics import mean, median, quantiles

    from evalarena.benchmarking.benchmark import benchmark_inference, benchmark_training
    from evalarena.data.dataset import load_dataset
    from evalarena.evaluation.evaluator import evaluate_model
    from evalarena.training.trainer import get_models

    model = get_models()[model_name]
    x_train, x_test, y_train, y_test = load_dataset()
    training_seconds = benchmark_training(model, x_train, y_train)
    durations = [benchmark_inference(model, x_test) for _ in range(7)]
    return {
        "model": model_name, "dataset": "Iris",
        "training_accuracy": float(evaluate_model(model, x_train, y_train)),
        "testing_accuracy": float(evaluate_model(model, x_test, y_test)),
        "training_seconds": training_seconds,
        "inference_latency_ms": median(durations) * 1000,
        "inference_batch_size": len(x_test),
        "inference_runs": len(durations),
        "average_inference_latency_ms": mean(durations) * 1000,
        "p95_inference_latency_ms": quantiles(durations, n=100, method="inclusive")[94] * 1000,
        "inference_rows_per_second": len(x_test) * len(durations) / sum(durations),
        "provenance": "measured_local",
    }


def benchmark_iris_cache() -> dict:
    """Measure an in-process response cache on duplicate, fixed Iris predictions."""
    import json

    from evalarena.data.dataset import load_dataset
    from evalarena.optimization.performance_optimizer import PerformanceOptimizer
    from evalarena.training.trainer import train_model

    x_train, x_test, y_train, _ = load_dataset()
    classifier = train_model(x_train, y_train)

    def predict(prompt):
        return json.dumps(classifier.predict([json.loads(prompt)]).tolist())

    prompts = [json.dumps(row.tolist()) for row in x_test[:4]] * 5
    optimizer = PerformanceOptimizer(predict, "iris-logistic-regression")
    uncached = optimizer.benchmark(prompts, use_cache=False)
    cached = optimizer.benchmark(prompts)
    return {
        "provenance": "measured_local_repeat_workload",
        "uncached": {key: uncached[key] for key in ("model_calls", "average_latency_ms")},
        "cached": {key: cached[key] for key in ("model_calls", "average_latency_ms", "cache_hit_rate")},
        "scope": "Repeated local Iris rows and a single fitted model.",
    }
