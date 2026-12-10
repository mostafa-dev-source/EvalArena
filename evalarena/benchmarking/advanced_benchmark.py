
import time
import statistics
import math

import torch


def calculate_latency_statistics(times):
    if not times:
        raise ValueError("times cannot be empty")

    sorted_times = sorted(times)

    p95_index = math.ceil(0.95 * len(sorted_times)) - 1

    return {
        "mean": float(statistics.mean(times)),
        "median": float(statistics.median(times)),
        "p95": float(sorted_times[p95_index]),
        "min": float(min(times)),
        "max": float(max(times)),
        "std": float(statistics.pstdev(times)),
    }


def benchmark_torch_advanced(
    model,
    X_test,
    runs=100,
    warmup_runs=10,
):
    if runs <= 0:
        raise ValueError("runs must be greater than 0")

    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative")

    model.eval()

    times = []

    with torch.inference_mode():
        for _ in range(warmup_runs):
            model(X_test)

        for _ in range(runs):
            start = time.perf_counter()
            model(X_test)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

    return calculate_latency_statistics(times)


def benchmark_sklearn_advanced(
    model,
    X_test,
    runs=100,
    warmup_runs=10,
):
    if runs <= 0:
        raise ValueError("runs must be greater than 0")

    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative")

    times = []

    for _ in range(warmup_runs):
        model.predict(X_test)

    for _ in range(runs):
        start = time.perf_counter()
        model.predict(X_test)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return calculate_latency_statistics(times)
