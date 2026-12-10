
import pytest

from evalarena.optimization.performance_optimizer import (
    PerformanceOptimizer,
    build_cache_key,
    calculate_latency_metrics,
)


class FakePredictor:

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt, **settings):

        self.calls += 1

        return f"Answer: {prompt}"


def create_optimizer():

    predictor = FakePredictor()

    optimizer = PerformanceOptimizer(
        predictor=predictor,
        model_version="test-model-v1",
    )

    return optimizer, predictor


def test_same_cache_key():

    first = build_cache_key(
        "Hello", "model-v1", {}
    )

    second = build_cache_key(
        "Hello", "model-v1", {}
    )

    assert first == second


def test_different_prompt_key():

    assert build_cache_key(
        "Hello", "v1", {}
    ) != build_cache_key(
        "Goodbye", "v1", {}
    )


def test_different_model_key():

    assert build_cache_key(
        "Hello", "v1", {}
    ) != build_cache_key(
        "Hello", "v2", {}
    )


def test_different_settings_key():

    assert build_cache_key(
        "Hello", "v1", {"temperature": 0}
    ) != build_cache_key(
        "Hello", "v1", {"temperature": 1}
    )


def test_settings_order():

    assert build_cache_key(
        "Hello", "v1", {"a": 1, "b": 2}
    ) == build_cache_key(
        "Hello", "v1", {"b": 2, "a": 1}
    )


def test_prediction():

    optimizer, predictor = create_optimizer()

    result = optimizer.predict("Hello")

    assert result["response"] == "Answer: Hello"
    assert result["cache_hit"] is False
    assert predictor.calls == 1


def test_cached_prediction():

    optimizer, predictor = create_optimizer()

    optimizer.predict("Hello")

    result = optimizer.predict("Hello")

    assert result["cache_hit"] is True
    assert predictor.calls == 1


def test_cache_disabled():

    optimizer, predictor = create_optimizer()

    optimizer.predict("Hello", use_cache=False)
    optimizer.predict("Hello", use_cache=False)

    assert predictor.calls == 2


def test_settings_cache_isolation():

    optimizer, predictor = create_optimizer()

    optimizer.predict(
        "Hello",
        settings={"temperature": 0},
    )

    optimizer.predict(
        "Hello",
        settings={"temperature": 1},
    )

    assert predictor.calls == 2


def test_latency_metrics():

    result = calculate_latency_metrics(
        [10, 20, 30, 40, 50]
    )

    assert result["average_latency_ms"] == 30
    assert result["min_latency_ms"] == 10
    assert result["max_latency_ms"] == 50
    assert result["p50_latency_ms"] == 30
    assert result["p95_latency_ms"] == 50
    assert result["p99_latency_ms"] == 50


def test_empty_latencies():

    with pytest.raises(ValueError):
        calculate_latency_metrics([])


@pytest.mark.parametrize(
    "latencies",
    [
        [-1, 10],
        [float("nan")],
        [float("inf")],
    ],
)
def test_invalid_latencies(latencies):

    with pytest.raises(ValueError):
        calculate_latency_metrics(latencies)


def test_benchmark():

    optimizer, predictor = create_optimizer()

    report = optimizer.benchmark(
        ["A", "B", "A", "B", "A"]
    )

    assert report["total_requests"] == 5
    assert report["cache_hits"] == 3
    assert report["model_calls"] == 2
    assert report["cache_hit_rate"] == 0.6


def test_performance_comparison():

    optimizer, predictor = create_optimizer()

    report = optimizer.compare_performance(
        ["A", "B", "A", "B", "A"]
    )

    assert report["baseline"]["model_calls"] == 5
    assert report["optimized"]["model_calls"] == 2
    assert report["model_calls_saved"] == 3
    assert report["output_consistency"] == 1.0
    assert report["speedup"] > 0


def test_empty_benchmark():

    optimizer, predictor = create_optimizer()

    with pytest.raises(ValueError):
        optimizer.benchmark([])


@pytest.mark.parametrize("prompt", ["", " ", None, 123])
def test_invalid_prompt(prompt):

    optimizer, predictor = create_optimizer()

    with pytest.raises(ValueError):
        optimizer.predict(prompt)


def test_invalid_predictor():

    with pytest.raises(ValueError):

        PerformanceOptimizer(
            predictor=None,
            model_version="v1",
        )


def test_invalid_response():

    optimizer = PerformanceOptimizer(
        predictor=lambda prompt: None,
        model_version="v1",
    )

    with pytest.raises(ValueError):
        optimizer.predict("Hello")
