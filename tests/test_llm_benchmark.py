
import math

import pytest
import torch

from unittest.mock import MagicMock

from transformers import GPT2Config, GPT2LMHeadModel

from evalarena.benchmarking.llm_benchmark import (
    LLMBenchmark,
    calculate_latency_statistics,
    compare_llm_results,
)


# Create a small language model.
@pytest.fixture
def pretrained():

    torch.manual_seed(42)

    config = GPT2Config(
        vocab_size=20,
        n_positions=32,
        n_embd=16,
        n_layer=1,
        n_head=4,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )

    wrapper = MagicMock()

    wrapper.model = GPT2LMHeadModel(config)
    wrapper.model_name = "tiny-gpt2"
    wrapper.device = torch.device("cpu")

    wrapper.is_loaded.return_value = True

    wrapper.encode.side_effect = (
        lambda text: torch.tensor([[2, 3, 4]])
    )

    wrapper.tokenizer.pad_token_id = 0
    wrapper.tokenizer.eos_token_id = 1

    # Return a fresh list for every call.
    wrapper.tokenizer.encode.side_effect = (
        lambda *args, **kwargs: [2, 3, 4]
    )

    wrapper.tokenizer.decode.side_effect = (
        lambda ids, **kwargs:
        " ".join(str(token) for token in ids)
    )

    return wrapper


@pytest.fixture
def benchmark(pretrained):

    return LLMBenchmark(pretrained)


@pytest.fixture
def texts():

    return [
        "EvalArena evaluates models.",
        "AI learns from data.",
    ]


# Check mean latency.
def test_mean_latency():

    result = calculate_latency_statistics(
        [1, 2, 3, 4, 5]
    )

    assert result["mean"] == 3


# Check median latency.
def test_median_latency():

    result = calculate_latency_statistics(
        [1, 2, 3, 4, 5]
    )

    assert result["median"] == 3


# Check P95 latency.
def test_p95_latency():

    result = calculate_latency_statistics(
        list(range(1, 21))
    )

    assert result["p95"] == 19


# Check minimum and maximum latency.
def test_min_max_latency():

    result = calculate_latency_statistics(
        [3, 1, 5, 2]
    )

    assert result["min"] == 1
    assert result["max"] == 5


# Check standard deviation.
def test_standard_deviation():

    result = calculate_latency_statistics(
        [2, 2, 2]
    )

    assert result["std"] == 0


# Check a single measurement.
def test_single_measurement():

    result = calculate_latency_statistics([2])

    assert result["mean"] == 2
    assert result["p95"] == 2
    assert result["std"] == 0


# Check empty measurements.
def test_empty_measurements():

    with pytest.raises(ValueError):
        calculate_latency_statistics([])


# Check invalid measurements.
@pytest.mark.parametrize(
    "values",
    [
        [-1],
        [float("inf")],
        [float("nan")],
    ],
)
def test_invalid_measurements(values):

    with pytest.raises(ValueError):
        calculate_latency_statistics(values)


# Check benchmark creation.
def test_creation(benchmark):

    assert isinstance(benchmark, LLMBenchmark)


# Check unloaded models.
def test_unloaded_model():

    wrapper = MagicMock()

    wrapper.is_loaded.return_value = False

    with pytest.raises(RuntimeError):
        LLMBenchmark(wrapper)


# Check parameter count.
def test_parameter_count(benchmark):

    result = benchmark.get_memory_info()

    expected = sum(
        parameter.numel()
        for parameter in benchmark.model.parameters()
    )

    assert result["parameters"] == expected


# Check parameter memory.
def test_parameter_memory(benchmark):

    result = benchmark.get_memory_info()

    expected = sum(
        parameter.numel() * parameter.element_size()
        for parameter in benchmark.model.parameters()
    ) / (1024 ** 2)

    assert result["parameter_memory_mb"] == pytest.approx(
        expected
    )


# Check device information.
def test_device(benchmark):

    result = benchmark.get_memory_info()

    assert result["device"] == "cpu"


# Check inference benchmarking.
def test_inference(benchmark):

    result = benchmark.benchmark_inference(
        "Hello",
        runs=3,
        warmup_runs=1,
    )

    assert result["mean"] > 0
    assert result["p95"] > 0
    assert result["runs"] == 3
    assert result["warmup_runs"] == 1


# Check input token count.
def test_input_tokens(benchmark):

    result = benchmark.benchmark_inference(
        "Hello",
        runs=2,
    )

    assert result["input_tokens"] == 3


# Check inference evaluation mode.
def test_inference_eval_mode(benchmark):

    benchmark.model.train()

    benchmark.benchmark_inference(
        "Hello",
        runs=2,
    )

    assert not benchmark.model.training


# Check latency ordering.
def test_latency_order(benchmark):

    result = benchmark.benchmark_inference(
        "Hello",
        runs=3,
    )

    assert (
        result["min"]
        <= result["median"]
        <= result["max"]
    )

    assert (
        result["min"]
        <= result["mean"]
        <= result["max"]
    )


# Check invalid inference runs.
@pytest.mark.parametrize("runs", [0, -1, 1.5])
def test_invalid_inference_runs(benchmark, runs):

    with pytest.raises(ValueError):

        benchmark.benchmark_inference(
            "Hello",
            runs=runs,
        )


# Check invalid warmup runs.
@pytest.mark.parametrize("runs", [-1, 1.5])
def test_invalid_warmup(benchmark, runs):

    with pytest.raises(ValueError):

        benchmark.benchmark_inference(
            "Hello",
            warmup_runs=runs,
        )


# Check generation benchmarking.
def test_generation(benchmark):

    result = benchmark.benchmark_generation(
        "Hello",
        max_new_tokens=3,
        runs=2,
        warmup_runs=0,
    )

    assert result["runs"] == 2
    assert result["mean_generation_time"] > 0
    assert result["tokens_per_second"] > 0


# Check generated token count.
def test_generation_token_count(benchmark):

    result = benchmark.benchmark_generation(
        "Hello",
        max_new_tokens=3,
        runs=2,
        warmup_runs=0,
    )

    assert 2 <= result["total_generated_tokens"] <= 6


# Check generation strategy.
def test_generation_strategy(benchmark):

    result = benchmark.benchmark_generation(
        "Hello",
        max_new_tokens=3,
        runs=1,
        warmup_runs=0,
        strategy="greedy",
    )

    assert result["strategy"] == "greedy"


# Check invalid generation runs.
@pytest.mark.parametrize("runs", [0, -1, 1.5])
def test_invalid_generation_runs(benchmark, runs):

    with pytest.raises(ValueError):

        benchmark.benchmark_generation(
            "Hello",
            runs=runs,
        )


# Check quality evaluation.
def test_quality(benchmark, texts):

    result = benchmark.benchmark_quality(
        texts,
        max_length=8,
    )

    assert math.isfinite(result["loss"])
    assert result["loss"] >= 0
    assert result["perplexity"] >= 1


# Check perplexity calculation.
def test_perplexity(benchmark, texts):

    result = benchmark.benchmark_quality(
        texts,
        max_length=8,
    )

    assert result["perplexity"] == pytest.approx(
        math.exp(result["loss"])
    )


# Check evaluation token count.
def test_quality_tokens(benchmark, texts):

    result = benchmark.benchmark_quality(
        texts,
        max_length=8,
    )

    assert result["evaluated_tokens"] == 6


# Check empty benchmark dataset.
def test_empty_dataset(benchmark):

    with pytest.raises(ValueError):

        benchmark.benchmark_quality(
            [],
            max_length=8,
        )


# Check context length.
def test_context_length(benchmark, texts):

    with pytest.raises(ValueError):

        benchmark.benchmark_quality(
            texts,
            max_length=64,
        )


# Check complete benchmark.
def test_full_benchmark(benchmark, texts):

    result = benchmark.run_benchmark(
        texts=texts,
        prompt="Hello",
        inference_runs=2,
        generation_runs=1,
        max_new_tokens=3,
        max_length=8,
    )

    assert result["model"] == "tiny-gpt2"

    assert "quality" in result
    assert "inference" in result
    assert "generation" in result
    assert "memory" in result


# Create simulated benchmark results.
@pytest.fixture
def comparison_results():

    return [
        {
            "model": "original",
            "quality": {
                "loss": 4.0,
                "perplexity": math.exp(4.0),
            },
            "inference": {
                "mean": 0.1,
                "p95": 0.15,
            },
            "generation": {
                "tokens_per_second": 12.0,
            },
            "memory": {
                "parameter_memory_mb": 312.0,
            },
        },
        {
            "model": "fine-tuned",
            "quality": {
                "loss": 2.0,
                "perplexity": math.exp(2.0),
            },
            "inference": {
                "mean": 0.12,
                "p95": 0.18,
            },
            "generation": {
                "tokens_per_second": 10.0,
            },
            "memory": {
                "parameter_memory_mb": 312.0,
            },
        },
    ]


# Check model comparison.
def test_compare_models(comparison_results):

    result = compare_llm_results(
        comparison_results
    )

    assert result["total_models"] == 2


# Check quality ranking.
def test_quality_ranking(comparison_results):

    result = compare_llm_results(
        comparison_results
    )

    assert result["quality_ranking"] == [
        "fine-tuned",
        "original",
    ]


# Check loss winner.
def test_loss_winner(comparison_results):

    result = compare_llm_results(
        comparison_results
    )

    assert result["winners"]["loss"]["models"] == [
        "fine-tuned"
    ]


# Check perplexity winner.
def test_perplexity_winner(comparison_results):

    result = compare_llm_results(
        comparison_results
    )

    assert result["winners"]["perplexity"]["models"] == [
        "fine-tuned"
    ]


# Check latency winner.
def test_latency_winner(comparison_results):

    result = compare_llm_results(
        comparison_results
    )

    assert result["winners"]["mean_latency"]["models"] == [
        "original"
    ]


# Check generation speed winner.
def test_speed_winner(comparison_results):

    result = compare_llm_results(
        comparison_results
    )

    assert result["winners"]["generation_speed"]["models"] == [
        "original"
    ]


# Check tied memory usage.
def test_memory_tie(comparison_results):

    result = compare_llm_results(
        comparison_results
    )

    assert result["winners"]["parameter_memory"]["models"] == [
        "original",
        "fine-tuned",
    ]


# Check insufficient models.
def test_insufficient_models(comparison_results):

    with pytest.raises(ValueError):

        compare_llm_results(
            comparison_results[:1]
        )
