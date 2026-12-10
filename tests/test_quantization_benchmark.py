
import pytest
import torch

from torch import nn

from evalarena.optimization.quantization_benchmark import (
    get_model_size_mb,
    quantize_model,
    calculate_compression_ratio,
    calculate_size_reduction,
    benchmark_inference,
)


class TinyModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
        )

    def forward(self, x):
        return self.network(x)


def test_model_size():

    model = TinyModel()

    assert get_model_size_mb(model) > 0


def test_quantized_model_smaller():

    model = TinyModel()

    quantized = quantize_model(model)

    assert (
        get_model_size_mb(quantized)
        < get_model_size_mb(model)
    )


def test_quantization_preserves_original():

    model = TinyModel()

    original_size = get_model_size_mb(model)

    quantized = quantize_model(model)

    assert quantized is not model

    assert isinstance(
        model.network[0],
        nn.Linear,
    )

    assert get_model_size_mb(model) == original_size


def test_quantization_keeps_original_training_mode():
    model = TinyModel().train()
    quantized = quantize_model(model)

    assert model.training
    assert not quantized.training


def test_quantized_output_shape():

    model = TinyModel()

    quantized = quantize_model(model)

    inputs = torch.randn(1, 256)

    with torch.inference_mode():

        original_output = model(inputs)

        quantized_output = quantized(inputs)

    assert (
        original_output.shape
        == quantized_output.shape
    )


def test_quantized_output_similarity():

    torch.manual_seed(42)

    model = TinyModel()

    quantized = quantize_model(model)

    inputs = torch.randn(1, 256)

    with torch.inference_mode():

        original_output = model(inputs)

        quantized_output = quantized(inputs)

    similarity = torch.nn.functional.cosine_similarity(
        original_output,
        quantized_output,
    ).item()

    assert similarity > 0.95


def test_invalid_model():

    with pytest.raises(ValueError):
        quantize_model("Invalid model")


def test_compression_ratio():

    assert calculate_compression_ratio(
        400,
        100,
    ) == 4.0


def test_no_compression():

    assert calculate_compression_ratio(
        100,
        100,
    ) == 1.0


def test_size_reduction():

    assert calculate_size_reduction(
        400,
        100,
    ) == 75.0


def test_size_increase():

    assert calculate_size_reduction(
        100,
        120,
    ) == pytest.approx(-20.0)


@pytest.mark.parametrize(
    "original, quantized",
    [
        (0, 100),
        (100, 0),
        (-100, 50),
        (100, -50),
        (float("nan"), 50),
        (100, float("inf")),
    ],
)
def test_invalid_sizes(original, quantized):

    with pytest.raises(ValueError):

        calculate_compression_ratio(
            original,
            quantized,
        )


def test_benchmark_inference():

    model = TinyModel()

    inputs = {
        "x": torch.randn(1, 256),
    }

    result = benchmark_inference(
        model,
        inputs,
        runs=5,
        warmup=1,
    )

    assert result["runs"] == 5
    assert result["average_latency_ms"] > 0
    assert result["min_latency_ms"] > 0

    assert (
        result["max_latency_ms"]
        >= result["min_latency_ms"]
    )

    assert (
        result["min_latency_ms"]
        <= result["p95_latency_ms"]
        <= result["max_latency_ms"]
    )


def test_invalid_runs():

    with pytest.raises(ValueError):

        benchmark_inference(
            TinyModel(),
            {"x": torch.randn(1, 256)},
            runs=0,
        )


def test_invalid_warmup():

    with pytest.raises(ValueError):

        benchmark_inference(
            TinyModel(),
            {"x": torch.randn(1, 256)},
            warmup=-1,
        )
