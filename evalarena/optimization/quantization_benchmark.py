
from copy import deepcopy
import io
import math
import time

import torch

from torch import nn


def get_model_size_mb(model):
    buffer = io.BytesIO()

    torch.save(model.state_dict(), buffer)

    size_bytes = buffer.getbuffer().nbytes

    return size_bytes / (1024 ** 2)


def quantize_model(model):
    """Create a CPU inference copy with dynamically quantized int8 linear layers."""
    if not isinstance(model, nn.Module):
        raise ValueError("Expected a PyTorch model.")

    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    quantized_model = deepcopy(model).cpu().eval()
    quantize_(
        quantized_model,
        Int8DynamicActivationInt8WeightConfig(version=2, set_inductor_config=False),
    )

    return quantized_model


def calculate_compression_ratio(
    original_size,
    quantized_size,
):
    if not math.isfinite(original_size):
        raise ValueError("Invalid original size.")

    if not math.isfinite(quantized_size):
        raise ValueError("Invalid quantized size.")

    if original_size <= 0 or quantized_size <= 0:
        raise ValueError("Model sizes must be positive.")

    return original_size / quantized_size


def calculate_size_reduction(
    original_size,
    quantized_size,
):
    calculate_compression_ratio(
        original_size,
        quantized_size,
    )

    return (
        original_size - quantized_size
    ) / original_size * 100


def benchmark_inference(
    model,
    inputs,
    runs=10,
    warmup=3,
):
    if runs <= 0:
        raise ValueError("Runs must be positive.")

    if warmup < 0:
        raise ValueError("Invalid warmup count.")

    model.eval()

    latencies = []

    with torch.inference_mode():

        # Warm up the model.
        for _ in range(warmup):
            model(**inputs)

        # Measure inference latency.
        for _ in range(runs):

            start = time.perf_counter()

            model(**inputs)

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed_ms)

    sorted_latencies = sorted(latencies)

    p95_index = math.ceil(
        0.95 * len(sorted_latencies)
    ) - 1

    return {
        "runs": runs,
        "average_latency_ms": (
            sum(latencies) / len(latencies)
        ),
        "min_latency_ms": min(latencies),
        "max_latency_ms": max(latencies),
        "p95_latency_ms": sorted_latencies[p95_index],
    }


def calculate_perplexity(model, tokenizer, texts):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.inference_mode():

        for text in texts:

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )

            input_ids = inputs["input_ids"]

            token_count = input_ids.shape[1] - 1

            if token_count <= 0:
                continue

            output = model(
                **inputs,
                labels=input_ids,
            )

            loss = output.loss.item()

            if not math.isfinite(loss):
                raise ValueError("Invalid model loss.")

            total_loss += loss * token_count

            total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("No valid evaluation tokens.")

    average_loss = total_loss / total_tokens

    return math.exp(average_loss)


def compare_outputs(original_model, quantized_model, inputs):
    original_model.eval()
    quantized_model.eval()

    with torch.inference_mode():

        original_logits = original_model(
            **inputs
        ).logits.float()

        quantized_logits = quantized_model(
            **inputs
        ).logits.float()

    if original_logits.shape != quantized_logits.shape:
        raise ValueError("Output shapes do not match.")

    similarity = torch.nn.functional.cosine_similarity(
        original_logits.reshape(-1),
        quantized_logits.reshape(-1),
        dim=0,
    ).item()

    original_predictions = original_logits.argmax(
        dim=-1
    )

    quantized_predictions = quantized_logits.argmax(
        dim=-1
    )

    agreement = (
        original_predictions == quantized_predictions
    ).float().mean().item()

    mean_absolute_error = (
        original_logits - quantized_logits
    ).abs().mean().item()

    return {
        "cosine_similarity": similarity,
        "token_agreement": agreement,
        "mean_absolute_error": mean_absolute_error,
    }


def benchmark_quantization(
    model,
    tokenizer,
    evaluation_texts,
    benchmark_text,
    runs=10,
):
    model = model.cpu().eval()

    original_size = get_model_size_mb(model)

    start = time.perf_counter()

    quantized_model = quantize_model(model)

    quantization_time = (
        time.perf_counter() - start
    ) * 1000

    quantized_size = get_model_size_mb(
        quantized_model
    )

    inputs = tokenizer(
        benchmark_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    original_performance = benchmark_inference(
        model,
        inputs,
        runs=runs,
    )

    quantized_performance = benchmark_inference(
        quantized_model,
        inputs,
        runs=runs,
    )

    # Materialize texts so both models use the same data.
    evaluation_texts = list(evaluation_texts)

    original_perplexity = calculate_perplexity(
        model,
        tokenizer,
        evaluation_texts,
    )

    quantized_perplexity = calculate_perplexity(
        quantized_model,
        tokenizer,
        evaluation_texts,
    )

    output_comparison = compare_outputs(
        model,
        quantized_model,
        inputs,
    )

    original_latency = original_performance[
        "average_latency_ms"
    ]

    quantized_latency = quantized_performance[
        "average_latency_ms"
    ]

    return {
        "original_size_mb": original_size,
        "quantized_size_mb": quantized_size,

        "compression_ratio": calculate_compression_ratio(
            original_size,
            quantized_size,
        ),

        "size_reduction_percent": calculate_size_reduction(
            original_size,
            quantized_size,
        ),

        "original_perplexity": original_perplexity,
        "quantized_perplexity": quantized_perplexity,

        "perplexity_change_percent": (
            quantized_perplexity - original_perplexity
        ) / original_perplexity * 100,

        "speedup": (
            original_latency / quantized_latency
        ),

        "quantization_time_ms": quantization_time,

        "original_performance": original_performance,
        "quantized_performance": quantized_performance,

        **output_comparison,
    }


from transformers.pytorch_utils import Conv1D


def convert_conv1d_to_linear(model):

    for name, child in list(model.named_children()):

        if isinstance(child, Conv1D):

            in_features = child.weight.shape[0]
            out_features = child.weight.shape[1]

            linear = nn.Linear(
                in_features,
                out_features,
                bias=child.bias is not None,
                device=child.weight.device,
                dtype=child.weight.dtype,
            )

            with torch.no_grad():

                linear.weight.copy_(
                    child.weight.T
                )

                if child.bias is not None:

                    linear.bias.copy_(
                        child.bias
                    )

            linear.train(child.training)

            setattr(model, name, linear)

        else:

            convert_conv1d_to_linear(child)

    return model
