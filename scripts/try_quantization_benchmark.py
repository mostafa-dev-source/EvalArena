
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from evalarena.optimization.quantization_benchmark import (
    benchmark_quantization,
    convert_conv1d_to_linear,
)


def main():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    model_name = "distilgpt2"

    print("Loading model...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name
    ).cpu().float().eval()

    benchmark_text = (
        "Artificial intelligence is transforming "
        "the way people develop software."
    )

    inputs = tokenizer(
        benchmark_text,
        return_tensors="pt",
    )

    print("Preparing model for quantization...")

    # Verify that conversion preserves model output.
    with torch.inference_mode():

        original_logits = model(
            **inputs
        ).logits

    model = convert_conv1d_to_linear(model)

    with torch.inference_mode():

        converted_logits = model(
            **inputs
        ).logits

    torch.testing.assert_close(
        original_logits,
        converted_logits,
        atol=1e-3,
        rtol=1e-3,
    )

    print("Conversion verified.")

    evaluation_texts = [
        "Python is a popular programming language.",
        "Machine learning models learn from data.",
        "Artificial intelligence is changing technology.",
        "Neural networks contain multiple layers.",
        "Model evaluation helps identify weaknesses.",
        "Quantization reduces model weight precision.",
        "Transformers use attention mechanisms.",
        "Engineers optimize models for deployment.",
    ]

    print("Running quantization benchmark...")

    report = benchmark_quantization(
        model=model,
        tokenizer=tokenizer,
        evaluation_texts=evaluation_texts,
        benchmark_text=benchmark_text,
        runs=10,
    )

    print("\n=== EvalArena Quantization Report ===\n")

    print("=== Model Size ===")

    print(
        f"Original: "
        f"{report['original_size_mb']:.2f} MiB"
    )

    print(
        f"Quantized: "
        f"{report['quantized_size_mb']:.2f} MiB"
    )

    print(
        f"Compression: "
        f"{report['compression_ratio']:.2f}x"
    )

    print(
        f"Size Reduction: "
        f"{report['size_reduction_percent']:.2f}%"
    )

    print("\n=== Model Quality ===")

    print(
        f"Original Perplexity: "
        f"{report['original_perplexity']:.4f}"
    )

    print(
        f"Quantized Perplexity: "
        f"{report['quantized_perplexity']:.4f}"
    )

    print(
        f"Perplexity Change: "
        f"{report['perplexity_change_percent']:.2f}%"
    )

    print(
        f"Output Similarity: "
        f"{report['cosine_similarity']:.4f}"
    )

    print(
        f"Token Agreement: "
        f"{report['token_agreement']:.2%}"
    )

    print(
        f"Mean Absolute Error: "
        f"{report['mean_absolute_error']:.4f}"
    )

    print("\n=== Performance ===")

    original = report["original_performance"]
    quantized = report["quantized_performance"]

    print(
        f"Original Latency: "
        f"{original['average_latency_ms']:.2f} ms"
    )

    print(
        f"Quantized Latency: "
        f"{quantized['average_latency_ms']:.2f} ms"
    )

    print(
        f"Original P95: "
        f"{original['p95_latency_ms']:.2f} ms"
    )

    print(
        f"Quantized P95: "
        f"{quantized['p95_latency_ms']:.2f} ms"
    )

    print(
        f"Speedup: "
        f"{report['speedup']:.2f}x"
    )

    print(
        f"Quantization Time: "
        f"{report['quantization_time_ms']:.2f} ms"
    )


if __name__ == "__main__":
    main()
