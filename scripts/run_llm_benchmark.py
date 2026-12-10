
import gc
import json

from pathlib import Path

from datetime import datetime, timezone

from evalarena.data.language_dataset import (
    load_language_texts,
)

from evalarena.llm.pretrained_model import (
    PretrainedLanguageModel,
)

from evalarena.benchmarking.llm_benchmark import (
    LLMBenchmark,
    compare_llm_results,
)


def main():

    print("=== EvalArena LLM Benchmark ===")

    checkpoint = Path(
        "checkpoints/evalarena-gpt2"
    )

    # Check that fine-tuning has been completed.
    if not (checkpoint / "config.json").exists():

        raise FileNotFoundError(
            "Fine-tuned model not found. "
            "Run scripts.run_fine_tuning first."
        )

    # Load unseen benchmark examples.
    texts = load_language_texts(
        "datasets/evalarena_benchmark.json"
    )

    prompt = "EvalArena is"

    model_names = [
        "distilbert/distilgpt2",
        str(checkpoint),
    ]

    results = []

    # Benchmark one model at a time.
    for model_name in model_names:

        print("\nLoading:", model_name)

        pretrained = PretrainedLanguageModel(
            model_name=model_name,
            device="cpu",
        )

        pretrained.load()

        benchmark = LLMBenchmark(pretrained)

        print("Running benchmark...")

        result = benchmark.run_benchmark(
            texts=texts,
            prompt=prompt,
            inference_runs=10,
            generation_runs=3,
            max_new_tokens=20,
            max_length=64,
        )

        results.append(result)

        # Release the model before loading another.
        del benchmark
        del pretrained

        gc.collect()

    # Compare all model results.
    comparison = compare_llm_results(results)

    print("\n=== Model Performance ===")

    for result in results:

        print("\nModel:", result["model"])

        print(
            "Loss:",
            f'{result["quality"]["loss"]:.4f}',
        )

        print(
            "Perplexity:",
            f'{result["quality"]["perplexity"]:.4f}',
        )

        print(
            "Mean latency:",
            f'{result["inference"]["mean"] * 1000:.2f} ms',
        )

        print(
            "P95 latency:",
            f'{result["inference"]["p95"] * 1000:.2f} ms',
        )

        print(
            "Generation speed:",
            f'{result["generation"]["tokens_per_second"]:.2f} tokens/s',
        )

        print(
            "Parameters:",
            f'{result["memory"]["parameters"]:,}',
        )

        print(
            "Parameter memory:",
            f'{result["memory"]["parameter_memory_mb"]:.2f} MiB',
        )

    # Display metric winners.
    print("\n=== Benchmark Winners ===")

    for metric, winner in comparison["winners"].items():

        print(
            f"{metric}: "
            f'{", ".join(winner["models"])}'
        )

    # Display model quality ranking.
    print("\n=== Quality Leaderboard ===")

    for position, name in enumerate(
        comparison["quality_ranking"],
        start=1,
    ):

        print(f"{position}. {name}")

    # Create a benchmark report directory.
    output_directory = Path("reports")

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Create a unique report filename.
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_file = (
        output_directory
        / f"llm_benchmark_{timestamp}.json"
    )

    # Save benchmark results.
    with output_file.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4,
        )

    print("\nBenchmark report saved:", output_file)


if __name__ == "__main__":
    main()
