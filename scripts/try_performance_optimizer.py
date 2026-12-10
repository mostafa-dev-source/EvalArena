
import ollama

from evalarena.optimization.response_cache import (
    ResponseCache,
)

from evalarena.optimization.performance_optimizer import (
    PerformanceOptimizer,
)


MODEL_NAME = "qwen2.5:3b"


def ollama_predictor(prompt, **settings):

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        options=settings,
        keep_alive="10m",
    )

    return response["message"]["content"]


def main():

    settings = {
        "temperature": 0,
        "num_predict": 64,
        "seed": 42,
    }

    print("Warming up model...")

    ollama_predictor(
        "Say hello.",
        **settings,
    )

    cache = ResponseCache(
        max_size=100,
        ttl=3600,
    )

    optimizer = PerformanceOptimizer(
        predictor=ollama_predictor,
        model_version=MODEL_NAME,
        cache=cache,
    )

    prompts = [
        "Explain machine learning in one sentence.",
        "What is overfitting?",
        "What is quantization?",
        "Explain machine learning in one sentence.",
        "What is overfitting?",
        "What is quantization?",
        "Explain machine learning in one sentence.",
        "What is overfitting?",
        "What is quantization?",
        "What is overfitting?",
    ]

    print("Running performance benchmark...")

    report = optimizer.compare_performance(
        prompts,
        settings=settings,
    )

    baseline = report["baseline"]
    optimized = report["optimized"]

    print("\n=== EvalArena Optimization Report ===")

    print("\n=== Baseline ===")

    print(
        f"Model Calls: "
        f"{baseline['model_calls']}"
    )

    print(
        f"Total Time: "
        f"{baseline['total_time_ms']:.2f} ms"
    )

    print(
        f"Average Latency: "
        f"{baseline['average_latency_ms']:.2f} ms"
    )

    print(
        f"P95 Latency: "
        f"{baseline['p95_latency_ms']:.2f} ms"
    )

    print("\n=== Optimized ===")

    print(
        f"Model Calls: "
        f"{optimized['model_calls']}"
    )

    print(
        f"Cache Hits: "
        f"{optimized['cache_hits']}"
    )

    print(
        f"Cache Hit Rate: "
        f"{optimized['cache_hit_rate']:.2%}"
    )

    print(
        f"Total Time: "
        f"{optimized['total_time_ms']:.2f} ms"
    )

    print(
        f"Average Latency: "
        f"{optimized['average_latency_ms']:.2f} ms"
    )

    print(
        f"P95 Latency: "
        f"{optimized['p95_latency_ms']:.2f} ms"
    )

    print("\n=== Improvements ===")

    print(
        f"Speedup: "
        f"{report['speedup']:.2f}x"
    )

    print(
        f"Latency Reduction: "
        f"{report['latency_reduction_percent']:.2f}%"
    )

    print(
        f"Model Calls Saved: "
        f"{report['model_calls_saved']}"
    )

    print(
        f"Output Consistency: "
        f"{report['output_consistency']:.2%}"
    )

    print(
        f"Baseline Throughput: "
        f"{baseline['requests_per_second']:.2f} req/s"
    )

    print(
        f"Optimized Throughput: "
        f"{optimized['requests_per_second']:.2f} req/s"
    )

    print("\n=== Request Analysis ===")

    for result in optimized["results"]:

        status = (
            "CACHE HIT"
            if result["cache_hit"]
            else "MODEL INFERENCE"
        )

        print(
            f"{status} | "
            f"{result['latency_ms']:.2f} ms | "
            f"{result['prompt']}"
        )


if __name__ == "__main__":
    main()
