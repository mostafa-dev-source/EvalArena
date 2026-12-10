
import hashlib
import json
import math
import time

from evalarena.optimization.response_cache import (
    ResponseCache,
)


def build_cache_key(prompt, model_version, settings):

    data = {
        "prompt": prompt,
        "model_version": model_version,
        "settings": settings,
    }

    serialized = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def calculate_latency_metrics(latencies):

    if not latencies:
        raise ValueError("No latency measurements.")

    if any(
        not math.isfinite(value) or value < 0
        for value in latencies
    ):
        raise ValueError("Invalid latency.")

    ordered = sorted(latencies)

    p50_index = math.ceil(len(ordered) * 0.50) - 1
    p95_index = math.ceil(len(ordered) * 0.95) - 1
    p99_index = math.ceil(len(ordered) * 0.99) - 1

    return {
        "average_latency_ms": (
            sum(ordered) / len(ordered)
        ),
        "min_latency_ms": ordered[0],
        "max_latency_ms": ordered[-1],
        "p50_latency_ms": ordered[p50_index],
        "p95_latency_ms": ordered[p95_index],
        "p99_latency_ms": ordered[p99_index],
    }


class PerformanceOptimizer:

    def __init__(
        self,
        predictor,
        model_version,
        cache=None,
    ):

        if not callable(predictor):
            raise ValueError("Invalid predictor.")

        if not isinstance(model_version, str):
            raise ValueError("Invalid model version.")

        if not model_version.strip():
            raise ValueError("Empty model version.")

        self.predictor = predictor
        self.model_version = model_version

        self.cache = (
            cache
            if cache is not None
            else ResponseCache()
        )

    def predict(
        self,
        prompt,
        settings=None,
        use_cache=True,
    ):

        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        settings = (
            {} if settings is None else dict(settings)
        )

        start = time.perf_counter()

        cache_hit = False
        response = None

        if use_cache:

            key = build_cache_key(
                prompt,
                self.model_version,
                settings,
            )

            response = self.cache.get(key)

            cache_hit = response is not None

        if not cache_hit:

            response = self.predictor(
                prompt,
                **settings,
            )

            if not isinstance(response, str):
                raise ValueError(
                    "Predictor must return a string."
                )

            if use_cache:
                self.cache.set(key, response)

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "prompt": prompt,
            "response": response,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
        }

    def benchmark(
        self,
        prompts,
        settings=None,
        use_cache=True,
    ):

        prompts = list(prompts)

        if not prompts:
            raise ValueError("No prompts provided.")

        start = time.perf_counter()

        results = [
            self.predict(
                prompt,
                settings=settings,
                use_cache=use_cache,
            )
            for prompt in prompts
        ]

        elapsed = time.perf_counter() - start

        latencies = [
            result["latency_ms"]
            for result in results
        ]

        hits = sum(
            result["cache_hit"]
            for result in results
        )

        return {
            "total_requests": len(results),
            "cache_hits": hits,
            "model_calls": len(results) - hits,
            "cache_hit_rate": hits / len(results),
            "total_time_ms": elapsed * 1000,
            "requests_per_second": (
                len(results) / max(elapsed, 1e-12)
            ),
            "results": results,
            **calculate_latency_metrics(latencies),
        }

    def compare_performance(
        self,
        prompts,
        settings=None,
    ):

        prompts = list(prompts)

        self.cache.clear()

        baseline = self.benchmark(
            prompts,
            settings=settings,
            use_cache=False,
        )

        self.cache.clear()

        optimized = self.benchmark(
            prompts,
            settings=settings,
            use_cache=True,
        )

        baseline_time = baseline["total_time_ms"]
        optimized_time = optimized["total_time_ms"]

        matching_outputs = sum(
            first["response"] == second["response"]

            for first, second in zip(
                baseline["results"],
                optimized["results"],
            )
        )

        return {
            "baseline": baseline,
            "optimized": optimized,

            "speedup": (
                baseline_time
                / max(optimized_time, 1e-12)
            ),

            "latency_reduction_percent": (
                (baseline_time - optimized_time)
                / max(baseline_time, 1e-12)
                * 100
            ),

            "model_calls_saved": (
                baseline["model_calls"]
                - optimized["model_calls"]
            ),

            "output_consistency": (
                matching_outputs / len(prompts)
            ),

            "cache_stats": self.cache.get_stats(),
        }



def benchmark_batching(model, tokenizer, prompts):

    import torch

    prompts = list(prompts)

    if not prompts:
        raise ValueError("No prompts provided.")

    model.eval()

    device = next(model.parameters()).device

    if device.type != "cpu":
        raise ValueError(
            "This benchmark supports CPU models."
        )

    if tokenizer.pad_token_id is None:

        if tokenizer.eos_token_id is None:
            raise ValueError("No padding token available.")

        tokenizer.pad_token = tokenizer.eos_token

    individual_inputs = [
        tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        for prompt in prompts
    ]

    batch_inputs = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    with torch.inference_mode():

        # Warm up both execution paths.
        model(**individual_inputs[0])
        model(**batch_inputs)

        start = time.perf_counter()

        for inputs in individual_inputs:
            model(**inputs)

        sequential_time = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        model(**batch_inputs)

        batch_time = (
            time.perf_counter() - start
        ) * 1000

    return {
        "batch_size": len(prompts),
        "sequential_time_ms": sequential_time,
        "batch_time_ms": batch_time,
        "speedup": (
            sequential_time / max(batch_time, 1e-12)
        ),
        "sequential_throughput": (
            len(prompts) * 1000
            / max(sequential_time, 1e-12)
        ),
        "batch_throughput": (
            len(prompts) * 1000
            / max(batch_time, 1e-12)
        ),
    }


def benchmark_cpu_threads(
    model,
    inputs,
    thread_counts=(1, 2, 4, 8),
    runs=5,
):

    import torch

    if type(runs) is not int or runs <= 0:
        raise ValueError("Invalid run count.")

    thread_counts = list(thread_counts)

    if not thread_counts:
        raise ValueError("No thread counts.")

    if any(
        type(count) is not int or count <= 0
        for count in thread_counts
    ):
        raise ValueError("Invalid thread count.")

    if any(
        parameter.device.type != "cpu"
        for parameter in model.parameters()
    ):
        raise ValueError("CPU model required.")

    original_threads = torch.get_num_threads()

    results = []

    model.eval()

    try:

        for threads in thread_counts:

            torch.set_num_threads(threads)

            latencies = []

            with torch.inference_mode():

                for _ in range(3):
                    model(**inputs)

                for _ in range(runs):

                    start = time.perf_counter()

                    model(**inputs)

                    latencies.append(
                        (time.perf_counter() - start)
                        * 1000
                    )

            results.append({
                "threads": threads,
                **calculate_latency_metrics(latencies),
            })

    finally:

        torch.set_num_threads(original_threads)

    return sorted(
        results,
        key=lambda result: result["average_latency_ms"],
    )
