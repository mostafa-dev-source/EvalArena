# Runs a bounded CPU optimization benchmark and persists the measured results.

import argparse
import json
from pathlib import Path
from uuid import uuid4

from evalarena.agents.model_work import benchmark_iris_cache
from evalarena.database.services.experiment_service import (
    BenchmarkMeasurement, ExperimentMeasurements, ExperimentPersistenceService,
    ExperimentSpecification, MetricMeasurement,
)


def measure_cache() -> tuple[dict, ExperimentMeasurements]:
    report = benchmark_iris_cache()
    metrics = []
    for label in ("uncached", "cached"):
        measurements = report[label]
        metrics.extend([
            MetricMeasurement(name="latency_ms", value=measurements["average_latency_ms"], split=label, unit="ms"),
            MetricMeasurement(name="model_calls", value=measurements["model_calls"], split=label, unit="calls"),
        ])
    metrics.append(MetricMeasurement(
        name="cache_hit_rate", value=report["cached"]["cache_hit_rate"], split="cached", unit="ratio",
    ))
    return report, ExperimentMeasurements(metrics=metrics, details={"scope": report["scope"]})


def measure_quantization(checkpoint: Path, runs: int) -> tuple[dict, ExperimentMeasurements]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from evalarena.optimization.quantization_benchmark import benchmark_quantization, convert_conv1d_to_linear

    torch.set_num_threads(min(2, torch.get_num_threads()))
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).cpu().float().eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    convert_conv1d_to_linear(model)
    evaluation_text = "Model evaluation helps identify weaknesses."
    report = benchmark_quantization(model, tokenizer, [evaluation_text], evaluation_text, runs=runs)
    benchmarks = [
        BenchmarkMeasurement(
            benchmark_type=f"{variant}_inference", sample_count=runs, device="cpu",
            average_latency_ms=report[f"{variant}_performance"]["average_latency_ms"],
            p95_latency_ms=report[f"{variant}_performance"]["p95_latency_ms"],
        )
        for variant in ("original", "quantized")
    ]
    metrics = [
        MetricMeasurement(name=metric, value=report[f"{variant}_{field}"], split=variant, unit=unit)
        for variant in ("original", "quantized")
        for metric, field, unit in (("model_size", "size_mb", "MiB"), ("perplexity", "perplexity", None))
    ]
    metrics.append(MetricMeasurement(name="token_agreement", value=report["token_agreement"],
                                     split="comparison", unit="ratio"))
    return report, ExperimentMeasurements(metrics=metrics, benchmarks=benchmarks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["cache", "quantization"])
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/evalarena-gpt2"))
    parser.add_argument("--runs", type=int, choices=range(1, 31), default=3, metavar="1..30")
    arguments = parser.parse_args()
    is_cache = arguments.benchmark == "cache"
    specification = ExperimentSpecification(
        model_name="LogisticRegression" if is_cache else arguments.checkpoint.name,
        model_version="benchmark-" + uuid4().hex,
        framework="scikit-learn" if is_cache else "pytorch",
        experiment_type=f"{arguments.benchmark}_benchmark",
        parameters={"device": "cpu", **({} if is_cache else {"inference_runs": arguments.runs})},
    )
    operation = measure_cache if is_cache else lambda: measure_quantization(arguments.checkpoint, arguments.runs)
    experiment_id, report = ExperimentPersistenceService().execute(specification, operation)
    print(json.dumps({"experiment_id": experiment_id.hex, "measurements": report}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
