# Summarizes workloads without averaging endpoint percentiles together.

from collections.abc import Sequence
from math import ceil


def percentile(samples: Sequence[float], fraction: float) -> float:
    if not samples or not 0 < fraction <= 1:
        raise ValueError("A percentile requires samples and a fraction in (0, 1].")
    return sorted(samples)[ceil(len(samples) * fraction) - 1]


def latency_summary(samples_ms: Sequence[float]) -> dict[str, float]:
    if not samples_ms:
        raise ValueError("A latency summary requires at least one measurement.")
    return {
        "average_ms": sum(samples_ms) / len(samples_ms),
        "p50_ms": percentile(samples_ms, 0.50),
        "p95_ms": percentile(samples_ms, 0.95),
        "p99_ms": percentile(samples_ms, 0.99),
    }
