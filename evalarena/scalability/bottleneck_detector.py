# Flags measurements that warrant investigation without assigning unproven causes.

from collections.abc import Sequence
from itertools import pairwise


def detect(runs: Sequence[dict]) -> list[dict]:
    findings = []
    ordered = sorted(runs, key=lambda run: run["requested_users"])
    for previous, current in pairwise(ordered):
        old, new = previous["total"], current["total"]
        users = current["requested_users"]
        if min(old["requests"], new["requests"]) >= 50 and old["p95_ms"] > 0:
            ratio = new["p95_ms"] / old["p95_ms"]
            if ratio >= 1.5:
                findings.append(
                    {"users": users, "kind": "latency_increase", "p95_ratio": round(ratio, 3)}
                )
    for current in ordered:
        users = current["requested_users"]
        if current["min_active_users"] < users or current["distinct_requesting_users"] < users:
            findings.append({"users": users, "kind": "incomplete_concurrency"})
        codes = current["response_codes"]
        throttled = int(codes.get("429", codes.get(429, 0)))
        if throttled:
            findings.append({"users": users, "kind": "rate_limited", "requests": throttled})
        failures = current["total"]["failures"] - throttled
        if failures > 0:
            findings.append({"users": users, "kind": "non_rate_limit_failures", "requests": failures})
        samples = current["resources"]
        if samples and sum(row["host_cpu_percent"] >= 85 for row in samples) / len(samples) >= 0.5:
            findings.append({"users": users, "kind": "sustained_host_cpu_utilization"})
    return findings
