# Builds a Markdown summary from saved benchmark measurements.

import argparse
import json
from pathlib import Path

from evalarena.scalability.bottleneck_detector import detect


def render(data: list[dict]) -> str:
    lines = [
        "# Authenticated load results",
        "",
        "| Users | Min active | Unique requesters | Seconds | Requests | Failures | HTTP 429 | Avg ms | P95 ms | P99 ms | Req/s |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in sorted(data, key=lambda item: item["requested_users"]):
        total = run["total"]
        lines.append(
            f"| {run['requested_users']} | {run['min_active_users']} | {run['distinct_requesting_users']} "
            f"| {run['steady_seconds']:.2f} | {total['requests']} | {total['failures']} "
            f"| {run['response_codes'].get('429', 0)} | {total['average_ms']:.1f} | {total['p95_ms']} "
            f"| {total['p99_ms']} | {total['requests_per_second']:.2f} |"
        )
    lines.extend(["", "## Signals", ""])
    findings = detect(data)
    lines.extend(f"- At {item['users']} users, {item['kind'].replace('_', ' ')}." for item in findings)
    if not findings:
        lines.append("All measured signals stayed within the configured thresholds.")
    lines.extend(
        ["", "The measurements describe the configured read mix against the synthetic fixture."]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in args.directory.glob("users_*.json")]
    if not rows:
        parser.error("The input directory contains no authenticated benchmark results.")
    with (args.directory / "summary.md").open("x", encoding="utf-8") as target:
        target.write(render(rows))
