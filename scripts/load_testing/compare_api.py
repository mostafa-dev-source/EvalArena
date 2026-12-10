# Pairs baseline and optimized HTTP measurements against the same disposable data.

import argparse
import json
import time
from pathlib import Path
from tempfile import mkdtemp

from scripts.load_testing.authentication_manager import prepare_sessions
from scripts.load_testing.multi_user_load import measure, write_results
from scripts.load_testing.target import load_target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--baseline-pid", type=int, required=True)
    parser.add_argument("--optimized-pid", type=int, required=True)
    args = parser.parse_args()
    target = load_target()
    if len(target.urls) != 2 or not 20 <= args.duration <= 35:
        parser.error("Use the two-listener disposable replica and 20-35 second stages.")
    counts = (10, 25, 50, 100)
    spawn_rate = 20
    budget = 2 * sum(args.duration + users / spawn_rate for users in counts) + 35
    prep_started = time.monotonic()
    accounts = prepare_sessions(max(counts), minimum_seconds=budget)
    destination = Path(mkdtemp(prefix="api-paired-", dir="reports/scalability"))
    optimized_url, baseline_url = target.urls
    variants = {
        "baseline": (baseline_url, args.baseline_pid),
        "optimized": (optimized_url, args.optimized_pid),
    }
    for name in variants:
        (destination / name).mkdir()
    (destination / "protocol.json").write_text(
        json.dumps(
            {
                "auth_preparation_seconds": round(time.monotonic() - prep_started, 3),
                "database": target.database,
                "duration_seconds": args.duration,
                "spawn_rate": spawn_rate,
                "api_urls": {name: item[0] for name, item in variants.items()},
                "stage_order": ["baseline then optimized", "optimized then baseline"] * 2,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    success = True
    for index, count in enumerate(counts):
        order = tuple(variants) if index % 2 == 0 else tuple(reversed(variants))
        for name in order:
            url, pid = variants[name]
            result = measure(accounts[:count], args.duration, spawn_rate, (pid,), base_url=url)
            write_results(destination / name, result)
            success &= (
                result["distinct_requesting_users"] == count
                and result["min_active_users"] == count
                and result["total"]["failures"] == 0
                and not result["expired_users"]
            )
            print(
                json.dumps(
                    {
                        "variant": name,
                        "users": count,
                        "active": result["min_active_users"],
                        "response_codes": result["response_codes"],
                        **result["total"],
                    }
                ),
                flush=True,
            )
    print(destination, flush=True)
    raise SystemExit(not success)


if __name__ == "__main__":
    main()
