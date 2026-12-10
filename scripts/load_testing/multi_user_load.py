# Runs one or more Locust steady-state tests after all sessions have been prepared.

import argparse
import csv
import json
import random
import time
from collections import Counter, deque
from pathlib import Path
from tempfile import mkdtemp

import gevent
from locust import HttpUser, between, task
from locust.env import Environment
from locust.exception import StopUser

from evalarena.scalability.resource_monitor import ResourceMonitor
from scripts.load_testing.authentication_manager import (
    API,
    BASE_URL,
    Account,
    prepare_sessions,
    response_items,
)
from scripts.load_testing.target import load_target


class MultiUserEvalArena(HttpUser):
    host = BASE_URL
    wait_time = between(1, 3)

    def on_start(self):
        try:
            self.account = self.environment.available.popleft()
        except IndexError:
            self.environment.initialization_failures += 1
            raise StopUser() from None
        self.environment.active.add(self.account.user_id)
        self.client.trust_env = False
        self.client.headers.update(self.account.headers)

    def on_stop(self):
        if hasattr(self, "account"):
            self.environment.active.discard(self.account.user_id)
            self.environment.available.append(self.account)

    def context(self):
        return {"account": self.account.user_id}

    def _read(self, endpoint, *, params=None, shape="page"):
        if self.account.expires <= time.time():
            self.environment.expired_users += 1
            raise StopUser()
        retry_after = 0
        with self.client.get(
            f"{API}/{endpoint}",
            name=f"{API}/{endpoint}",
            params=params,
            catch_response=True,
            timeout=15,
            allow_redirects=False,
        ) as response:
            if response.status_code == 429:
                response.failure("HTTP 429")
                try:
                    retry_after = max(1, int(response.headers.get("Retry-After", "60")))
                except ValueError:
                    retry_after = 60
            elif response.status_code == 0:
                # Preserve the transport failure category.
                error = getattr(response, "error", None)
                category = type(error).__name__ if error else "UnknownTransportError"
                response.failure(f"Transport error: {category}")
            elif response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            else:
                try:
                    payload = response.json()
                    if shape == "list":
                        valid = isinstance(payload, list) and bool(payload)
                    elif shape == "identity":
                        valid = payload["id"] == self.account.user_id
                    elif shape == "experiments":
                        valid = bool(response_items({"items": payload["experiments"]}))
                    else:
                        valid = bool(response_items(payload))
                    if not valid:
                        response.failure("Unexpected or empty API response")
                except (ValueError, KeyError, TypeError):
                    response.failure("Invalid API response schema")
        if retry_after:
            gevent.sleep(retry_after)

    @task(3)
    def models(self):
        self._read("models/catalog")

    @task(3)
    def experiments(self):
        self._read("experiments", shape="experiments")

    @task(2)
    def datasets(self):
        self._read("datasets")

    @task(2)
    def jobs(self):
        self._read("jobs")

    @task
    def leaderboards(self):
        self._read("leaderboards", params=self.account.leaderboard_params, shape="list")

    @task
    def profile(self):
        self._read("auth/me", shape="identity")


def _stats(entry, elapsed):
    return {
        "endpoint": entry.name,
        "requests": entry.num_requests,
        "failures": entry.num_failures,
        "average_ms": entry.avg_response_time,
        "p50_ms": entry.get_response_time_percentile(0.50),
        "p95_ms": entry.get_response_time_percentile(0.95),
        "p99_ms": entry.get_response_time_percentile(0.99),
        "requests_per_second": entry.num_requests / elapsed,
    }


def measure(
    accounts: list[Account],
    duration: float,
    spawn_rate: float,
    pids=(),
    user_class=MultiUserEvalArena,
    *,
    base_url: str | None = None,
):
    random.seed(42)
    env = Environment(user_classes=[user_class], host=load_target().api_url(base_url))
    runner = env.create_local_runner()
    env.available = deque(accounts)
    env.active = set()
    env.initialization_failures = 0
    env.expired_users = 0
    observed = set()
    codes = Counter()
    failure_details = Counter()
    monitored = []
    measuring = False

    @env.events.request.add_listener
    def record(response, context, name, exception=None, **_):
        if measuring:
            codes[response.status_code if response is not None else 0] += 1
            observed.add(context["account"])
            if exception is not None:
                error = getattr(response, "error", None)
                category = type(error or exception).__name__
                failure_details[(name, category)] += 1

    try:
        runner.start(len(accounts), spawn_rate=spawn_rate)
        ramp_started = time.monotonic()
        deadline = ramp_started + len(accounts) / spawn_rate + 15
        while (
            runner.user_count != len(accounts) or len(env.active) != len(accounts)
        ) and time.monotonic() < deadline:
            if env.initialization_failures:
                break
            gevent.sleep(0.05)
        if len(env.active) != len(accounts):
            raise RuntimeError(f"Only {len(env.active)}/{len(accounts)} users initialized.")

        ramp = time.monotonic() - ramp_started
        env.stats.reset_all()
        monitor = ResourceMonitor(pids)
        measuring = True
        started = time.monotonic()
        while True:
            monitored.append({**monitor.sample(), "active_users": len(env.active)})
            left = started + duration - time.monotonic()
            if left <= 0:
                break
            gevent.sleep(min(left, 1))
        measuring = False
        elapsed = time.monotonic() - started
        total = _stats(env.stats.total, elapsed)
        return {
            "requested_users": len(accounts),
            "distinct_requesting_users": len(observed),
            "min_active_users": min(sample["active_users"] for sample in monitored),
            "max_active_users": max(sample["active_users"] for sample in monitored),
            "steady_seconds": round(elapsed, 3),
            "ramp_seconds": round(ramp, 3),
            "initialization_failures": env.initialization_failures,
            "expired_users": env.expired_users,
            "response_codes": dict(codes),
            "failure_details": [
                {
                    "endpoint": endpoint,
                    "exception_type": category,
                    "count": count,
                }
                for (endpoint, category), count
                in sorted(failure_details.items())
            ],
            "total": total,
            "endpoints": [
                _stats(entry, elapsed)
                for entry in sorted(env.stats.entries.values(), key=lambda e: e.name)
            ],
            "resources": monitored,
        }
    finally:
        runner.quit()


def write_results(directory: Path, result: dict) -> None:
    users = result["requested_users"]
    (directory / f"users_{users}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (directory / f"users_{users}.csv").open("w", encoding="utf-8", newline="") as target:
        csv_writer = csv.DictWriter(target, fieldnames=list(result["total"]))
        csv_writer.writeheader()
        csv_writer.writerows([*result["endpoints"], result["total"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, nargs="+", default=[10])
    parser.add_argument("--spawn-rate", type=float, default=2)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--pid", action="append", type=int, default=[])
    args = parser.parse_args()
    if (
        not all(1 <= count <= 100 for count in args.users)
        or len(set(args.users)) != len(args.users)
        or not 0 < args.spawn_rate <= 20
        or not 1 <= args.duration <= 300
    ):
        parser.error(
            "Use distinct user counts of 1 to 100, a positive spawn rate up to 20, and 1-300 seconds."
        )

    budget = sum(args.duration + count / args.spawn_rate for count in args.users) + 30
    accounts = prepare_sessions(max(args.users), minimum_seconds=budget)
    destination = Path(mkdtemp(prefix="authenticated-", dir="reports/scalability"))
    success = True
    for count in args.users:
        result = measure(accounts[:count], args.duration, args.spawn_rate, args.pid)
        write_results(destination, result)
        print(
            json.dumps(
                {key: value for key, value in result.items() if key not in {"endpoints", "resources"}}
            ),
            flush=True,
        )
        success &= (
            result["distinct_requesting_users"] == count
            and result["min_active_users"] == count
            and result["total"]["failures"] == 0
            and not result["expired_users"]
        )
    print(f"Saved benchmark evidence under {destination}.", flush=True)
    raise SystemExit(not success)


if __name__ == "__main__":
    main()
