"""Advance exactly one durable evaluation step. All outputs are JSON-compatible."""

import hashlib
import json
import math
import os
from datetime import UTC, datetime
from time import perf_counter, process_time
from uuid import uuid4

import httpx

from . import VERSION, benchmarks, providers
from .resources import estimate, pressure, resources

TERMINAL = {"completed", "failed", "cancelled", "blocked"}
TRANSIENT = (ConnectionError, TimeoutError, httpx.TimeoutException, httpx.NetworkError)
MAX_ATTEMPTS = 2


def budget(target, config, checks):
    prompts = [
        config["prefix"] + benchmarks.PROBES[r["id"]][1]
        for r in checks
        if r["state"] == "pending" and r["id"] in benchmarks.PROBES
    ]
    output = len(prompts) * config["max_tokens"] * MAX_ATTEMPTS
    # A planning estimate, not a tokenizer measurement or billing limit.
    input_est = sum(math.ceil(len(p.encode()) / 4) + 12 for p in prompts) * MAX_ATTEMPTS
    try:
        price = json.loads(os.getenv("MODELVERITY_PRICES", "{}")).get(
            target["provider"] + "/" + target["model"]
        )
    except (AttributeError, ValueError):
        price = None
    cost = None
    if (
        prompts
        and isinstance(price, list)
        and len(price) == 2
        and all(type(x) in (int, float) and 0 <= x <= 1e6 for x in price)
    ):
        cost = round((input_est * price[0] + output * price[1]) / 1e6, 8)
    return {
        "calls_planned": len(prompts),
        "token_budget": output,
        "input_estimate": input_est,
        "estimated_usd": cost,
    }


def now():
    return datetime.now(UTC).isoformat()


def create(target, config, parent=None):
    checks = benchmarks.plan(target, config)
    return {
        "id": uuid4().hex,
        "version": VERSION,
        "created": now(),
        "updated": now(),
        "target": target,
        "config": config,
        "checks": checks,
        "phase": "Discovery",
        "state": "queued",
        "resources": resources(),
        "required_mib": estimate(target),
        **budget(target, config, checks),
        "suite_sha256": hashlib.sha256(
            json.dumps(benchmarks.PROBES, sort_keys=True).encode()
        ).hexdigest(),
        "parent": parent,
        "log": [],
        "findings": [],
        "admission_waits": 0,
        "interruptions": 0,
    }


def event(run, text):
    run["updated"] = now()
    run["log"] = (run["log"] + [{"at": run["updated"], "message": text}])[-100:]


def finish(run, state, reason=None):
    from .reports import summarize

    run["state"] = state
    run["phase"] = "Report ready"
    if reason:
        run["reason"] = reason
    for row in run["checks"]:
        if row["state"] in {"running", "pending"}:
            row.update(state="skipped", reason=reason or "Run ended before execution.")
    event(run, reason or "Evaluation finished")
    run["summary"] = summarize(run)
    return run


def prepare(run):
    if run["phase"] == "Discovery":
        return
    row = next((r for r in run["checks"] if r["state"] in {"pending", "running"}), None)
    if row:
        run["phase"] = row["label"]
        row["state"] = "running"


def advance(owner, run, private):
    from .reports import diagnosis

    sample = resources()
    run["resources"] = sample
    if run["version"] != VERSION:
        return finish(run, "blocked", "Protocol changed. Start a new evaluation.")
    if run["phase"] == "Discovery":
        try:
            target = providers.discover(owner, run["target"])
            run["target"] = target
            run["required_mib"] = estimate(target)
            run["checks"] = benchmarks.plan(target, run["config"])
            run.update(budget(target, run["config"], run["checks"]))
            run["phase"] = "Compatibility verified"
            event(run, "Model identified. Profile and dependencies resolved.")
            if not any(r["state"] == "pending" for r in run["checks"]):
                return finish(run, "completed", "Inspection only. No applicable behavioral checks.")
        except Exception as exc:
            return finish(
                run,
                "failed",
                "Model discovery failed ("
                + type(exc).__name__
                + "). Check the connection and model identifier.",
            )
        return run
    row = next((r for r in run["checks"] if r["state"] == "running"), None)
    if not row:
        return finish(run, "completed")
    if row["id"] == "retrieval" and sample["available_mib"] < 1536:
        row.update(
            state="skipped",
            reason="Reference retrieval needs at least 1536 MiB available for the embedding service.",
        )
        event(run, row["reason"])
        return finish(run, "completed")
    reason = pressure(run["target"], sample)
    if reason:
        run["admission_waits"] += 1
        event(run, reason)
        if run["admission_waits"] >= 3:
            return finish(run, "blocked", reason)
        run["state"] = "waiting"
        return run
    row["attempts"] += 1
    start = perf_counter()
    cpu = process_time()
    try:
        row.update(benchmarks.evaluate(owner, run, row, private))
    except TRANSIENT as exc:
        if row["attempts"] < MAX_ATTEMPTS:
            event(run, f"{row['label']} retry after {type(exc).__name__}")
            run["state"] = "retrying"
            return run
        row.update(state="error", reason="Transient failure after retry: " + type(exc).__name__)
    except Exception as exc:
        row.update(state="error", reason="Execution failed: " + type(exc).__name__)
    finally:
        row["elapsed_ms"] = round(row.get("elapsed_ms", 0) + (perf_counter() - start) * 1000, 3)
        row["cpu_ms"] = round(row.get("cpu_ms", 0) + (process_time() - cpu) * 1000, 3)
        after = resources()
        run["resources"] = after
        row["rss_mib"] = max(sample["rss_mib"], after["rss_mib"])
    event(run, f"{row['label']} · {row['state']}")
    if row["state"] in {"failed", "error"}:
        run["findings"].append(diagnosis(run, row))
    # Avoid repeated calls to a broken connection.
    if row["state"] == "error" and row["id"] in benchmarks.PROBES:
        return finish(run, "failed", "Provider call failed. Further requests stopped to limit cost.")
    if not any(r["state"] == "pending" for r in run["checks"]):
        return finish(run, "completed")
    return run


def control(run, action):
    state = run["state"]
    if action == "resume" and state == "paused":
        run["state"] = "queued"
    elif action == "pause" and state in {"queued", "retrying", "waiting", "running"}:
        run["state"] = "pausing" if state == "running" else "paused"
    elif action == "cancel" and state not in TERMINAL:
        if state in {"running", "pausing", "cancelling"}:
            run["state"] = "cancelling"
        else:
            return finish(run, "cancelled", "Cancelled by owner.")
    else:
        raise ValueError("Invalid state transition")
    event(run, "Owner requested " + action)
    return run
