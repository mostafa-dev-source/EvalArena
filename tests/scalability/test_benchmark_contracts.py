# Checks workload measurement, isolation conventions, and reporting without contacting services.

import base64
import json
from collections import Counter

import pytest

from evalarena.scalability.bottleneck_detector import detect
from evalarena.scalability.metrics import latency_summary, percentile
from evalarena.scalability.scalability_report import render
from scripts.load_testing.authentication_manager import Account, _claims, response_items
from scripts.load_testing.seed_database import create_database_engine, generate_id
from scripts.load_testing.verify_data import EXPECTED, USER_EMAILS


def test_fixture_expectations_and_deterministic_owner_keys():
    assert len(USER_EMAILS) == len(set(USER_EMAILS)) == 100
    assert sum(EXPECTED.values()) == 14_061
    a, b = USER_EMAILS[:2]
    assert generate_id(f"distributed-{a}-dataset-0") != generate_id(f"distributed-{b}-dataset-0")
    assert generate_id(f"distributed-{a}-dataset-0") == generate_id(f"distributed-{a}-dataset-0")


def test_database_target_rejects_original_windows_listener(monkeypatch):
    for name, value in {
        "DB_HOST": "127.0.0.1",
        "DB_PORT": "5433",
        "DB_NAME": "evalarena_load_test",
        "DB_USER": "evalarena_load_user",
        "DB_PASSWORD": "test-only",
    }.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match="Unsafe database"):
        create_database_engine()


def test_session_claims_are_for_scheduling_and_secrets_are_omitted_from_repr():
    payload = (
        base64.urlsafe_b64encode(json.dumps({"sub": "user", "exp": 42}).encode()).decode().rstrip("=")
    )
    signed = f"header.{payload}.test-signature"
    assert _claims(signed) == {"sub": "user", "exp": 42}
    account = Account(USER_EMAILS[0], "user", signed, 42, "dataset")
    assert signed not in repr(account)
    assert account.leaderboard_params["dataset_version_id"] == "dataset"
    with pytest.raises(RuntimeError, match="invalid access token"):
        _claims("malformed")


@pytest.mark.parametrize("payload", [None, {"items": {}}, {"items": ["invalid"]}])
def test_page_validation_rejects_invalid_response_shapes(payload):
    with pytest.raises(ValueError):
        response_items(payload)


def test_latency_summary_uses_measurements_and_rejects_empty_samples():
    result = latency_summary([4, 2, 9, 3, 1])
    assert result == {"average_ms": 3.8, "p50_ms": 3, "p95_ms": 9, "p99_ms": 9}
    with pytest.raises(ValueError):
        percentile([], 0.95)


def run(users, p95, failures=0, rejected=0):
    return {
        "requested_users": users,
        "min_active_users": users,
        "distinct_requesting_users": users,
        "steady_seconds": 60.0,
        "response_codes": {"429": rejected},
        "resources": [{"host_cpu_percent": 10}],
        "total": {
            "p95_ms": p95,
            "p99_ms": p95 + 10,
            "requests": 100,
            "average_ms": 10,
            "requests_per_second": 100 / 60,
            "failures": failures,
        },
    }


def test_report_separates_http_429_from_other_failures_and_includes_first_stage():
    stages = [run(10, 10, failures=3, rejected=2), run(25, 18)]
    found = Counter(item["kind"] for item in detect(stages))
    assert found == {"latency_increase": 1, "rate_limited": 1, "non_rate_limit_failures": 1}
    assert "| 10 | 10 | 10 | 60.00 | 100 | 3 | 2 |" in render(stages)
