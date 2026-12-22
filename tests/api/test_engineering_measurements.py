"""Focused tests for the bounded evaluation endpoints, without loading a checkpoint."""

from subprocess import TimeoutExpired
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evalarena.api import access
from evalarena.api.routers.evaluation import router
from evalarena.api.security_context import Principal
from evalarena.api.services import quantization_service as quant


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    app.middleware("http")(access.authorize_request)
    monkeypatch.setattr(access, "rate_allowed", lambda *_: True)
    monkeypatch.setattr(access, "authenticate", lambda role, _: Principal(uuid4(), role) if role else None)
    with TestClient(app, headers={"Authorization": "engineer"}) as test_client:
        yield test_client


RANK = "/api/v1/evaluate/retrieval"
BENCH = "/api/v1/evaluate/quantization"


@pytest.mark.parametrize("path", [RANK, BENCH])
def test_write_permissions(client, path):
    assert client.post(path, headers={"Authorization": ""}, json={}).status_code == 401
    assert client.post(path, headers={"Authorization": "viewer"}, json={}).status_code == 403


def test_ranking_cutoff_and_misses(client):
    response = client.post(RANK, json={"cases": [
        {"retrieved": ["b", "a", "c"], "relevant": ["a", "c"]},
        {"retrieved": [], "relevant": ["x"]},
    ], "k": 2})
    assert response.status_code == 200
    scores = response.json()
    assert scores["total_queries"] == 2
    assert scores["precision_at_k"] == scores["recall_at_k"] == scores["mrr"] == 0.25
    assert scores["hit_rate_at_k"] == 0.5
    assert 0 < scores["ndcg_at_k"] < 0.5


@pytest.mark.parametrize("case", [
    {"retrieved": ["x", " x "], "relevant": ["y"]},
    {"retrieved": [], "relevant": [" "]},
    {"retrieved": [], "relevant": []},
    {"retrieved": list("abcdefghijk"), "relevant": ["a"]},
])
def test_invalid_ids(client, case):
    assert client.post(RANK, json={"cases": [case], "k": 1}).status_code == 422


@pytest.mark.parametrize("payload", [{"runs": 0}, {"runs": 6}, {"runs": True}, {"checkpoint": "other"}])
def test_bounded_quantization(client, payload):
    with patch.object(quant, "run_quantization") as run:
        assert client.post(BENCH, json=payload).status_code == 422
        run.assert_not_called()


def test_unavailable_and_timeout(client):
    with patch.object(quant, "unavailable_reason", return_value="No runtime"):
        assert client.get(BENCH).json()["unavailable_reason"] == "No runtime"
        assert client.post(BENCH, json={}).status_code == 503
    with patch.object(quant, "unavailable_reason", return_value=None):
        with patch.object(quant.subprocess, "run", side_effect=TimeoutExpired("benchmark", 120)):
            assert client.post(BENCH, json={"runs": 1}).status_code == 504
        with quant._slot:
            assert client.post(BENCH, json={}).status_code == 429


def test_success_returns_runner_measurements(client):
    timing = dict(runs=2, average_latency_ms=2, p95_latency_ms=3, min_latency_ms=1, max_latency_ms=3)
    report = dict(original_size_mb=8, quantized_size_mb=4, compression_ratio=2, size_reduction_percent=50,
                  original_perplexity=10, quantized_perplexity=10, perplexity_change_percent=0, speedup=1,
                  quantization_time_ms=20, original_performance=timing, quantized_performance=timing,
                  cosine_similarity=1, token_agreement=1, mean_absolute_error=0)
    with patch.object(quant, "unavailable_reason", return_value=None), patch.object(
        quant, "run_quantization", return_value=report
    ) as run:
        assert client.post(BENCH, json={"runs": 2}).json() == report
        run.assert_called_once_with(2)
