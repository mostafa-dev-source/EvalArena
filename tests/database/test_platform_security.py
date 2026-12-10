# Verifies real PostgreSQL identities, Redis limits, and private API resources.

import os
from datetime import timedelta
from secrets import token_hex
from uuid import uuid4

import pytest
import jwt
import torch
from fastapi.testclient import TestClient
from sqlalchemy import select

from evalarena.api import security
from evalarena.api.dependencies import get_rag_service
from evalarena.api.main import app
from evalarena.api.services.rag_service import RAGService
from evalarena.database.models.auth import AuditEvent
from evalarena.rag.pgvector_retriever import PgVectorRetriever
from evalarena.rag.pipeline import RAGPipeline

pytestmark = pytest.mark.postgresql


@pytest.fixture
def authenticated_platform(postgres_transaction, monkeypatch):
    if os.getenv("EVALARENA_SECURITY_TESTS") != "1":
        pytest.skip("Enable security tests against an isolated Redis service")
    monkeypatch.setenv("AUTH_SIGNING_KEY", token_hex(32))
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "true")
    monkeypatch.setenv("AUTH_REGISTRATION_ENABLED", "true")
    security.settings.cache_clear()
    with TestClient(app, base_url="https://localhost", client=(f"test-{uuid4().hex}", 5000)) as client:
        yield client
    security.settings.cache_clear()


def identity(client, role="engineer"):
    email = f"{uuid4().hex}@evalarena.test"
    password = token_hex(24)
    user = security.create_user(email, password, role)
    response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200
    return user, {"Authorization": "Bearer " + response.json()["access_token"]}


def test_real_rag_store_uses_shared_read_and_admin_index_policy(
    authenticated_platform, vector_collection, tmp_path, monkeypatch,
):
    class Encoder:
        model_name = "rag-api-fixture"

        def is_loaded(self):
            return True

        def encode(self, texts):
            return torch.tensor([[1.0, 0.0] for _ in texts])

    class Generator:
        def generate(self, prompt):
            assert "Iris training evidence" in prompt
            return "The knowledge base describes Iris training. [Source 1]"

    (tmp_path / "evidence.txt").write_text("Iris training evidence", encoding="utf-8")
    retriever = PgVectorRetriever(collection_name=vector_collection, encoder=Encoder())
    service = RAGService(document_directory=tmp_path, pipeline=RAGPipeline(retriever, Generator()))
    monkeypatch.setitem(app.dependency_overrides, get_rag_service, lambda: service)
    client = authenticated_platform
    _, engineer = identity(client)
    _, admin = identity(client, "admin")
    base = "/api/v1/rag"
    assert client.get(f"{base}/info").status_code == 401
    assert client.post(f"{base}/index", headers=engineer, json={}).status_code == 403
    assert client.post(f"{base}/query", headers=engineer, json={"question": "Iris"}).status_code == 409
    assert client.post(f"{base}/index", headers=admin, json={}).json()["total_chunks"] == 1
    reply = client.post(f"{base}/query", headers=engineer, json={"question": "Iris"})
    assert reply.status_code == 200
    source, = reply.json()["sources"]
    assert source["source"] == "evidence.txt"
    assert source["score"] == pytest.approx(1)


def test_credentials_rotation_revocation_and_api_keys(authenticated_platform, postgres_transaction):
    client = authenticated_platform
    assert client.get("/api/v1/models").status_code == 401
    response = client.post("/api/v1/auth/login", json={
        "email": "unknown@evalarena.test", "password": token_hex(24),
    })
    assert response.status_code == 401
    user, bearer = identity(client)
    old = client.cookies.get("evalarena_refresh")
    rotation = client.post("/api/v1/auth/refresh")
    assert rotation.status_code == 200
    new_bearer = {"Authorization": "Bearer " + rotation.json()["access_token"]}
    assert client.get("/api/v1/auth/me", headers=new_bearer).json()["id"] == str(user.id)

    key_response = client.post("/api/v1/auth/api-keys", headers=new_bearer, json={"name": "integration key"})
    assert key_response.status_code == 201
    key = key_response.json()
    api_key = {"X-API-Key": key["key"]}
    assert client.get("/api/v1/models", headers=api_key).status_code == 200
    assert client.get("/api/v1/auth/api-keys", headers=api_key).status_code == 403
    assert client.delete(f"/api/v1/auth/api-keys/{key['id']}", headers=new_bearer).status_code == 204
    assert client.get("/api/v1/models", headers=api_key).status_code == 401

    client.cookies.set("evalarena_refresh", old, domain="localhost.local", path="/api/v1/auth")
    assert client.post("/api/v1/auth/refresh").status_code == 401
    assert client.get("/api/v1/models", headers=bearer).status_code == 401
    assert client.get("/api/v1/models", headers=new_bearer).status_code == 401
    with postgres_transaction() as session:
        assert session.scalar(select(AuditEvent.id).where(
            AuditEvent.actor_id == user.id, AuditEvent.action == "refresh.reuse",
        )) is not None


def test_job_access_cross_user_viewer_and_idempotency(authenticated_platform):
    client = authenticated_platform
    _, first = identity(client)
    _, second = identity(client)
    _, viewer = identity(client, "viewer")
    url = "/api/v1/jobs"
    payload = {"job_type": "neural_training", "configuration": {"epochs": 3}}
    assert client.post(url, headers=viewer, json=payload).status_code == 403
    assert client.post(url, headers=first, json={**payload, "configuration": {"epochs": 0}}).status_code == 422
    request_headers = {**first, "Idempotency-Key": uuid4().hex}
    created = client.post(url, headers=request_headers, json=payload)
    assert created.status_code == 202
    job_id = created.json()["id"]
    assert client.post(url, headers=request_headers, json=payload).json()["id"] == job_id
    assert client.get(f"{url}/{job_id}", headers=second).status_code == 404
    assert client.get(f"{url}/{job_id}/result", headers=first).status_code == 409
    assert client.post(f"{url}/{job_id}/cancel", headers=second).status_code == 404
    assert client.post(f"{url}/{job_id}/cancel", headers=first).json()["status"] == "cancelled"
    assert client.get(url, headers=second).json()["items"] == []


def test_registration_role_escalation_and_rate_limit(authenticated_platform, monkeypatch):
    client = authenticated_platform
    email = f"{uuid4().hex}@evalarena.test"
    credentials = {"email": email, "password": token_hex(24)}
    route = "/api/v1/auth/register"
    assert client.post(route, json={**credentials, "role": "admin"}).status_code == 422
    assert client.post(route, json=credentials).json()["role"] == "viewer"
    monkeypatch.setenv("AUTH_LOGIN_RATE_LIMIT", "2")
    security.settings.cache_clear()
    assert client.post("/api/v1/auth/login", json=credentials).status_code == 429


def test_expired_token_and_private_experiment(authenticated_platform):
    client = authenticated_platform
    owner, first = identity(client)
    _, second = identity(client)
    now = security.utcnow()
    expired = jwt.encode({
        "sub": str(owner.id), "sid": str(uuid4()), "jti": str(uuid4()),
        "iss": security.ISSUER, "aud": security.AUDIENCE,
        "iat": now - timedelta(minutes=2), "exp": now - timedelta(minutes=1),
    }, security.signing_key(), algorithm="HS256")
    assert client.get("/api/v1/models", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    result = client.post("/api/v1/train/classical", json={"model_name": "DecisionTree"}, headers=first)
    assert result.status_code == 201
    path = f"/api/v1/experiments/{result.json()['experiment_id']}"
    assert client.get(path, headers=first).status_code == 200
    assert client.get(path, headers=second).status_code == 404
    assert client.get(path + "/metrics", headers=second).status_code == 404
    assert client.get("/api/v1/experiments", headers=second).json()["total"] == 0


def test_monitoring_reflects_authenticated_activity_and_persisted_jobs(
    authenticated_platform, postgres_transaction, monkeypatch,
):
    from uuid import UUID

    from evalarena.database.models.job import Job

    client = authenticated_platform
    assert client.get("/health/live").json()["status"] == "alive"
    assert client.get("/health/ready").status_code == 200
    _, headers = identity(client)
    oversized = client.post("/api/v1/jobs", headers=headers, content=b"a" * 131073)
    assert oversized.status_code == 413
    job = client.post("/api/v1/jobs", headers=headers, json={"job_type": "classical_training"})
    assert job.status_code == 202
    job_id = UUID(job.json()["id"])
    assert client.post(f"/api/v1/jobs/{job_id}/cancel", headers=headers).status_code == 200
    with postgres_transaction() as session:
        stored = session.get(Job, job_id)
        assert stored.request_id == job.headers["x-request-id"]
        assert stored.traceparent.startswith("00-")
    status = client.get("/api/v1/platform/dashboard-status", headers=headers)
    assert status.status_code == 200 and status.json()["requests"] > 0
    assert client.get("/api/v1/platform/metrics-summary", headers=headers).json()["cancellations"] == 1
    token = token_hex(32)
    monkeypatch.setenv("EVALARENA_METRICS_TOKEN", token)
    assert client.get("/metrics").status_code == 401
    scrape = client.get("/metrics", headers={"Authorization": f"Bearer {token}"}).text
    assert 'evalarena_jobs{status="cancelled",workload="classical_training"}' in scrape
    assert 'route="/api/v1/jobs"' in scrape
    assert str(job_id) not in scrape


def test_admin_policy_and_password_revocation(authenticated_platform):
    client = authenticated_platform
    _, admin = identity(client, "admin")
    _, engineer = identity(client)
    path = "/api/v1/admin/configuration"
    original = client.get("/api/v1/auth/options").json()["registration_enabled"]
    try:
        policy = {"registration_enabled": not original}
        assert client.patch(path, headers=engineer, json=policy).status_code == 403
        assert client.patch(path, headers=admin, json=policy).json() == policy
        assert client.get("/api/v1/auth/options").json() == policy
    finally:
        client.patch(path, headers=admin, json={"registration_enabled": original}).raise_for_status()

    credentials = {"email": f"{uuid4().hex}@evalarena.test", "password": token_hex(24)}
    security.create_user(credentials["email"], credentials["password"], "engineer")
    logged_in = client.post("/api/v1/auth/login", json=credentials)
    headers = {"Authorization": "Bearer " + logged_in.json()["access_token"]}
    password = token_hex(24)
    change = client.post("/api/v1/auth/password", headers=headers, json={
        "current_password": credentials["password"], "new_password": password,
    })
    assert change.status_code == 204
    assert client.get("/api/v1/models", headers=headers).status_code == 401
    assert client.post("/api/v1/auth/login", json=credentials).status_code == 401
    assert client.post("/api/v1/auth/login", json={**credentials, "password": password}).status_code == 200
