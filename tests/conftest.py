# Signs authenticated admin requests for pre-existing API contract tests.

import os
from secrets import token_hex
from uuid import uuid4

import pytest
from sqlalchemy import delete, text
from starlette.testclient import TestClient

from evalarena.api import access, security
from evalarena.api.security_context import Principal
from evalarena.database.config import get_database_settings
from evalarena.database.connection import session_scope
from evalarena.database.models.vector_store import VectorCollection

LEGACY_API_FILES = {
    "test_main.py", "test_agent_api.py", "test_database_failures.py",
    "test_neural_training.py", "test_llm.py", "test_rag.py", "test_rag_evaluation.py",
    "test_postgresql_workflows.py",
}


@pytest.fixture(scope="session")
def vector_database():
    if os.getenv("EVALARENA_POSTGRES_TESTS") != "1":
        pytest.skip("Enable pgvector tests against an isolated PostgreSQL database")
    settings = get_database_settings()
    if (settings.db_host not in {"127.0.0.1", "localhost", "::1"} or settings.db_port == 5433
            or not settings.db_name.startswith("evalarena_") or not settings.db_name.endswith("_test")):
        pytest.fail("pgvector tests require a loopback evalarena_*_test database away from port 5433")
    with session_scope() as session:
        assert session.scalar(text("SELECT current_database()")) == settings.db_name
        assert session.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
        assert session.scalar(text("SELECT to_regclass('vector_collections')"))


@pytest.fixture
def vector_collection(vector_database):
    name = f"test_{uuid4().hex}"
    yield name
    with session_scope() as session:
        session.execute(delete(VectorCollection).where(VectorCollection.name.startswith(name, autoescape=True)))


@pytest.fixture(autouse=True, scope="module")
def authenticated_legacy_contracts(request):
    if request.node.path.name not in LEGACY_API_FILES:
        yield
        return
    user_id, family = uuid4(), uuid4()
    if request.node.path.name == "test_postgresql_workflows.py" and os.getenv("EVALARENA_POSTGRES_TESTS") == "1":
        from evalarena.database.config import get_database_settings

        database = get_database_settings()
        if (database.db_host in {"127.0.0.1", "localhost", "::1"}
                and database.db_name.startswith("evalarena_") and database.db_name.endswith("_test")):
            user_id = security.create_user(f"{user_id.hex}@evalarena.test", token_hex(32), "admin").id
    token_hex_key = token_hex(32)
    send = TestClient.request

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(security, "signing_key", lambda: token_hex_key)
        access_token = security.issue_access(user_id, family)
        monkeypatch.setattr(security, "session_identity", lambda user, session: (
            Principal(user_id, "admin") if user == user_id and session == family else None
        ))
        monkeypatch.setattr(access, "rate_allowed", lambda *_: True)

        def authenticated_request(client, method, url, **kwargs):
            headers = dict(kwargs.pop("headers", {}) or {})
            headers.setdefault("Authorization", f"Bearer {access_token}")
            return send(client, method, url, headers=headers, **kwargs)

        monkeypatch.setattr(TestClient, "request", authenticated_request)
        yield
